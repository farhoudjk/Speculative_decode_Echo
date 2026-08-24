import contextlib
import logging
import time
from dataclasses import replace
from typing import List, Optional

import torch

# --- MVSS integration (added by patch_draft_forward.py) --------------------
import sys as _mvss_sys
import os as _mvss_os
_mvss_gate_singleton = None
_mvss_ctrl_mtime = None
_budget_gate_singleton = None
_budget_ctrl_mtime = None

_conf_dump_on = _mvss_os.environ.get('BUDGET_CONF_DUMP', '0') == '1'
_conf_dump_path = _mvss_os.environ.get('BUDGET_CONF_LOG', '/home/ubuntu/sglang_work/conf_dist.log')
_conf_dump_fh = None
_conf_dump_ctr = 0

def _conf_dump(depth, conf):
    global _conf_dump_fh, _conf_dump_ctr
    if not _conf_dump_on:
        return
    _conf_dump_ctr += 1
    if _conf_dump_ctr % 40 != 0:          # sample: bound the GPU->CPU sync cost
        return
    try:
        import torch as _t
        q = _t.tensor([0.1, 0.25, 0.5, 0.75, 0.9], device=conf.device)
        vals = _t.quantile(conf.float(), q).tolist()
        mean = float(conf.float().mean())
        if _conf_dump_fh is None:
            _conf_dump_fh = open(_conf_dump_path, 'a')
        _conf_dump_fh.write(
            f"{depth} {conf.numel()} " + " ".join(f"{v:.6f}" for v in vals) + f" {mean:.6f}\n")
        _conf_dump_fh.flush()
    except Exception:
        pass

# --- Feature-vs-acceptance benchmark (H, Pmax, margin, depth, path score) --
# Per-request aggregate features (mean/min entropy, mean/min Pmax, mean
# margin, final length-normalized path score) joined against that request's
# accept_lens after verify. Deliberately per-REQUEST, not per-node: exact
# per-token accept/reject (accept_index) is a local variable inside stock
# SGLang's run_eagle_verify (eagle_worker_common.py), not currently patched
# or exposed on GenerationBatchResult -- getting it would mean forking a
# second stock file. accept_lens IS already a first-class GenerationBatchResult
# field, so this ships with zero new patching risk. Answers "do lower-
# confidence / higher-entropy generations get shorter accepted runs", not
# "did this exact token get accepted".
_feature_log_on = _mvss_os.environ.get('FEATURE_LOG', '0') == '1'
_feature_log_path = _mvss_os.environ.get('FEATURE_LOG_PATH', '/home/ubuntu/sglang_work/feature_log.jsonl')
_feature_log_fh = None
_feature_pending = {}  # id(batch) -> per-request feature dict, consumed after verify


def _feature_log_write(rows):
    global _feature_log_fh
    if not rows:
        return
    try:
        import json as _fj
        if _feature_log_fh is None:
            _feature_log_fh = open(_feature_log_path, 'a')
        for row in rows:
            _feature_log_fh.write(_fj.dumps(row) + '\n')
        _feature_log_fh.flush()
    except Exception:
        pass

# --- Real draft-tree dump (raw token ids, parents, per-node confidence,
# accepted path) -- one full example per request, not an aggregate stat.
# Draft-side tree is EXACT (token_list/parents_list/score_list are the real
# per-depth tree structure already built for organize_draft_results, just
# captured instead of only consumed). Verify-side is "which nodes are on the
# accepted path" via accept_lens's LENGTH matched against the tree's own
# depth-first accepted-prefix structure (topk=1 chain per request after
# select_top_k_tokens's own re-selection collapses each row to its
# highest-scoring path) -- NOT true per-node accept/reject for the full
# untrimmed tree, which needs accept_index (see FEATURE_LOG's docstring
# above for why that's out of scope: local var inside stock
# eagle_worker_common.py, not exposed on GenerationBatchResult).
_tree_dump_on = _mvss_os.environ.get('TREE_DUMP', '0') == '1'
_tree_dump_path = _mvss_os.environ.get('TREE_DUMP_PATH', '/home/ubuntu/sglang_work/tree_dump.jsonl')
_tree_dump_fh = None
_tree_dump_pending = None  # per-call tree structure, consumed after verify


def _tree_dump_write(rows):
    global _tree_dump_fh
    if not rows:
        return
    try:
        import json as _tj
        if _tree_dump_fh is None:
            _tree_dump_fh = open(_tree_dump_path, 'a')
        for row in rows:
            _tree_dump_fh.write(_tj.dumps(row) + '\n')
        _tree_dump_fh.flush()
    except Exception:
        pass

# --- Per-decode-step wall-clock timing, for entropy_gate's h_cutoff
# calibration (crossover h where measured speculative step time exceeds
# measured normal/bypass step time -- see mvss_ext/sglang_budget_gate.py's
# entropy_gate docstring). Wraps the SAME region every decode step already
# executes in forward_batch_generation's else-branch (draft-or-trivial-
# verify -> verify -> draft_extend), so the timing includes exactly what an
# entropy_gate decision would be trading off, no more and no less. Requires
# a CUDA sync at both ends (elapsed CPU wall time between async-launched GPU
# kernels is meaningless otherwise) -- only paid when STEP_TIME_LOG=1.
_step_time_log_on = _mvss_os.environ.get('STEP_TIME_LOG', '0') == '1'
_step_time_log_path = _mvss_os.environ.get('STEP_TIME_LOG_PATH', '/home/ubuntu/sglang_work/step_time_log.jsonl')
_step_time_log_fh = None


def _step_time_log_write(row):
    global _step_time_log_fh
    try:
        import json as _stj
        if _step_time_log_fh is None:
            _step_time_log_fh = open(_step_time_log_path, 'a')
        _step_time_log_fh.write(_stj.dumps(row) + '\n')
        _step_time_log_fh.flush()
    except Exception:
        pass

def _budget_get_gate():
    """Budget-pool scheduler, hot-reloaded from a control file so policy arms
    can be switched inside one server process (cross-session machine drift is
    larger than the effect being measured)."""
    global _budget_gate_singleton, _budget_ctrl_mtime
    _ctrl = _mvss_os.environ.get('BUDGET_CONTROL_FILE',
                                 '/home/ubuntu/sglang_work/budget_control.json')
    try:
        _m = _mvss_os.stat(_ctrl).st_mtime
    except OSError:
        _m = None
    if _m is not None and _m != _budget_ctrl_mtime:
        import json as _bj
        _mvss_sys.path.insert(0, '/home/ubuntu/projects/Speculative_decode_Echo/mvss_ext')
        from sglang_budget_gate import BudgetGate
        try:
            with open(_ctrl) as _f:
                _cfg = _bj.load(_f)
            _budget_gate_singleton = BudgetGate.from_dict(_cfg)
            _budget_ctrl_mtime = _m
            print(f'[BUDGET] gate switched: {_budget_gate_singleton}', flush=True)
        except Exception as _e:
            print(f'[BUDGET] control read failed, keeping gate: {_e}', flush=True)
    if _budget_gate_singleton is None:
        _mvss_sys.path.insert(0, '/home/ubuntu/projects/Speculative_decode_Echo/mvss_ext')
        from sglang_budget_gate import BudgetGate
        _budget_gate_singleton = BudgetGate.from_env()
        print(f'[BUDGET] gate initialized: {_budget_gate_singleton}', flush=True)
    return _budget_gate_singleton
def _mvss_get_gate():
    global _mvss_gate_singleton, _mvss_ctrl_mtime
    _ctrl = _mvss_os.environ.get('MVSS_SGLANG_CONTROL_FILE')
    if _ctrl:
        try:
            _m = _mvss_os.stat(_ctrl).st_mtime
        except OSError:
            _m = None
        if _m is not None and _m != _mvss_ctrl_mtime:
            import json as _mvss_json
            _mvss_sys.path.insert(0, '/home/ubuntu/projects/Speculative_decode_Echo/mvss_ext')
            from sglang_mvss_gate import Gate
            try:
                with open(_ctrl) as _f:
                    _cfg = _mvss_json.load(_f)
                _mvss_gate_singleton = Gate(
                    mode=_cfg.get('mode', 'off'),
                    stock_threshold=float(_cfg.get('stock_threshold', 0.15)),
                    mvss_quantile=float(_cfg.get('mvss_quantile', 0.5)),
                    min_depth=int(_cfg.get('min_depth', 1)),
                )
                _mvss_ctrl_mtime = _m
                print(f'[MVSS] gate switched: {_mvss_gate_singleton}', flush=True)
            except Exception as _e:
                print(f'[MVSS] control-file read failed, keeping current gate: {_e}', flush=True)
        if _mvss_gate_singleton is not None:
            return _mvss_gate_singleton
    if _mvss_gate_singleton is None:
        _mvss_sys.path.insert(0, '/home/ubuntu/projects/Speculative_decode_Echo/mvss_ext')
        from sglang_mvss_gate import Gate
        _mvss_gate_singleton = Gate.from_env()
        print(f'[MVSS] gate initialized: {_mvss_gate_singleton}', flush=True)
    return _mvss_gate_singleton
# ---------------------------------------------------------------------------

from sglang.kernels.ops.speculative.topk1 import draft_topk1_postprocess
from sglang.srt.distributed.parallel_state_wrapper import ParallelState
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.graph_runner.eagle_draft_extend_npu_graph_runner import (
    EAGLEDraftExtendNpuGraphRunner,
)
from sglang.srt.hardware_backend.npu.graph_runner.eagle_draft_npu_graph_runner import (
    EAGLEDraftNpuGraphRunner,
)
from sglang.srt.hardware_backend.npu.graph_runner.npu_graph_runner import NPUGraphRunner
from sglang.srt.kv_canary.runner.canary_manager import context_tuple
from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend
from sglang.srt.layers.attention.tokenspeed_mla_backend import TokenspeedMLABackend
from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend
from sglang.srt.layers.attention.trtllm_mla_backend import (
    TRTLLMMLABackend,
)
from sglang.srt.layers.moe.utils import (
    speculative_moe_a2a_backend_context,
    speculative_moe_backend_context,
)
from sglang.srt.managers.io_struct import UpdateWeightsFromTensorReqInput
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardBatch
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.runner import (
    DecodeCudaGraphRunner,
    get_batch_sizes_to_capture,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.adaptive_runtime_state import (
    AdaptiveController,
    SpecRuntimeState,
)
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker, EagleDraftWorkerBase
from sglang.srt.speculative.draft_utils import DraftBackendFactory
from sglang.srt.speculative.eagle_draft_cuda_graph_runner import (
    EAGLEDraftCudaGraphRunner,
)
from sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner import (
    EAGLEDraftExtendCudaGraphRunner,
)
from sglang.srt.speculative.eagle_info import (
    EagleDraftExtendInput,
    EagleDraftInput,
    EagleVerifyInput,
)
from sglang.srt.speculative.eagle_utils import (
    _eagle_prefill_tail_tokens,
    default_tree_mask_mode,
    get_draft_recurrent_hidden_state_spec,
    organize_draft_results,
    per_step_draft_out_cache_loc,
)
from sglang.srt.speculative.eagle_worker_common import (
    build_eagle_verify_input,
    prepare_for_draft,
    prepare_for_draft_extend,
    run_eagle_verify,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_utils import (
    draft_tp_context,
    fast_sample,
    get_plan_stream,
    load_token_map,
    renorm_draft_probs,
    sample_draft_proposal,
    select_top_k_tokens,
    spec_stage_span,
)
from sglang.srt.utils.async_probe import (
    maybe_detect_inf,
    maybe_detect_nan,
    maybe_detect_oob,
)
from sglang.srt.utils.common import (
    MultiprocessingSerializer,
    empty_context,
    fast_topk,
    get_available_gpu_memory,
    is_cpu,
    is_cuda,
    is_hip,
    is_musa,
    is_npu,
    is_xpu,
    log_info_on_rank0,
)
from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions

_is_cpu = is_cpu()
_is_npu = is_npu()
_is_cuda = is_cuda()
_is_musa = is_musa()
_is_hip = is_hip()
_is_xpu = is_xpu()


logger = logging.getLogger(__name__)


class EagleDraftWorker(EagleDraftWorkerBase):
    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        ps: ParallelState,
        nccl_port: int,
        target_worker: TpModelWorker,
    ):
        # copy args
        self.server_args = server_args
        self.gpu_id = gpu_id
        self.ps = ps
        self.nccl_port = nccl_port
        self.target_worker = target_worker

        # Args for easy access
        self.device = server_args.device
        self.topk = server_args.speculative_eagle_topk
        if self.server_args.speculative_use_rejection_sampling:
            assert self.topk == 1, "Chain speculative sampling supports only topk=1"
        self.speculative_num_steps = server_args.speculative_num_steps
        self.speculative_num_draft_tokens = server_args.speculative_num_draft_tokens
        self.speculative_algorithm = SpeculativeAlgorithm.from_string(
            server_args.speculative_algorithm
        )

        # Pre-allocated constants for the topk=1 chain fast path in draft_forward.
        self._topk1_parents_prealloc = None
        self._topk1_score_indices_prealloc = None
        self._rebuild_topk1_chain_buffers()

        # Load draft model weights only.
        if server_args.enable_dp_attention and self.speculative_algorithm.is_eagle3():
            ctx = draft_tp_context(get_parallel().attn_tp_group)
        else:
            ctx = empty_context()
        with (
            ctx
        ), speculative_moe_backend_context(), speculative_moe_a2a_backend_context():
            self.draft_worker = TpModelWorker(
                server_args=server_args,
                gpu_id=gpu_id,
                # spec workers don't support pipeline parallelism
                ps=replace(ps, pp_rank=0),
                nccl_port=nccl_port,
                is_draft_worker=True,
            )

        # Alias for better readability
        self.draft_runner = self.draft_worker.model_runner
        self._init_dsa_index_share_state()
        # Eager draft-extend seed buffer (graph paths use their own static ones).
        self.dsa_extend_topk_buf: Optional[torch.Tensor] = None
        self.draft_tp_context = (
            draft_tp_context if server_args.enable_dp_attention else empty_context
        )
        self.tree_mask_mode = default_tree_mask_mode()

        self.plan_stream, self.plan_stream_ctx = get_plan_stream(self.device)

    def alloc_memory_pool(
        self,
        memory_pool_config=None,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
    ):
        """Allocate draft KV cache pools (called by scheduler)."""
        self.req_to_token_pool = req_to_token_pool
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        self.draft_worker.alloc_memory_pool(
            memory_pool_config=memory_pool_config,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
        )
        self.init_token_map()
        self.init_lm_head()

        if self.server_args.speculative_use_rejection_sampling:
            target_vocab_size = self.target_worker.model_config.vocab_size
            draft_vocab_size = (
                self.hot_token_id.shape[0]
                if self.hot_token_id is not None
                else target_vocab_size
            )
            # FIXME: support reduced (hot) draft vocab by scattering draft probs
            # into the target vocab via the d2t map before the sampling kernel.
            if draft_vocab_size != target_vocab_size:
                raise ValueError(
                    "--speculative-use-rejection-sampling requires the draft and "
                    f"target to share one vocab, but the draft vocab "
                    f"({draft_vocab_size}) != target vocab ({target_vocab_size})."
                )

    def init_attention_backends(self):
        with (
            self.draft_tp_context(self.draft_runner.tp_group),
            speculative_moe_backend_context(),
            speculative_moe_a2a_backend_context(),
        ):
            self.draft_worker.init_attention_backends()
            self.init_attention_backend()

    def init_cuda_graphs(self):
        with (
            self.draft_tp_context(self.draft_runner.tp_group),
            speculative_moe_backend_context(),
            speculative_moe_a2a_backend_context(),
        ):
            self.draft_worker.init_cuda_graphs(capture_decode_cuda_graph=False)
            if check_cuda_graph_backend(Phase.PREFILL, Backend.BREAKABLE):
                self.draft_runner.init_prefill_cuda_graph(force_for_draft_worker=True)
            self._capture_cuda_graphs()

        if (c := self.draft_runner.canary_manager) is not None:
            c.mark_init_finished()

    def _init_dsa_index_share_state(self) -> None:
        # Populate DSA index-share fields from the draft runner's hf_config.
        # Reused by the attention unit-test harnesses, which skip __init__.
        hf_config = self.draft_runner.model_config.hf_config
        # Reuse the first draft step's DSA indexer topk across the rest;
        # topk == 1 only (select_top_k_tokens reorders rows, desyncing indices).
        self.index_share_for_mtp_iteration = (
            getattr(hf_config, "index_share_for_mtp_iteration", False)
            and self.topk == 1
        )
        # GLM-5.2 MTP IndexShare: seed reused indexer top-k from draft-extend
        # (last verified token), not draft-decode step 0.
        self.dsa_index_topk = getattr(hf_config, "index_topk", None)
        self.seed_dsa_topk_from_draft_extend = (
            self.index_share_for_mtp_iteration and self.dsa_index_topk is not None
        )

    def _rebuild_topk1_chain_buffers(self) -> None:
        # For topk=1 the draft tree degenerates to a chain, so parent_list and
        # top_scores_index are runtime-invariant. Must be rebuilt after any
        # change to speculative_num_steps / speculative_num_draft_tokens.
        if self.topk != 1:
            return
        # _override_worker_state can set both directly, bypassing the hook that
        # pins this relation; the fast path is only valid when it holds.
        assert self.speculative_num_draft_tokens == self.speculative_num_steps + 1, (
            "topk=1 requires speculative_num_draft_tokens == speculative_num_steps + 1, "
            f"got {self.speculative_num_draft_tokens} and {self.speculative_num_steps}"
        )
        num_steps = self.speculative_num_steps
        sa = self.server_args
        decode_max_bs = (
            sa.cuda_graph_config.decode.max_bs
            if sa.cuda_graph_config is not None
            else None
        )
        max_bs = max(
            decode_max_bs or 0,
            sa.max_running_requests or 0,
            1,
        )
        # A single-step chain has no parent entries (slow path drops the last
        # step). repeat (not expand): the kernel reads these as contiguous.
        parent_width = num_steps if num_steps > 1 else 0
        self._topk1_parents_prealloc = torch.arange(
            -1, parent_width - 1, dtype=torch.long, device=self.device
        ).repeat(max_bs, 1)
        self._topk1_score_indices_prealloc = torch.arange(
            num_steps, dtype=torch.long, device=self.device
        ).repeat(max_bs, 1)

    def init_token_map(self):
        # Load hot token ids
        if self.speculative_algorithm.is_eagle3():
            if self.server_args.speculative_token_map is not None:
                logger.warning(
                    "Speculative token map specified, but EAGLE3 models already have this. Ignoring the specified token map."
                )
            self.hot_token_id = None
        elif self.server_args.speculative_token_map is not None:
            self.hot_token_id = load_token_map(self.server_args.speculative_token_map)
            self.server_args.override(
                "eagle_worker.hot_token_map",
                json_model_override_args=(
                    f'{{"hot_vocab_size": {len(self.hot_token_id)}}}'
                ),
            )
        else:
            self.hot_token_id = None

    def init_lm_head(self):
        embed, head = self.target_worker.model_runner.model.get_embed_and_head()
        target_lm_head = getattr(self.target_worker.model_runner.model, "lm_head", None)

        def maybe_share_target_lm_head():
            if (
                target_lm_head is not None
                and self.hot_token_id is None
                and getattr(self.draft_runner.model, "hot_token_id", None) is None
                and hasattr(self.draft_runner.model, "set_lm_head_from_target")
            ):
                self.draft_runner.model.set_lm_head_from_target(target_lm_head)

        if self.speculative_algorithm.is_eagle3():
            # most cases EAGLE3 models don't share lm_head
            # but some models (e.g. nvidia/gpt-oss-120b-Eagle3) shares
            if (
                hasattr(self.draft_runner.model, "load_lm_head_from_target")
                and self.draft_runner.model.load_lm_head_from_target
            ):
                self.draft_runner.model.set_embed_and_head(embed, head)
                maybe_share_target_lm_head()
            else:
                self.draft_runner.model.set_embed(embed)

            # grab hot token ids
            if self.draft_runner.model.hot_token_id is not None:
                self.hot_token_id = self.draft_runner.model.hot_token_id.to(
                    embed.device
                )

        else:
            if self.hot_token_id is not None:
                head = head.clone()
                self.hot_token_id = self.hot_token_id.to(head.device)
                head.data = head.data[self.hot_token_id]

            # Share the embedding and lm_head
            self.draft_runner.model.set_embed_and_head(embed, head)
            maybe_share_target_lm_head()

    def init_attention_backend(self):
        # Create multi-step attn backends and cuda graph runners

        self.draft_extend_attn_backend = None

        draft_backend_factory = DraftBackendFactory(
            self.server_args,
            self.draft_runner,
            self.topk,
            self.speculative_num_steps,
            seed_dsa_topk_from_draft_extend=self.seed_dsa_topk_from_draft_extend,
        )

        # Initialize decode attention backend
        self.draft_attn_backend = draft_backend_factory.create_decode_backend()

        # Initialize draft extend attention backend (respects speculative_attention_mode setting)
        self.draft_extend_attn_backend = (
            draft_backend_factory.create_draft_extend_backend()
        )

        self.draft_runner.draft_attn_backend = self.draft_attn_backend
        if self.draft_extend_attn_backend is not None:
            self.draft_runner.attn_backend = self.draft_extend_attn_backend
        self.tree_mask_mode = default_tree_mask_mode()

    def _capture_cuda_graphs(self):
        """Capture the draft worker's own cuda graphs (decode + draft-extend)."""
        self.cuda_graph_runner = None
        self.cuda_graph_runner_for_draft_extend = None

        if _is_cpu or check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED):
            return

        if self.server_args.model_impl == "mindspore":
            return

        Device2DraftCudaGraphRunner = {
            "xpu": EAGLEDraftCudaGraphRunner,
            "npu": EAGLEDraftNpuGraphRunner,
            "cuda": EAGLEDraftCudaGraphRunner,
            "musa": EAGLEDraftCudaGraphRunner,
        }
        # Capture draft
        decode_backend = self.server_args.cuda_graph_config.decode.backend
        capture_bs, _ = get_batch_sizes_to_capture(self.draft_runner)
        if self.speculative_num_steps > 1:
            tic = time.perf_counter()
            before_mem = get_available_gpu_memory(self.device, self.gpu_id)
            log_info_on_rank0(
                logger,
                f"Capture draft decode CUDA graph begin. backend={decode_backend}, "
                f"num_tokens_per_req={self.topk}, bs={capture_bs}, "
                f"avail mem={before_mem:.2f} GB",
            )
            self.cuda_graph_runner = Device2DraftCudaGraphRunner[
                self.target_worker.device
            ](self)
            after_mem = get_available_gpu_memory(self.device, self.gpu_id)
            log_info_on_rank0(
                logger,
                "Capture draft decode CUDA graph end. "
                f"elapsed={time.perf_counter() - tic:.2f} s, "
                f"mem usage={(before_mem - after_mem):.2f} GB, "
                f"avail mem={after_mem:.2f} GB.",
            )

        Device2ExtendCudaGraphRunner = {
            "xpu": EAGLEDraftExtendCudaGraphRunner,
            "npu": EAGLEDraftExtendNpuGraphRunner,
            "cuda": EAGLEDraftExtendCudaGraphRunner,
            "musa": EAGLEDraftCudaGraphRunner,
        }
        supports_hip_aiter_draft_extend_graph = False
        if _is_hip:
            # Keep import local so non-HIP environments do not require aiter.
            from sglang.srt.layers.attention.aiter_backend import (
                AiterMultiStepDraftBackend,
            )

            supports_hip_aiter_draft_extend_graph = isinstance(
                self.draft_attn_backend, AiterMultiStepDraftBackend
            )

        graph_supported_backend_types = [
            TritonAttnBackend,
            TRTLLMMLABackend,
            TRTLLMHAAttnBackend,
            TokenspeedMLABackend,
            FlashInferAttnBackend,
        ]
        if _is_cuda or _is_musa:
            # DSA is CUDA-only; import lazily so non-CUDA builds don't pull in
            # deep_gemm and the rest of the sparse-attention stack at import time.
            from sglang.srt.layers.attention.dsa_backend import (
                DeepseekSparseAttnBackend,
            )

            graph_supported_backend_types.append(DeepseekSparseAttnBackend)
            from sglang.srt.layers.attention.deepseek_v4_backend import (
                DeepseekV4AttnBackend,
            )

            graph_supported_backend_types.append(DeepseekV4AttnBackend)
        if _is_cuda:
            # FlashMLA is CUDA-only; import lazily so CPU builds don't pull
            # sgl_kernel.flash_mla at import time.
            from sglang.srt.layers.attention.flashmla_backend import FlashMLABackend

            graph_supported_backend_types.append(FlashMLABackend)

        graph_supported_backend = isinstance(
            self.draft_extend_attn_backend,
            tuple(graph_supported_backend_types),
        )
        supports_cuda_draft_extend_graph = (
            _is_cuda or _is_musa
        ) and graph_supported_backend
        # Capture extend
        # TODO: support draft extend cuda graph for more attention backends
        if (
            self.draft_extend_attn_backend
            and not envs.SGLANG_DISABLE_DRAFT_EXTEND_CUDA_GRAPH.get()
            and (
                _is_npu
                or _is_xpu
                or supports_cuda_draft_extend_graph
                or supports_hip_aiter_draft_extend_graph
            )
        ):
            tic = time.perf_counter()
            before_mem = get_available_gpu_memory(self.device, self.gpu_id)
            log_info_on_rank0(
                logger,
                f"Capture draft extend CUDA graph begin. backend={decode_backend}, "
                f"num_tokens_per_req={self.speculative_num_draft_tokens}, "
                f"bs={capture_bs}, avail mem={before_mem:.2f} GB",
            )
            self.cuda_graph_runner_for_draft_extend = Device2ExtendCudaGraphRunner[
                self.target_worker.device
            ](self)
            # draft_extend is the step's last shared-buffer-reading phase; its
            # read-done event is what the scheduler's WAR barrier waits on.
            after_mem = get_available_gpu_memory(self.device, self.gpu_id)
            log_info_on_rank0(
                logger,
                "Capture draft extend CUDA graph end. "
                f"elapsed={time.perf_counter() - tic:.2f} s, "
                f"mem usage={(before_mem - after_mem):.2f} GB, "
                f"avail mem={after_mem:.2f} GB.",
            )

    def draft(self, batch: ScheduleBatch):
        draft_input: EagleDraftInput = batch.spec_info
        forward_batch, can_cuda_graph = prepare_for_draft(
            draft_input,
            self.req_to_token_pool,
            batch,
            self.cuda_graph_runner,
            self.draft_runner,
            self.topk,
            self.speculative_num_steps,
        )
        if (
            can_cuda_graph
            and not forward_batch.forward_mode.is_idle()
            and self.seed_dsa_topk_from_draft_extend
            and draft_input.dsa_topk_indices is None
        ):
            can_cuda_graph = False

        n_inner = self.speculative_num_steps - 1
        canary_outside_ctx = (
            c.with_ops_outside_graph(
                single_forward_indices=list(range(n_inner)),
                maybe_inaccurate_forward_batch=forward_batch,
            )
            if (c := self.draft_runner.canary_manager) is not None
            else contextlib.nullcontext()
        )

        with canary_outside_ctx:
            # Run draft
            if can_cuda_graph:
                parent_list, top_scores_index, draft_tokens, draft_probs = (
                    self.cuda_graph_runner.execute(forward_batch)
                )
            else:
                if (
                    not forward_batch.forward_mode.is_idle()
                    and self.speculative_num_steps > 1
                ):
                    # Skip attention backend init for 1-step draft,
                    # `draft_forward` only does sample in this case.
                    self.draft_attn_backend.init_forward_metadata(forward_batch)
                    forward_batch.mark_forward_metadata_ready()
                parent_list, top_scores_index, draft_tokens, draft_probs = (
                    self.draft_forward(forward_batch)
                )

        return build_eagle_verify_input(
            batch,
            draft_input,
            parent_list,
            top_scores_index,
            draft_tokens,
            draft_probs,
            target_worker=self.target_worker,
            topk=self.topk,
            num_steps=self.speculative_num_steps,
            num_draft_tokens=self.speculative_num_draft_tokens,
            tree_mask_mode=self.tree_mask_mode,
            device=self.device,
        )

    def draft_forward(self, forward_batch: ForwardBatch):
        # Parse args
        spec_info: EagleDraftInput = forward_batch.spec_info
        out_cache_loc = forward_batch.out_cache_loc
        topk_p, topk_index, hidden_states = (
            spec_info.topk_p,
            spec_info.topk_index,
            spec_info.hidden_states,
        )

        maybe_detect_nan(topk_p, "draft_forward: NaN in initial topk_p from spec_info")

        # FEATURE_LOG only: clear at the TOP of every call, not just the
        # scatter block at the bottom -- the topk==1 fast-path early returns
        # (draft_tokens_topk1 / topk1_chain_fits) skip past that scatter
        # entirely, and without this a stale prior call's features would get
        # silently joined against the CURRENT call's accept_lens at the
        # forward_batch_generation call site.
        if _feature_log_on:
            self._feature_log_pending = None
        if _tree_dump_on:
            self._tree_dump_pending = None

        if self.hot_token_id is not None:
            topk_index = self.hot_token_id[topk_index]

        out_cache_loc = per_step_draft_out_cache_loc(
            out_cache_loc,
            forward_batch.batch_size,
            self.topk,
            self.speculative_num_steps,
        )

        # Return values
        score_list: List[torch.Tensor] = []
        token_list: List[torch.Tensor] = []
        parents_list: List[torch.Tensor] = []
        if self.server_args.speculative_use_rejection_sampling:
            draft_probs_list: List[torch.Tensor] = [spec_info.draft_probs]

        topk1_chain_fits = (
            self.topk == 1
            and topk_index.shape[0] <= self._topk1_parents_prealloc.shape[0]
        )
        # Materialize the chain directly only when the CUDA kernel can write
        # every subsequent column. Other topk=1 paths retain the token list and
        # assemble it with one final cat instead of launching a copy per step.
        draft_tokens_topk1 = None
        if (
            topk1_chain_fits
            and _is_cuda
            and self.hot_token_id is None
            and not self.server_args.speculative_use_rejection_sampling
        ):
            draft_tokens_topk1 = torch.empty(
                (topk_index.shape[0], self.speculative_num_steps),
                dtype=topk_index.dtype,
                device=topk_index.device,
            )
            draft_tokens_topk1[:, :1].copy_(topk_index)

        # === MVSS: per-row confidence gate (sglang) -- setup =================
        # active_idx: indices into the ORIGINAL batch that are still drafting.
        # cur_positions: positions for that active set, mutated in lockstep
        # (mirrors stock's forward_batch.positions.add_(1), but per-row-tracked
        # so it narrows correctly when the gate truncates rows).
        _orig_bs = forward_batch.batch_size
        _mvss_gate = _budget_get_gate()
        _mvss_active = (
            draft_tokens_topk1 is None
            and not self.server_args.speculative_use_rejection_sampling
        )
        # Dynamic budget (opt-in, see sglang_budget_gate.py docstring): read
        # KV occupancy once per draft call, not per depth-step (it barely
        # moves within one call and this keeps the per-step gate loop
        # unchanged). available_size()/size are plain Python ints backed by
        # host-side free-list bookkeeping -- no GPU->CPU sync, same sync-free
        # discipline as the rest of this patch (see the nonzero() comment
        # below for why that matters here).
        _kv_occupancy = None
        if _mvss_gate.dynamic_budget and self.token_to_kv_pool_allocator is not None:
            _kv_pool_size = self.token_to_kv_pool_allocator.size
            if _kv_pool_size:
                _kv_occupancy = 1.0 - (
                    self.token_to_kv_pool_allocator.available_size() / _kv_pool_size
                )
        # `entropy_v6`/`entropy_v7`/`entropy_v8`/`entropy_v9`/`entropy_v10`:
        # mean depth-0 entropy across the ACTIVE BATCH, read once per draft
        # call from spec_info's topk_p (already row-aligned, (orig_bs, topk)
        # -- this is the SAME tensor `confidence` falls back to at line ~938
        # when scores is None, i.e. the real depth-0 distribution, not yet
        # touched by any gating). One extra .item() sync per draft_forward
        # call (not per depth-step) -- consistent with the existing "read
        # once per call" budget this gate already spends on _kv_occupancy
        # above. entropy_v7/v9 share this exact computation with
        # entropy_v6/v8 (same dynamic-budget/threshold formula, see
        # effective_budget_depth()'s docstring); only their row-selection
        # rule inside select() differs.
        #
        # Also computed whenever FEATURE_LOG=1, regardless of mode -- not
        # for gating (effective_budget_depth ignores it unless mode is one
        # of the entropy_v6/7/8/9/10 family), but so calibration runs
        # (mode=uniform) capture the batch-level context each row was
        # drafted under. batch_h_std and batch_pmax_mean are NEW cheap
        # features from the same already-materialized _p0 tensor (zero
        # extra syncs beyond the one .item()-per-call this already costs) --
        # collected for a future v11 classifier that might use more than
        # h_mean alone, per the finding that h_mean-only splits don't
        # cleanly separate the winning depth (see entropy_v10's docstring).
        _batch_h_mean = None
        _batch_h_std = None
        _batch_pmax_mean = None
        if (_mvss_gate.mode in ("entropy_v6", "entropy_v7", "entropy_v8", "entropy_v9", "entropy_v10")
                or _feature_log_on) and self.topk > 1:
            _p0 = topk_p.clamp_min(1e-30)
            _p0 = _p0 / _p0.sum(dim=-1, keepdim=True)
            _row_h = -(_p0 * _p0.log()).sum(dim=-1)
            _row_pmax = _p0.max(dim=-1).values
            _batch_h_mean = float(_row_h.mean().item())
            if _feature_log_on:
                _batch_h_std = float(_row_h.std(unbiased=False).item()) if _row_h.numel() > 1 else 0.0
                _batch_pmax_mean = float(_row_pmax.mean().item())
        # Budget pool, in row-steps. Step 0 has already committed _orig_bs rows.
        _budget_max = int(round(
            _orig_bs * _mvss_gate.effective_budget_depth(_kv_occupancy, _batch_h_mean)
        ))
        _budget_used = _orig_bs
        _budget_depth_hist = []
        if _mvss_active:
            active_idx = torch.arange(_orig_bs, device=topk_p.device)
            # positions is (b*topk,) row-major, matching input_ids/hidden_states --
            # NOT (b,) like topk_p/topk_index. Confirmed empirically (step-0 debug
            # dump showed positions.shape == input_ids.shape == (bs*topk,)).
            cur_positions = forward_batch.positions.clone()
            orig_req_pool_indices = forward_batch.req_pool_indices
            orig_seq_lens = forward_batch.seq_lens
            # `entropy_v1` only: running per-row sum of top-k-restricted
            # entropy (nats), narrowed in lockstep with active_idx exactly
            # like cur_positions. Zero cost for every other mode (computed
            # only when _mvss_gate.mode == "entropy_v1", see below).
            cur_entropy_sum = torch.zeros(_orig_bs, device=topk_p.device)
            # `entropy_v5` only: per-row tau multiplier from THAT row's own
            # depth-0 entropy, computed ONCE (at depth 0, before this
            # request's first gate decision) and held fixed -- narrowed in
            # lockstep with active_idx like cur_entropy_sum, but never
            # recomputed at later depths. None until depth 0 actually runs;
            # gate() below still guards on this being non-None.
            _row_tau_mult = None
            # FEATURE_LOG only: per-row running feature accumulators, narrowed
            # in lockstep with active_idx (same pattern as cur_entropy_sum).
            # depth_count tracks how many depths actually contributed (rows
            # narrowed out partway through stop accumulating), for correct
            # means -- mirrors how MAT divides by real verify rounds, not a
            # fixed depth count.
            if _feature_log_on:
                _feat_h_sum = torch.zeros(_orig_bs, device=topk_p.device)
                _feat_h_min = torch.full((_orig_bs,), float('inf'), device=topk_p.device)
                _feat_pmax_sum = torch.zeros(_orig_bs, device=topk_p.device)
                _feat_pmax_min = torch.full((_orig_bs,), float('inf'), device=topk_p.device)
                _feat_margin_sum = torch.zeros(_orig_bs, device=topk_p.device)
                _feat_depth_count = torch.zeros(_orig_bs, device=topk_p.device)
                # Full-_orig_bs-width "final" snapshot, updated via scatter at
                # EVERY depth (right before narrowing) for whichever rows are
                # still active at that depth -- NOT just at end-of-loop.
                # Without this, a row cut at depth 2 (the overwhelming
                # majority under any real budget -- see the depth-3+
                # exhaustion finding from scripts/diag_echo_full_scaling.py)
                # would never appear in active_idx again and its accumulated
                # features would be silently lost (scattered as NaN by a
                # naive end-of-loop-only scatter). Caught via inspecting the
                # first real dataset: 14516/14685 rows (98.8%) came back NaN.
                _feat_h_sum_final = torch.zeros(_orig_bs, device=topk_p.device)
                _feat_h_min_final = torch.full((_orig_bs,), float('inf'), device=topk_p.device)
                _feat_pmax_sum_final = torch.zeros(_orig_bs, device=topk_p.device)
                _feat_pmax_min_final = torch.full((_orig_bs,), float('inf'), device=topk_p.device)
                _feat_margin_sum_final = torch.zeros(_orig_bs, device=topk_p.device)
                _feat_depth_count_final = torch.zeros(_orig_bs, device=topk_p.device)

            def _scatter_full(tensor, fill_value):
                """Place `tensor` (rows = active_idx) into a full-orig-batch
                tensor, padding inactive rows with `fill_value`."""
                shape = (_orig_bs,) + tuple(tensor.shape[1:])
                full = torch.full(shape, fill_value, dtype=tensor.dtype, device=tensor.device)
                full[active_idx] = tensor
                return full

            def _gather_csr_subset(kv_indptr_full, kv_indices_full, zid_active):
                """CSR row-gather: pull just `zid_active`'s rows out of a larger
                CSR (kv_indptr/kv_indices) structure into a fresh, smaller one.

                Deliberately does NOT re-invoke generate_draft_decode_kv_indices
                (the Triton kernel that originally built kv_indptr_full/
                kv_indices_full): that kernel's addressing assumes its launch grid
                matches the pool layout established at the FULL original batch
                size -- re-launching it with a smaller grid mid-sequence computes
                wrong offsets (confirmed: this was the actual root cause of an
                illegal-memory-access CUDA error caught while developing this
                patch). Gathering rows out of the *already-correct* full-batch
                CSR structure sidesteps that kernel entirely.
                """
                lengths = kv_indptr_full[1:] - kv_indptr_full[:-1]
                active_lengths = lengths[zid_active]
                new_indptr = torch.zeros(
                    zid_active.numel() + 1, dtype=kv_indptr_full.dtype, device=kv_indptr_full.device
                )
                new_indptr[1:] = torch.cumsum(active_lengths, dim=0)
                if zid_active.numel() == 0:
                    new_indices = kv_indices_full[:0]
                else:
                    starts = kv_indptr_full[zid_active]
                    max_len = int(active_lengths.max().item())
                    offsets = torch.arange(max_len, device=kv_indices_full.device)
                    gather_idx = starts.unsqueeze(1) + offsets.unsqueeze(0)
                    valid = offsets.unsqueeze(0) < active_lengths.unsqueeze(1)
                    gather_idx = gather_idx.clamp(max=kv_indices_full.numel() - 1)
                    gathered = kv_indices_full[gather_idx]
                    new_indices = gathered[valid]
                return new_indptr, new_indices
        # === end MVSS setup ====================================================

        # Forward multiple steps
        scores = None
        if self.index_share_for_mtp_iteration:
            forward_batch.reuse_dsa_topk_indices = True
            # Keep the draft-extend seed so step 0 reuses it; else recompute it.
            if not (
                self.seed_dsa_topk_from_draft_extend
                and spec_info.dsa_topk_indices is not None
            ):
                spec_info.dsa_topk_indices = None
        for i in range(self.speculative_num_steps):
            if draft_tokens_topk1 is not None:
                input_ids = topk_index.flatten()
            else:
                input_ids, hidden_states, scores, tree_info = select_top_k_tokens(
                    i, topk_p, topk_index, hidden_states, scores, self.topk
                )
                if _mvss_active and active_idx.numel() < _orig_bs:
                    _NEG = -1.0e9
                    score_list.append(_scatter_full(tree_info[0], _NEG))
                    token_list.append(_scatter_full(tree_info[1], 0))
                    parents_list.append(_scatter_full(tree_info[2], -1))
                else:
                    score_list.append(tree_info[0])
                    token_list.append(tree_info[1])
                    parents_list.append(tree_info[2])

            # We don't need to run the last forward. we get 1 token from draft prefill and (#spec steps - 1) tokens here
            if i == self.speculative_num_steps - 1:
                break

            # === MVSS: gate decision for this depth ===========================
            if _mvss_active:
                # confidence: per-row best cumulative path score seen so far
                # (the direct analog of cnets.py's `best_prob`).
                if scores is not None:
                    confidence = scores.reshape(scores.shape[0], -1).max(dim=-1).values
                else:
                    confidence = topk_p[:, 0]
                _max_rows = _budget_max - _budget_used
                _conf_dump(i, confidence)
                # FEATURE_LOG only: H (top-k-restricted entropy, nats), Pmax
                # (this step's own top-1 prob, non-cumulative), margin
                # (top1-top2) -- computed from the same row-aligned `scores`/
                # topk_p.unsqueeze(1) tensor entropy_v1 uses (see its comment
                # below for why raw topk_p at this point isn't row-aligned).
                # Accumulated into running sums/mins BEFORE this depth's gate
                # decision narrows active_idx, then narrowed in lockstep
                # exactly like cur_entropy_sum, so the accumulators always
                # match whichever rows are still active.
                if _feature_log_on:
                    _fdist = scores if scores is not None else topk_p.unsqueeze(1)
                    _fp_flat = _fdist.reshape(_fdist.shape[0], -1).clamp_min(1e-30)
                    _fp = _fp_flat / _fp_flat.sum(dim=-1, keepdim=True)
                    _fh = -(_fp * _fp.log()).sum(dim=-1)
                    _fsorted = torch.sort(_fp, dim=-1, descending=True).values
                    _fpmax = _fsorted[:, 0]
                    _fmargin = _fpmax - _fsorted[:, 1] if _fsorted.shape[1] > 1 else torch.zeros_like(_fpmax)
                    _feat_h_sum = _feat_h_sum + _fh
                    _feat_h_min = torch.minimum(_feat_h_min, _fh)
                    _feat_pmax_sum = _feat_pmax_sum + _fpmax
                    _feat_pmax_min = torch.minimum(_feat_pmax_min, _fpmax)
                    _feat_margin_sum = _feat_margin_sum + _fmargin
                    _feat_depth_count = _feat_depth_count + 1.0
                # `entropy_v1` only: top-k-restricted entropy of THIS row's
                # candidate-continuation distribution, renormalized over the
                # topk*topk (or topk at i==0) candidates the model actually
                # materialized -- see select()'s docstring for why full-vocab
                # entropy isn't available here. Deliberately uses `scores`
                # (already (active_rows, ...)-shaped, the same tensor
                # `confidence` is derived from two lines up), NOT raw
                # `topk_p`: topk_p at this point in the loop is the model's
                # (active_rows*topk, topk) leaf-slot output from the PREVIOUS
                # forward (input to select_top_k_tokens, not row-aligned),
                # so entropy over it would mix unrelated rows/slots -- a real
                # shape+semantics bug caught via an actual crash
                # (RuntimeError: tensor a (3) vs b (24)) during smoke testing.
                # Summed into the running per-row accumulator BEFORE calling
                # select(), so the score passed in reflects entropy through
                # this step's pick, matching the formula's i=1..d sum.
                if _mvss_gate.mode in ("entropy_v1", "entropy_v2", "entropy_v4"):
                    _dist = scores if scores is not None else topk_p.unsqueeze(1)
                    _p = _dist.reshape(_dist.shape[0], -1).clamp_min(1e-30)
                    _p = _p / _p.sum(dim=-1, keepdim=True)
                    cur_entropy_sum = cur_entropy_sum + (-(_p * _p.log()).sum(dim=-1))
                    # step_top1: row-aligned best NEXT-step candidate
                    # probability (non-cumulative, unlike confidence). Used
                    # by entropy_v1's tau_ratio pruning and entropy_v4's
                    # per-step floor; entropy_v2 doesn't need it for
                    # selection (it uses `score` directly) but still passes
                    # it through -- cheap (already computed for entropy) and
                    # keeps one shared call signature.
                    _step_top1 = _p.max(dim=-1).values
                    keep_mask = _mvss_gate.select(
                        i, confidence, _max_rows,
                        entropy_sum=cur_entropy_sum, step_top1=_step_top1,
                    )
                elif _mvss_gate.mode == "entropy_v5":
                    # Depth-0 only: capture THIS row's own entropy and derive
                    # its fixed-for-the-request tau multiplier (see
                    # row_tau_mult()'s docstring -- low depth-0 entropy ->
                    # more permissive tau, high -> stricter). scores is None
                    # at i==0 (first select_top_k_tokens call hasn't run
                    # yet), so topk_p here IS the real row-aligned depth-0
                    # distribution -- same fallback confidence already uses
                    # two lines up. Later depths reuse the already-narrowed
                    # _row_tau_mult unchanged (elif skips this block).
                    if i == 0:
                        _dist0 = topk_p.clamp_min(1e-30)
                        _dist0 = _dist0 / _dist0.sum(dim=-1, keepdim=True)
                        _h0 = -(_dist0 * _dist0.log()).sum(dim=-1)
                        _row_tau_mult = _mvss_gate.row_tau_mult(_h0)
                    keep_mask = _mvss_gate.select(
                        i, confidence, _max_rows, row_tau_mult=_row_tau_mult,
                    )
                else:
                    keep_mask = _mvss_gate.select(i, confidence, _max_rows)
                # Always compute keep_local via nonzero() rather than gating on
                # `bool(keep_mask.all())` first: that boolean-reduction forces
                # its own GPU->CPU sync on every gated step, stacking on top of
                # nonzero()'s inherent sync in the steps that actually truncate.
                # nonzero() must sync regardless (its output shape is
                # data-dependent), so computing it unconditionally and comparing
                # `.numel()` (free -- already-resolved host-side shape metadata
                # once nonzero() returns) against the pre-truncation count pays
                # exactly one sync per gated step instead of up to two.
                keep_local = keep_mask.nonzero(as_tuple=True)[0]
                _budget_used += keep_local.numel()
                _budget_depth_hist.append(keep_local.numel())
                if _feature_log_on:
                    # Snapshot BEFORE narrowing, using the still-valid
                    # pre-narrowing active_idx -- this depth's accumulated
                    # state becomes each active row's "final" value unless a
                    # later depth overwrites it (i.e. the row survives further).
                    _feat_h_sum_final[active_idx] = _feat_h_sum
                    _feat_h_min_final[active_idx] = _feat_h_min
                    _feat_pmax_sum_final[active_idx] = _feat_pmax_sum
                    _feat_pmax_min_final[active_idx] = _feat_pmax_min
                    _feat_margin_sum_final[active_idx] = _feat_margin_sum
                    _feat_depth_count_final[active_idx] = _feat_depth_count
                if keep_local.numel() < keep_mask.shape[0]:
                    active_idx = active_idx[keep_local].contiguous()
                    cur_positions = (
                        cur_positions.contiguous()
                        .view(keep_mask.shape[0], -1)[keep_local]
                        .reshape(-1)
                        .contiguous()
                    )
                    if _mvss_gate.mode in ("entropy_v1", "entropy_v2", "entropy_v4"):
                        # (active_rows,) -- same b-axis indexing as active_idx
                        # itself, not cur_positions' (b*topk,) row-major layout.
                        cur_entropy_sum = cur_entropy_sum[keep_local].contiguous()
                    if _mvss_gate.mode == "entropy_v5" and _row_tau_mult is not None:
                        # Same narrowing pattern, but this tensor is never
                        # recomputed after depth 0 -- just kept in sync with
                        # whichever rows survive.
                        _row_tau_mult = _row_tau_mult[keep_local].contiguous()
                    if _feature_log_on:
                        _feat_h_sum = _feat_h_sum[keep_local].contiguous()
                        _feat_h_min = _feat_h_min[keep_local].contiguous()
                        _feat_pmax_sum = _feat_pmax_sum[keep_local].contiguous()
                        _feat_pmax_min = _feat_pmax_min[keep_local].contiguous()
                        _feat_margin_sum = _feat_margin_sum[keep_local].contiguous()
                        _feat_depth_count = _feat_depth_count[keep_local].contiguous()
                    topk_p = topk_p[keep_local].contiguous()
                    topk_index = topk_index[keep_local].contiguous()
                    # hidden_states and input_ids are (b*topk, ...) in row-major
                    # (row varies slower than topk-column) order -- NOT (b, ...)
                    # like topk_p/topk_index/scores. keep_local indexes the b-axis,
                    # so reshape to recover it before indexing, matching how
                    # input_ids itself must be handled. .contiguous() throughout:
                    # downstream model code (rotary embedding) uses .view(), which
                    # requires contiguous memory, not just matching shape.
                    if hidden_states is not None:
                        _hd = hidden_states.shape[-1]
                        hidden_states = (
                            hidden_states.contiguous()
                            .view(keep_mask.shape[0], -1, _hd)[keep_local]
                            .reshape(-1, _hd)
                            .contiguous()
                        )
                    if scores is not None:
                        scores = scores[keep_local].contiguous()
                    input_ids = (
                        input_ids.contiguous()
                        .view(keep_mask.shape[0], -1)[keep_local]
                        .reshape(-1)
                        .contiguous()
                    )

                active_bs = active_idx.numel()
                if active_bs < _orig_bs:
                    # NOTE: index by `i`, matching stock's out_cache_loc[i] /
                    # attn_backends[i] used when preparing THIS iteration's
                    # forward call -- not i+1. (An earlier version of this patch
                    # used i+1 here; that off-by-one is the most likely actual
                    # cause of an illegal-memory-access CUDA error seen while
                    # developing this fix -- wrong-but-shape-matching KV slots.)
                    step_out_cache_loc = (
                        out_cache_loc[i]
                        .contiguous()
                        .view(_orig_bs, self.topk)[active_idx]
                        .reshape(-1)
                        .contiguous()
                    )
                    forward_batch.batch_size = active_bs
                    forward_batch.req_pool_indices = orig_req_pool_indices[active_idx].contiguous()
                    forward_batch.seq_lens = orig_seq_lens[active_idx].contiguous()
                    forward_batch.seq_lens_sum = int(forward_batch.seq_lens.sum().item())
                    forward_batch.out_cache_loc = step_out_cache_loc
                    forward_batch.positions = cur_positions.contiguous()
                    forward_batch.input_ids = input_ids

                    # Gather this step's CSR KV-index subset from the metadata
                    # already correctly computed (once, for the full batch) by
                    # the wrapper's upfront call in draft() -- do NOT re-invoke
                    # the wrapper here (see _gather_csr_subset docstring).
                    _step_backend = self.draft_attn_backend.attn_backends[i]
                    _fm = _step_backend.forward_metadata
                    _zid_active = (
                        active_idx.unsqueeze(1) * self.topk
                        + torch.arange(self.topk, device=active_idx.device)
                    ).flatten()
                    _new_kv_indptr, _new_kv_indices = _gather_csr_subset(
                        _fm.kv_indptr, _fm.kv_indices, _zid_active
                    )
                    forward_batch.spec_info.kv_indptr = _new_kv_indptr
                    forward_batch.spec_info.kv_indices = _new_kv_indices
                    _step_backend.init_forward_metadata(forward_batch)
                else:
                    forward_batch.input_ids = input_ids
                    forward_batch.out_cache_loc = out_cache_loc[i]
            else:
                # Set inputs
                forward_batch.input_ids = input_ids
                # Qwen3-MoE MTP uses a fused RoPE + KV-store path whose cache_loc
                # argument must be contiguous.
                if (
                    self.draft_runner.model_config.hf_config.architectures[0]
                    == "Qwen3MoeForCausalLMMTP"
                ):
                    out_cache_loc = out_cache_loc.contiguous()
                forward_batch.out_cache_loc = out_cache_loc[i]
            # === end MVSS gate decision ========================================
            spec_info.hidden_states = hidden_states
            if _mvss_active and __import__("os").environ.get("MVSS_SGLANG_DEBUG"):
                print(
                    f"[MVSS-DEBUG] step={i} bs={forward_batch.batch_size} "
                    f"input_ids.shape={tuple(forward_batch.input_ids.shape)} "
                    f"input_ids.is_contig={forward_batch.input_ids.is_contiguous()} "
                    f"positions.shape={tuple(forward_batch.positions.shape)} "
                    f"positions.is_contig={forward_batch.positions.is_contiguous()} "
                    f"out_cache_loc.shape={tuple(forward_batch.out_cache_loc.shape)} "
                    f"req_pool_indices.shape={tuple(forward_batch.req_pool_indices.shape)} "
                    f"seq_lens.shape={tuple(forward_batch.seq_lens.shape)}",
                    flush=True,
                )

            # Run forward under a per-step ForwardContext so the model layer
            # reads attn_backends[i] for the i-th draft step, plus a canary
            # index context so canary tracks which draft step is active.
            canary_index_ctx = (
                c.with_active_single_forward_manager(i)
                if (c := self.draft_runner.canary_manager) is not None
                else contextlib.nullcontext()
            )
            with (
                forward_context(
                    ForwardContext(
                        attn_backend=self.draft_attn_backend.attn_backends[i]
                    )
                ),
                canary_index_ctx,
            ):
                logits_output = self.draft_runner.forward(forward_batch).logits_output
            maybe_detect_nan(logits_output.next_token_logits, f"draft_forward step {i}")
            maybe_detect_inf(logits_output.next_token_logits, f"draft_forward step {i}")
            if self.server_args.speculative_use_rejection_sampling:
                probs, topk_p, topk_index = sample_draft_proposal(
                    logits_output.next_token_logits,
                    forward_batch.sampling_info.temperatures,
                )
                draft_probs_list.append(probs)
                forward_batch.positions.add_(1)
            elif self.topk == 1 and not _is_hip:
                if _is_cuda:
                    # The positions advance is fused into the kernel.
                    topk_p, topk_index = draft_topk1_postprocess(
                        logits_output.next_token_logits,
                        forward_batch.positions,
                        draft_tokens_topk1,
                        i + 1,
                    )
                else:
                    topk_index = torch.argmax(
                        logits_output.next_token_logits, dim=-1, keepdim=True
                    )
                    topk_p = torch.ones_like(topk_index, dtype=torch.float32)
                    forward_batch.positions.add_(1)
            else:
                probs = renorm_draft_probs(
                    logits_output.next_token_logits,
                    forward_batch.sampling_info,
                    self.server_args.speculative_use_rejection_sampling,
                )
                topk_p, topk_index = fast_topk(probs, self.topk, dim=-1)
                forward_batch.positions.add_(1)
            if _mvss_active:
                cur_positions = forward_batch.positions
                # `entropy_v3` only: acts at GENERATION time, before this
                # freshly-sampled topk_p feeds the NEXT iteration's
                # select_top_k_tokens call. Confident rows (low entropy on
                # their own distribution) get non-top1 columns suppressed,
                # so select_top_k_tokens' own global top-k re-selection
                # naturally starves their redundant branches and gives the
                # freed width to rows that were actually uncertain -- see
                # BudgetGate.narrow_width's docstring for the full mechanism
                # and why this is scoped down from true per-row dynamic topk
                # (which would need ragged tensors throughout the pipeline).
                # topk==1 configs skip this: there's only one column, nothing
                # to suppress (topk_p there is already a single-column
                # ones_like from the fast path above).
                if _mvss_gate.mode == "entropy_v3" and self.topk > 1:
                    topk_p = _mvss_gate.narrow_width(topk_p)
            maybe_detect_oob(
                topk_index,
                0,
                logits_output.next_token_logits.shape[-1],
                f"draft_forward step {i}: topk_index OOB vs vocab_size={logits_output.next_token_logits.shape[-1]}",
            )
            if self.hot_token_id is not None:
                topk_index = self.hot_token_id[topk_index]
            hidden_states = logits_output.hidden_states

        if self.index_share_for_mtp_iteration:
            spec_info.dsa_topk_indices = None
            forward_batch.reuse_dsa_topk_indices = False

        draft_probs = (
            torch.stack(draft_probs_list, dim=1)
            if self.server_args.speculative_use_rejection_sampling
            else None
        )

        # Organize the results
        if draft_tokens_topk1 is not None:
            bs = draft_tokens_topk1.shape[0]
            top_scores_index = self._topk1_score_indices_prealloc[:bs]
            parent_list = self._topk1_parents_prealloc[:bs]
            return parent_list, top_scores_index, draft_tokens_topk1, draft_probs

        if topk1_chain_fits:
            bs = token_list[0].shape[0]
            draft_tokens = torch.cat(token_list, dim=1)
            top_scores_index = self._topk1_score_indices_prealloc[:bs]
            parent_list = self._topk1_parents_prealloc[:bs]
            return parent_list, top_scores_index, draft_tokens, draft_probs

        parent_list, top_scores_index, draft_tokens = organize_draft_results(
            score_list, token_list, parents_list, self.speculative_num_draft_tokens
        )

        # TREE_DUMP only: capture the RAW per-depth tree (before
        # organize_draft_results' own top-k compaction) -- token_list[d] is
        # (orig_bs, topk^2 or topk) token ids at depth d, parents_list[d] the
        # matching parent index within depth d-1's flattened row, score_list[d]
        # the matching cumulative path score. Cut/padded rows show as -1e9
        # score / token 0 (the _scatter_full fill values from the gate-active
        # branch above) -- that IS the real tree shape difference between
        # arms, kept as-is rather than filtered out. One row per request in
        # _orig_bs order; stashed on self for the worker call site to join
        # with accept_lens/generated text after verify.
        if _tree_dump_on and _mvss_active:
            self._tree_dump_pending = {
                "mode": _mvss_gate.mode,
                "orig_bs": _orig_bs,
                "num_steps": self.speculative_num_steps,
                "topk": self.topk,
                "depths": [
                    {
                        "tokens": token_list[_d].tolist(),
                        "parents": parents_list[_d].tolist() if _d < len(parents_list) else None,
                        "scores": score_list[_d].tolist(),
                    }
                    for _d in range(len(token_list))
                ],
            }
        elif _tree_dump_on:
            self._tree_dump_pending = None

        # FEATURE_LOG only: final snapshot for rows that survived every gate
        # call and are still in active_idx when the loop exits (the in-loop
        # snapshot above only fires inside the gate-decision block, which the
        # last iteration -- i == speculative_num_steps-1 -- never reaches,
        # it `break`s first). Uses the CURRENT (possibly-narrowed) accumulators
        # and CURRENT active_idx, both still correctly paired at this point.
        if _feature_log_on and _mvss_active:
            _feat_h_sum_final[active_idx] = _feat_h_sum
            _feat_h_min_final[active_idx] = _feat_h_min
            _feat_pmax_sum_final[active_idx] = _feat_pmax_sum
            _feat_pmax_min_final[active_idx] = _feat_pmax_min
            _feat_margin_sum_final[active_idx] = _feat_margin_sum
            _feat_depth_count_final[active_idx] = _feat_depth_count

        # Scatter the _final accumulators (already full-_orig_bs width, one
        # write per row from whichever depth it was last active at -- NOT a
        # scatter of the live end-of-loop accumulators, which would silently
        # lose every row cut before the last depth; see the in-loop snapshot
        # comment above for how that NaN bug was caught). Stashed on self
        # rather than returned: draft()'s return signature is load-bearing
        # stock-code contract (build_eagle_verify_input's positional args),
        # not something to perturb for a debug feature.
        # EAGLEWorkerV2.forward_batch_generation reads
        # self.draft_worker._feature_log_pending after this call.
        if _feature_log_on and _mvss_active:
            _dc = _feat_depth_count_final.clamp_min(1.0)
            self._feature_log_pending = {
                "mode": _mvss_gate.mode,
                "h_mean": (_feat_h_sum_final / _dc).tolist(),
                "h_min": _feat_h_min_final.tolist(),
                "pmax_mean": (_feat_pmax_sum_final / _dc).tolist(),
                "pmax_min": _feat_pmax_min_final.tolist(),
                "margin_mean": (_feat_margin_sum_final / _dc).tolist(),
                "depth_reached": _feat_depth_count_final.tolist(),
                # Batch-level context (same value for every row in this
                # call, NOT per-row like the fields above) -- snapshot of
                # what the active batch looked like at depth-0, before any
                # gating narrowed it. For a future v11 classifier; see the
                # _batch_h_mean/_batch_h_std/_batch_pmax_mean computation
                # above for why these three specifically.
                "batch_h_mean": _batch_h_mean,
                "batch_h_std": _batch_h_std,
                "batch_pmax_mean": _batch_pmax_mean,
            }
        elif _feature_log_on:
            self._feature_log_pending = None

        return parent_list, top_scores_index, draft_tokens, draft_probs

    def draft_extend(self):
        pass

    def _draft_extend_for_prefill(
        self,
        batch: ScheduleBatch,
        target_hidden_states: torch.Tensor,
        next_token_ids: torch.Tensor,
        mm_input_embeds: Optional[torch.Tensor] = None,
    ):
        """
        Run draft model extend to correctly fill the KV cache.

        Args:
            batch: The batch to run.
            target_hidden_states: Hidden states from the target model forward
            next_token_ids: Next token ids generated from the target forward.
        """
        # Construct input_ids
        if not batch.forward_mode.is_idle():
            # Chunked-prefill-aware tail tokens (see PR #26329).
            tail_tokens = _eagle_prefill_tail_tokens(batch, next_token_ids)
            new_input_ids = torch.empty_like(batch.input_ids)
            pt = 0
            for i, extend_len in enumerate(batch.extend_lens):
                input_ids = batch.input_ids[pt : pt + extend_len]
                new_input_ids[pt : pt + extend_len].copy_(
                    torch.cat((input_ids[1:], tail_tokens[i].reshape(1)))
                )
                pt += extend_len
            assert pt == batch.input_ids.numel()
            batch.input_ids = new_input_ids

        # Draft-extend spec_info for the extend forward; carries only
        # hidden_states + shape info.
        batch.spec_info = EagleDraftExtendInput(
            hidden_states=target_hidden_states,
            # draft mode is same with decode mode, only 1 token per req
            num_tokens_per_req=1,
            num_tokens_for_logprob_per_req=1,
        )

        # Run forward (LAST mode: only the final hidden state per request,
        # to feed the next draft step which expects [bs, hidden_dim]).
        # STANDALONE skips hidden states end-to-end.
        capture_hidden_mode = (
            CaptureHiddenMode.NULL
            if self.speculative_algorithm.is_standalone()
            else CaptureHiddenMode.LAST
        )
        forward_batch = ForwardBatch.init_new(
            batch,
            self.draft_runner,
            capture_hidden_mode=capture_hidden_mode,
            return_hidden_states_before_norm=False,
        )
        forward_batch.return_logprob = False
        if mm_input_embeds is not None:
            forward_batch.mm_input_embeds = mm_input_embeds

        # Seed the first draft-decode loop from each request's last prefill
        # position. Gather last-per-req before the copy (prefill can be long).
        seed_from_extend = (
            self.seed_dsa_topk_from_draft_extend
            and not forward_batch.forward_mode.is_idle()
        )
        if seed_from_extend:
            bs = forward_batch.batch_size
            forward_batch.spec_info.dsa_seed_topk_capture = (
                self._get_dsa_extend_topk_buf(bs)
            )
            forward_batch.spec_info.dsa_seed_topk_select = (
                torch.cumsum(forward_batch.extend_seq_lens, dim=0) - 1
            ).long()

        canary_ctx = (
            context_tuple(
                c.with_ops_outside_graph(
                    single_forward_indices=[0],
                    maybe_inaccurate_forward_batch=forward_batch,
                ),
                c.with_active_single_forward_manager(0),
            )
            if (c := self.draft_runner.canary_manager) is not None
            else contextlib.nullcontext()
        )
        with canary_ctx:
            logits_output = self.draft_runner.forward(forward_batch).logits_output
        maybe_detect_nan(logits_output.next_token_logits, "draft_extend_for_prefill")
        maybe_detect_inf(logits_output.next_token_logits, "draft_extend_for_prefill")

        prefill_dsa_topk = None
        if seed_from_extend:
            prefill_dsa_topk = self.dsa_extend_topk_buf[:bs].clone()

        # Assemble the next-iter draft spec_info from the extend output.
        use_rejection_sampling = self.server_args.speculative_use_rejection_sampling
        probs = renorm_draft_probs(
            logits_output.next_token_logits,
            batch.sampling_info,
            use_rejection_sampling,
        )
        if use_rejection_sampling:
            topk_p, topk_index = fast_sample(probs, num_samples=1)
        else:
            topk_p, topk_index = fast_topk(probs, self.topk, dim=-1)
        return EagleDraftInput(
            topk_p=topk_p,
            topk_index=topk_index,
            draft_probs=probs if use_rejection_sampling else None,
            hidden_states=logits_output.hidden_states,
            bonus_tokens=next_token_ids,
            num_tokens_per_req=1,
            num_tokens_for_logprob_per_req=1,
            dsa_topk_indices=prefill_dsa_topk,
        )

    def _get_dsa_extend_topk_buf(self, num_tokens: int) -> torch.Tensor:
        """Lazily-grown int32 [num_tokens, index_topk] eager draft-extend seed buffer."""
        buf = self.dsa_extend_topk_buf
        if buf is None or buf.shape[0] < num_tokens:
            buf = torch.full(
                (num_tokens, self.dsa_index_topk),
                -1,
                dtype=torch.int32,
                device=self.device,
            )
            self.dsa_extend_topk_buf = buf
        return buf[:num_tokens]

    def _draft_extend_for_decode(
        self, batch: ScheduleBatch, batch_result: GenerationBatchResult
    ):
        # Batch 2: Draft extend
        draft_extend_input = EagleDraftExtendInput(
            hidden_states=batch_result.logits_output.hidden_states,
            # accept_lens includes the bonus token; correct drafts exclude it.
            num_correct_drafts=batch_result.accept_lens - 1,
            num_accept_tokens=batch_result.accept_lens,
            # Draft-extend fills the whole tree width (num_draft_tokens) per req,
            # not num_steps + 1, so DP MLP-sync padding stays consistent for topk > 1.
            num_tokens_per_req=self.speculative_num_draft_tokens,
            num_tokens_for_logprob_per_req=self.speculative_num_draft_tokens,
        )
        select_index = (
            torch.arange(
                0,
                len(batch.seq_lens) * self.speculative_num_draft_tokens,
                self.speculative_num_draft_tokens,
                device=self.device,
            )
            + batch_result.accept_lens
            - 1
        )

        # Cast to int64 before entering plan stream to avoid cross-stream
        # synchronization issues with .to() inside the plan stream context.
        next_token_ids = batch_result.next_token_ids.to(torch.int64)

        # Prepare for draft extend in a separate stream
        with self.plan_stream_ctx:
            forward_batch = prepare_for_draft_extend(
                draft_extend_input,
                batch,
                next_token_ids,
                self.speculative_num_draft_tokens,
                self.draft_runner,
                self.cuda_graph_runner_for_draft_extend,
                return_hidden_states_before_norm=False,
            )

        if self.plan_stream:
            torch.get_device_module(self.device).current_stream().wait_stream(
                self.plan_stream
            )

        # Run draft extend batch in the main compute stream
        can_cuda_graph = (
            self.cuda_graph_runner_for_draft_extend
            and self.cuda_graph_runner_for_draft_extend.can_run_graph(forward_batch)
        )

        # Eager path publishes the indexer top-k into a worker buffer (the graph
        # path uses the runner's static buffer). Gathered at select_index below.
        if self.seed_dsa_topk_from_draft_extend and not can_cuda_graph:
            forward_batch.spec_info.dsa_seed_topk_capture = (
                self._get_dsa_extend_topk_buf(forward_batch.input_ids.shape[0])
            )

        canary_ctx = (
            context_tuple(
                c.with_ops_outside_graph(
                    single_forward_indices=[0],
                    maybe_inaccurate_forward_batch=forward_batch,
                ),
                c.with_active_single_forward_manager(0),
            )
            if (c := self.draft_runner.canary_manager) is not None
            else contextlib.nullcontext()
        )
        with canary_ctx:
            if can_cuda_graph:
                draft_logits_output = self.cuda_graph_runner_for_draft_extend.execute(
                    forward_batch
                )
            else:
                draft_logits_output = self.draft_runner.forward(
                    forward_batch
                ).logits_output

        maybe_detect_nan(
            draft_logits_output.next_token_logits,
            f"draft_extend_for_decode (cuda_graph={can_cuda_graph})",
        )
        maybe_detect_inf(
            draft_logits_output.next_token_logits,
            f"draft_extend_for_decode (cuda_graph={can_cuda_graph})",
        )

        # Gather the per-request last-position indexer top-k as the next loop's
        # seed (select_index already picks the last accepted position per req).
        dsa_seed_topk_indices = None
        if self.seed_dsa_topk_from_draft_extend:
            if can_cuda_graph:
                dsa_extend_topk_capture = (
                    self.cuda_graph_runner_for_draft_extend.buffers.dsa_seed_topk_capture
                )
            else:
                dsa_extend_topk_capture = forward_batch.spec_info.dsa_seed_topk_capture
            # Fancy indexing returns a fresh tensor (detached from the buffer).
            dsa_seed_topk_indices = dsa_extend_topk_capture[select_index]

        # Reorganize the spec info for the next batch
        draft_logits_output.next_token_logits = draft_logits_output.next_token_logits[
            select_index
        ]
        if draft_logits_output.hidden_states is not None:
            draft_logits_output.hidden_states = draft_logits_output.hidden_states[
                select_index
            ]
        # The draft-extend graph only anchors full logits; selected-row topk is
        # owned by the worker for both graph and eager paths.
        if self.server_args.speculative_use_rejection_sampling:
            ret_draft_probs, ret_topk_p, ret_topk_index = sample_draft_proposal(
                draft_logits_output.next_token_logits,
                batch.sampling_info.temperatures,
            )
        elif self.topk == 1 and not _is_hip:
            # Gated to CUDA: see #26358 — ROCm's argmax tie-break corrupts
            # MTP draft selection on FP8 logits.
            ret_topk_index = torch.argmax(
                draft_logits_output.next_token_logits, dim=-1, keepdim=True
            )
            ret_topk_p = torch.ones_like(ret_topk_index, dtype=torch.float32)
            ret_draft_probs = None
        else:
            probs = renorm_draft_probs(
                draft_logits_output.next_token_logits,
                batch.sampling_info,
                self.server_args.speculative_use_rejection_sampling,
            )
            ret_topk_p, ret_topk_index = fast_topk(probs, self.topk, dim=-1)
            ret_draft_probs = None
        ret_hidden_states = draft_logits_output.hidden_states

        # Construct the return values
        next_draft_input = batch_result.next_draft_input
        (
            next_draft_input.topk_p,
            next_draft_input.topk_index,
            next_draft_input.hidden_states,
        ) = (
            ret_topk_p,
            ret_topk_index,
            ret_hidden_states,
        )
        if self.server_args.speculative_use_rejection_sampling:
            next_draft_input.draft_probs = ret_draft_probs
        if self.seed_dsa_topk_from_draft_extend:
            next_draft_input.dsa_topk_indices = dsa_seed_topk_indices


class EAGLEWorkerV2(BaseSpecWorker):
    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        ps: ParallelState,
        nccl_port: int,
        target_worker: TpModelWorker,
    ):
        # Parse arguments
        self.server_args = server_args
        self.topk = server_args.speculative_eagle_topk
        self.speculative_num_steps = server_args.speculative_num_steps
        self.speculative_num_draft_tokens = server_args.speculative_num_draft_tokens
        self.ps = ps
        self.gpu_id = gpu_id
        self.device = server_args.device
        self._target_worker = target_worker
        self.page_size = server_args.page_size
        self.speculative_algorithm = SpeculativeAlgorithm.from_string(
            server_args.speculative_algorithm
        )

        # Override the context length of the draft model to be the same as the target model.
        server_args.override(
            "spec_worker.match_target_context_length",
            context_length=target_worker.model_runner.model_config.context_len,
        )

        self._draft_worker = EagleDraftWorker(
            server_args,
            gpu_id,
            ps,
            nccl_port,
            target_worker,
        )

        # Adaptive speculative
        self.adaptive_controller: Optional[AdaptiveController] = None
        if server_args.speculative_adaptive:
            self.adaptive_controller = AdaptiveController(
                self,
                config_path=server_args.speculative_adaptive_config,
            )

        # Some dummy tensors
        self.num_new_pages_per_topk = torch.empty(
            (), dtype=torch.int64, device=self.device
        )
        self.extend_lens = torch.empty((), dtype=torch.int64, device=self.device)

        self.plan_stream, self.plan_stream_ctx = get_plan_stream(self.device)

    @property
    def war_fastpath_runner(self):
        # Per the base contract: the step's last shared-buffer-reading phase is
        # draft_extend, which runs on the draft runner.
        return self._draft_worker.draft_runner

    @property
    def spec_v2_attn_backends(self) -> tuple:
        # Every attn backend a spec_v2 forward touches; consumed by
        # decide_needs_cpu_seq_lens to gate the seq_lens_cpu D2H.
        return (
            self._target_worker.model_runner.attn_backend,
            self._draft_worker.draft_attn_backend,
            self._draft_worker.draft_extend_attn_backend
            or self._draft_worker.draft_runner.attn_backend,
        )

    def init_cuda_graphs(self):
        super().init_cuda_graphs()
        # Build adaptive runtime states after target and draft backends exist.
        if self.adaptive_controller is not None:
            with (
                self._draft_worker.draft_tp_context(
                    self._draft_worker.draft_runner.tp_group
                ),
                speculative_moe_backend_context(),
                speculative_moe_a2a_backend_context(),
            ):
                self.adaptive_controller.register(
                    SpecRuntimeState(
                        speculative_num_steps=self.speculative_num_steps,
                        speculative_num_draft_tokens=self.speculative_num_draft_tokens,
                        draft_attn_backend=self._draft_worker.draft_attn_backend,
                        cuda_graph_runner=self._draft_worker.cuda_graph_runner,
                        target_attn_backend=self._target_worker.model_runner.attn_backend,
                        target_graph_runner=self._target_worker.model_runner.decode_cuda_graph_runner,
                        draft_extend_attn_backend=self._draft_worker.draft_extend_attn_backend,
                        cuda_graph_runner_for_draft_extend=self._draft_worker.cuda_graph_runner_for_draft_extend,
                    )
                )
                self.adaptive_controller.init_states(
                    cuda_graph_bs=(
                        None
                        if check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED)
                        else self.server_args.cuda_graph_bs_decode
                    ),
                )

    def forward_batch_generation(self, batch: ScheduleBatch, on_publish=None):
        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            # Target prefill
            target_capture_mode = (
                CaptureHiddenMode.NULL
                if self.speculative_algorithm.is_standalone()
                else CaptureHiddenMode.FULL
            )
            batch_output = self.target_worker.forward_batch_generation(
                batch, capture_hidden_mode=target_capture_mode
            )

            # Spec_v2 convention: batch.seq_lens = length BEFORE this iter's tokens.
            # Extend processed L prompt tokens; next verify iter expects same L.
            batch_output.new_seq_lens = batch.seq_lens
            # Publish before draft_extend so the fence is at target-end.
            if on_publish is not None:
                on_publish(batch_output.new_seq_lens)

            # Draft prefill
            with (
                self.draft_worker.draft_tp_context(
                    self.draft_worker.draft_runner.tp_group
                ),
                speculative_moe_backend_context(),
                speculative_moe_a2a_backend_context(),
                spec_stage_span("draft_extend"),
            ):
                batch_output.next_draft_input = (
                    self.draft_worker._draft_extend_for_prefill(
                        batch,
                        batch_output.logits_output.hidden_states,
                        batch_output.next_token_ids,
                        batch_output.logits_output.mm_input_embeds,
                    )
                )
                return batch_output
        else:
            self.activate_step_by_batch(batch.seq_lens.shape[0])
            # entropy_gate needs the gate's mode/should_bypass_speculation
            # at THIS level (forward_batch_generation), not just inside
            # EagleDraftWorker.draft_forward (which fetches its own copy at
            # module scope, line ~815) -- draft_forward is never reached at
            # all on a bypassed step, so its own gate fetch can't be relied
            # on for the bypass decision itself.
            _mvss_gate = _budget_get_gate()

            if batch.spec_info is None:
                capture_mode = (
                    CaptureHiddenMode.NULL
                    if self.speculative_algorithm.is_standalone()
                    else CaptureHiddenMode.LAST
                )
                hidden_size, hidden_dtype = get_draft_recurrent_hidden_state_spec(
                    self.draft_worker.draft_runner
                )
                batch.spec_info = EagleDraftInput.create_idle_input(
                    device=self.device,
                    hidden_size=hidden_size,
                    dtype=hidden_dtype,
                    topk=self.topk,
                    capture_hidden_mode=capture_mode,
                    vocab_size=self.target_worker.model_config.vocab_size,
                )
            # h_mean at the point a bypass/gate decision would be made
            # (before draft() runs), independent of gate mode. Two
            # consumers: (1) STEP_TIME_LOG diagnostics below, unconditional
            # on mode, for calibrating h_cutoff-style thresholds; (2)
            # entropy_gate's actual should_bypass_speculation() decision,
            # which needs this SAME value (not a separate computation) so
            # the decision and the logged h always agree. Same computation
            # entropy_v6/v8/v9/v10 already do inside draft_forward, hoisted
            # up here since entropy_gate's bypass must be decided BEFORE
            # draft() is ever called (the trivial-verify branch never
            # reaches draft_forward at all, so draft_forward's own
            # _batch_h_mean computation is unreachable on a bypassed step).
            _step_h_mean = None
            if (_step_time_log_on or _mvss_gate.mode == "entropy_gate") and not batch.forward_mode.is_idle():
                _si = batch.spec_info
                if _si is not None and getattr(_si, "topk_p", None) is not None and self.topk > 1:
                    _stp = _si.topk_p.clamp_min(1e-30)
                    _stp = _stp / _stp.sum(dim=-1, keepdim=True)
                    _step_h_mean = float((-(_stp * _stp.log()).sum(dim=-1)).mean().item())
            if _step_time_log_on:
                torch.cuda.synchronize()
                _step_t0 = time.perf_counter()

            # entropy_gate: bypass SPECULATION ENTIRELY for this decode
            # step when the batch looks too uncertain to amortize the
            # draft+verify overhead (see should_bypass_speculation's
            # docstring and entropy_gate_h_cutoff's calibration note in
            # sglang_budget_gate.py). Deliberately NOT implemented as
            # budget_depth=0 -- the tree-draft/verify machinery assumes at
            # least one draft token and errors on an empty tree (spec
            # §5's explicit warning) -- instead reuses the EXISTING
            # speculative_num_steps==0 static-bypass code path
            # (_build_trivial_verify_input), which already builds a
            # correctly-shaped 1-token verify input and (unconditionally,
            # a few lines below) still runs _draft_extend_for_decode
            # afterward -- Strategy A (keep the drafter warm) for free,
            # with zero new bypass-path code. Two real upstream SGLang
            # bugs had to be fixed to make this reused path actually work
            # at topk>1 (see verify()'s draft_token_num fix a few methods
            # below) -- see this repo's git history for the fix.
            #
            # CORRECTNESS GUARD: _draft_extend_for_decode's select_index
            # (a few methods below) indexes into a speculative_num_draft_
            # tokens-wide KV block that only exists because a PRECEDING
            # real draft() call allocated it (prepare_for_draft). A row
            # fresh off prefill has NO such block yet -- prefill's own
            # _draft_extend_for_prefill uses a different, 1-token-wide
            # layout -- so bypassing on a row's first decode step causes an
            # illegal CUDA memory access (confirmed empirically: crashed
            # with exactly this error the first time this was tried without
            # the guard). Track per-Req whether a real draft() has ever run
            # for it (_entropy_gate_drafted, set below after a real draft()
            # call) and require EVERY row in the current batch to have it
            # before allowing a bypass -- decision granularity stays at the
            # batch level (spec §5), so one fresh row anywhere in the batch
            # forces a real draft() for the whole step, same as any other
            # batch-level gate decision here.
            _entropy_gate_all_drafted = all(
                getattr(_r, "_entropy_gate_drafted", False) for _r in batch.reqs
            )
            _entropy_gate_bypass = (
                _mvss_gate.mode == "entropy_gate"
                and _entropy_gate_all_drafted
                and _mvss_gate.should_bypass_speculation(_step_h_mean)
            )

            if self.speculative_num_steps == 0 or _entropy_gate_bypass:
                # Drafting disabled (high batch size), OR entropy_gate
                # decided this step's batch is too high-entropy to bother
                # drafting. _draft_extend below still runs, keeping draft
                # KV warm for when the batch shrinks / entropy drops.
                verify_input = self._build_trivial_verify_input(batch)
            else:
                with (
                    self.draft_worker.draft_tp_context(
                        self.draft_worker.draft_runner.tp_group
                    ),
                    speculative_moe_backend_context(),
                    speculative_moe_a2a_backend_context(),
                    spec_stage_span("draft"),
                ):
                    verify_input: EagleVerifyInput = self.draft_worker.draft(batch)
                if _mvss_gate.mode == "entropy_gate":
                    for _r in batch.reqs:
                        _r._entropy_gate_drafted = True
            assert verify_input.is_verify_input()
            batch.spec_info = verify_input
            batch_output = self.verify(batch)
            # FEATURE_LOG only: join this call's per-row draft-time features
            # (stashed by draft_forward on self.draft_worker) against
            # batch_output.accept_lens -- already a first-class
            # GenerationBatchResult field, no new patching of stock SGLang
            # code needed (accept_index, exact per-node accept/reject, is
            # NOT exposed the same way -- it's local inside run_eagle_verify
            # in eagle_worker_common.py; per-request accept_lens is the
            # ground truth actually available here). Row order is stable:
            # same batch, no reordering between draft() and verify().
            if _feature_log_on:
                _pending = getattr(self.draft_worker, '_feature_log_pending', None)
                if _pending is not None and batch_output.accept_lens is not None:
                    _accept_lens = batch_output.accept_lens.tolist()
                    _rows = []
                    for _ri, _al in enumerate(_accept_lens):
                        _rows.append({
                            "mode": _pending["mode"],
                            "accept_len": _al,
                            "h_mean": _pending["h_mean"][_ri],
                            "h_min": _pending["h_min"][_ri],
                            "pmax_mean": _pending["pmax_mean"][_ri],
                            "pmax_min": _pending["pmax_min"][_ri],
                            "margin_mean": _pending["margin_mean"][_ri],
                            "depth_reached": _pending["depth_reached"][_ri],
                            "batch_h_mean": _pending.get("batch_h_mean"),
                            "batch_h_std": _pending.get("batch_h_std"),
                            "batch_pmax_mean": _pending.get("batch_pmax_mean"),
                        })
                    _feature_log_write(_rows)
                self.draft_worker._feature_log_pending = None
            # TREE_DUMP only: same join pattern as FEATURE_LOG above, but
            # carries the full per-depth tree structure instead of scalar
            # aggregates. accept_lens gives each request's accepted-token
            # COUNT (real, from verify) -- the actual accepted TOKEN TEXT is
            # deliberately left to the analysis script via the HTTP response
            # text (matched by request order in the same batch), not
            # reconstructed here from predict/accept_index (accept_index
            # itself isn't exposed -- see the FEATURE_LOG comment above).
            if _tree_dump_on:
                _tpending = getattr(self.draft_worker, '_tree_dump_pending', None)
                if _tpending is not None and batch_output.accept_lens is not None:
                    _accept_lens2 = batch_output.accept_lens.tolist()
                    _tree_dump_write([{
                        "mode": _tpending["mode"],
                        "orig_bs": _tpending["orig_bs"],
                        "num_steps": _tpending["num_steps"],
                        "topk": _tpending["topk"],
                        "depths": _tpending["depths"],
                        "accept_lens": _accept_lens2,
                    }])
                self.draft_worker._tree_dump_pending = None
            # Publish before draft_extend so the fence is at verify-end.
            if on_publish is not None:
                on_publish(batch_output.new_seq_lens)
            if (
                self.speculative_num_steps == 0
                and envs.SGLANG_SPEC_SKIP_ZERO_STEP_DRAFT_EXTEND.get()
            ):
                self._stub_skipped_draft_extend(batch, batch_output)
            else:
                with (
                    self.draft_worker.draft_tp_context(
                        self.draft_worker.draft_runner.tp_group
                    ),
                    speculative_moe_backend_context(),
                    speculative_moe_a2a_backend_context(),
                    spec_stage_span("draft_extend"),
                ):
                    self.draft_worker._draft_extend_for_decode(batch, batch_output)

            if _step_time_log_on:
                torch.cuda.synchronize()
                _step_elapsed = time.perf_counter() - _step_t0
                _step_accept_lens = (
                    batch_output.accept_lens.tolist()
                    if batch_output.accept_lens is not None
                    else None
                )
                _step_mean_accept = (
                    sum(_step_accept_lens) / len(_step_accept_lens)
                    if _step_accept_lens
                    else None
                )
                _step_time_log_write({
                    "spec_steps": self.speculative_num_steps,
                    "batch_size": int(batch.seq_lens.shape[0]),
                    "h_mean": _step_h_mean,
                    "elapsed_s": _step_elapsed,
                    # mean accepted tokens PER ROW this step (includes the
                    # bonus token, same convention as accept_lens elsewhere
                    # in this file) -- needed to convert step wall-time into
                    # a per-TOKEN or throughput metric for entropy_gate's
                    # h_cutoff calibration, since a spec step always costs
                    # more wall-clock than a bypass step but can produce
                    # several accepted tokens per step where bypass produces
                    # exactly 1.
                    "mean_accept_len": _step_mean_accept,
                })

            return batch_output

    def _build_trivial_verify_input(self, batch: ScheduleBatch) -> EagleVerifyInput:
        """Build a 1-node EagleVerifyInput rooted at the previous bonus token.

        Used when ``speculative_num_steps == 0`` to skip drafting while still
        routing through the existing TARGET_VERIFY graph captured at
        ``draft_token_num=1``: the kernel always accepts the root and samples
        one new bonus token from target logits -- functionally a plain decode.
        """
        if batch.forward_mode.is_idle():
            return EagleVerifyInput.create_idle_input(
                topk=self.topk, spec_steps=0, num_verify_tokens=1, device=self.device
            )

        draft_input: EagleDraftInput = batch.spec_info
        bs = batch.seq_lens.shape[0]
        device = self.device

        retrieve_index = torch.arange(bs, dtype=torch.long, device=device).unsqueeze(1)
        retrieve_next_token = torch.full((bs, 1), -1, dtype=torch.long, device=device)
        retrieve_next_sibling = torch.full((bs, 1), -1, dtype=torch.long, device=device)

        attn_backend = self._target_worker.model_runner.attn_backend
        mask_buf, position_buf = attn_backend.get_verify_buffers_to_fill_after_draft()
        if mask_buf is not None:
            custom_mask = mask_buf
            custom_mask.fill_(True)
        else:
            if batch.seq_lens_sum is not None:
                seq_lens_sum = batch.seq_lens_sum
            elif batch.seq_lens_cpu is not None:
                seq_lens_sum = int(batch.seq_lens_cpu.sum())
            else:
                seq_lens_sum = bs * attn_backend.max_context_len
            custom_mask = torch.ones(seq_lens_sum + bs, dtype=torch.bool, device=device)

        if position_buf is not None:
            positions = position_buf
            positions[:bs].copy_(batch.seq_lens)
        else:
            positions = batch.seq_lens.to(torch.int64)

        return EagleVerifyInput(
            draft_token=draft_input.bonus_tokens,
            custom_mask=custom_mask,
            positions=positions,
            retrieve_index=retrieve_index,
            retrieve_next_token=retrieve_next_token,
            retrieve_next_sibling=retrieve_next_sibling,
            retrieve_cum_len=None,
            spec_steps=0,
            topk=self.topk,
            draft_token_num=1,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            seq_lens_sum=None,
            seq_lens_cpu=None,
        )

    def _stub_skipped_draft_extend(
        self, batch: ScheduleBatch, batch_output: GenerationBatchResult
    ) -> None:
        """Fill shape-valid stubs on next_draft_input when draft_extend is skipped.

        ``verify`` already set ``bonus_tokens`` (the only field the next steps=0
        verify reads). The overlap FutureMap still stashes topk_p/topk_index/
        hidden_states, so provide zeroed tensors of the right shape. They are never
        consumed while at steps=0; an upshift to steps>0 would draft from this stale
        state (cold recovery), which is the documented cost of this experimental flag.
        """
        next_draft_input: EagleDraftInput = batch_output.next_draft_input
        bs = batch.seq_lens.shape[0]
        device = self.device
        next_draft_input.topk_p = torch.zeros(
            (bs, self.topk), dtype=torch.float32, device=device
        )
        next_draft_input.topk_index = torch.zeros(
            (bs, self.topk), dtype=torch.int64, device=device
        )
        hidden_size, hidden_dtype = get_draft_recurrent_hidden_state_spec(
            self.draft_worker.draft_runner
        )
        if hidden_size is not None:
            next_draft_input.hidden_states = torch.zeros(
                (bs, hidden_size),
                dtype=hidden_dtype,
                device=device,
            )

    def on_verify_complete_cpu(
        self, num_correct_drafts_per_req: list[int], batch_size: int = 0
    ) -> None:
        if self.adaptive_controller is not None:
            self.adaptive_controller.on_verify_complete(
                num_correct_drafts_per_req, batch_size=batch_size
            )

    def activate_step_by_batch(self, batch_size: int) -> None:
        if self.adaptive_controller is not None:
            self.adaptive_controller.activate_step_by_batch(batch_size)

    # -- Adaptive speculative decoding protocol --

    def build_adaptive_runtime_state(
        self,
        speculative_num_steps: int,
        speculative_num_draft_tokens: int,
        cuda_graph_bs=None,
    ) -> SpecRuntimeState:
        """Build a SpecRuntimeState for the given step configuration."""
        tic = time.perf_counter()
        before_mem = get_available_gpu_memory(self.device, self.gpu_id)

        with self._override_worker_state(
            speculative_num_steps,
            speculative_num_draft_tokens,
            cuda_graph_bs=cuda_graph_bs,
        ):
            self._draft_worker.init_attention_backend()
            self._draft_worker._capture_cuda_graphs()

            # Build target attention backend and CUDA graph runner
            target_model_runner = self._target_worker.model_runner
            backup_init = target_model_runner.init_new_workspace
            try:
                target_attn_backend = target_model_runner._get_attention_backend(
                    init_new_workspace=True
                )
            finally:
                target_model_runner.init_new_workspace = backup_init

            target_graph_runner = None
            if not check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED):
                TargetGraphRunnerCls = (
                    NPUGraphRunner if _is_npu else DecodeCudaGraphRunner
                )
                target_graph_runner = TargetGraphRunnerCls(
                    target_model_runner,
                    attn_backend=target_attn_backend,
                    speculative_num_steps=speculative_num_steps,
                    speculative_num_draft_tokens=speculative_num_draft_tokens,
                )

            state = SpecRuntimeState(
                speculative_num_steps=speculative_num_steps,
                speculative_num_draft_tokens=speculative_num_draft_tokens,
                draft_attn_backend=self._draft_worker.draft_attn_backend,
                cuda_graph_runner=self._draft_worker.cuda_graph_runner,
                target_attn_backend=target_attn_backend,
                target_graph_runner=target_graph_runner,
                draft_extend_attn_backend=self._draft_worker.draft_extend_attn_backend,
                cuda_graph_runner_for_draft_extend=self._draft_worker.cuda_graph_runner_for_draft_extend,
            )

        after_mem = get_available_gpu_memory(self.device, self.gpu_id)
        log_info_on_rank0(
            logger,
            f"Built adaptive runtime state steps={speculative_num_steps}: "
            f"elapsed={time.perf_counter() - tic:.2f}s, "
            f"mem={(before_mem - after_mem):.2f}GB",
        )

        return state

    def apply_runtime_state(self, state: SpecRuntimeState) -> None:
        """Apply a pre-built runtime state to this worker."""
        if self.speculative_num_steps == state.speculative_num_steps:
            return

        log_info_on_rank0(
            logger,
            "Switch adaptive runtime state: "
            f"steps {self.speculative_num_steps} -> {state.speculative_num_steps}, "
            f"draft_tokens {self.speculative_num_draft_tokens} -> "
            f"{state.speculative_num_draft_tokens}",
        )

        # Top-level
        self.speculative_num_steps = state.speculative_num_steps
        self.speculative_num_draft_tokens = state.speculative_num_draft_tokens

        # Draft side
        dw = self._draft_worker
        dw.speculative_num_steps = state.speculative_num_steps
        dw.speculative_num_draft_tokens = state.speculative_num_draft_tokens
        dw.draft_attn_backend = state.draft_attn_backend
        dw.draft_runner.draft_attn_backend = state.draft_attn_backend
        dw.cuda_graph_runner = state.cuda_graph_runner
        dw.draft_extend_attn_backend = state.draft_extend_attn_backend
        # Keep the runner's attn_backend in step with the active draft-extend
        # backend (the draft-extend forward reads draft_runner.attn_backend);
        # mirrors init_attention_backend. When None, the runner keeps its
        # initialized backend (consistent across step configs).
        if state.draft_extend_attn_backend is not None:
            dw.draft_runner.attn_backend = state.draft_extend_attn_backend
        dw.cuda_graph_runner_for_draft_extend = state.cuda_graph_runner_for_draft_extend
        dw._rebuild_topk1_chain_buffers()

        # Target side
        self._target_worker.model_runner.attn_backend = state.target_attn_backend
        self._target_worker.model_runner.decode_cuda_graph_runner = (
            state.target_graph_runner
        )

        # Sync server_args
        self.server_args.override(
            "adaptive_spec.restore",
            speculative_num_steps=state.speculative_num_steps,
            speculative_num_draft_tokens=state.speculative_num_draft_tokens,
        )

    @contextlib.contextmanager
    def _override_worker_state(
        self,
        speculative_num_steps: int,
        speculative_num_draft_tokens: int,
        cuda_graph_bs: list[int] | None = None,
    ):
        """Temporarily override server_args and worker attributes for graph capture."""
        sa = self.server_args
        dw = self._draft_worker
        backup = (
            self.speculative_num_steps,
            self.speculative_num_draft_tokens,
            dw.speculative_num_steps,
            dw.speculative_num_draft_tokens,
            dw.draft_attn_backend,
            dw.draft_extend_attn_backend,
            dw.draft_runner.draft_attn_backend,
            dw.draft_runner.attn_backend,
            dw.cuda_graph_runner,
            dw.cuda_graph_runner_for_draft_extend,
            sa.speculative_num_steps,
            sa.speculative_num_draft_tokens,
            sa.cuda_graph_bs_decode,
            sa.disable_cuda_graph,
        )

        self.speculative_num_steps = speculative_num_steps
        self.speculative_num_draft_tokens = speculative_num_draft_tokens
        dw.speculative_num_steps = speculative_num_steps
        dw.speculative_num_draft_tokens = speculative_num_draft_tokens
        sa.override(
            "adaptive_spec.capture_override",
            speculative_num_steps=speculative_num_steps,
            speculative_num_draft_tokens=speculative_num_draft_tokens,
        )
        if cuda_graph_bs is not None:
            # BS-aware adaptive spec may prune cuda_graph_bs to an empty list
            # for steps that no BS range uses (e.g. step=1). Disable graph
            # capture for those steps; restore in finally so subsequent steps
            # are not affected.
            sa.override(
                "adaptive_spec.capture_override",
                cuda_graph_bs_decode=cuda_graph_bs,
                **({"disable_cuda_graph": True} if not cuda_graph_bs else {}),
            )
        dw._rebuild_topk1_chain_buffers()

        try:
            yield
        finally:
            (
                self.speculative_num_steps,
                self.speculative_num_draft_tokens,
                dw.speculative_num_steps,
                dw.speculative_num_draft_tokens,
                dw.draft_attn_backend,
                dw.draft_extend_attn_backend,
                dw.draft_runner.draft_attn_backend,
                dw.draft_runner.attn_backend,
                dw.cuda_graph_runner,
                dw.cuda_graph_runner_for_draft_extend,
            ) = backup[:10]
            sa.override(
                "adaptive_spec.capture_restore",
                speculative_num_steps=backup[10],
                speculative_num_draft_tokens=backup[11],
                cuda_graph_bs_decode=backup[12],
                disable_cuda_graph=backup[13],
            )
            dw._rebuild_topk1_chain_buffers()

    def verify(self, batch: ScheduleBatch):
        # BUGFIX: run_eagle_verify's tree-path compaction
        # (_compact_accept_to_front, eagle_worker_common.py:433-453) reshapes
        # tensors as (bs, num_draft_tokens, ...), where num_draft_tokens MUST
        # match the ACTUAL verify_input's tree size (draft_token_num), not
        # this worker's static launch-time speculative_num_draft_tokens
        # constant. Those two agree for every normal draft() call (steps>0),
        # but diverge for _build_trivial_verify_input's steps==0 bypass
        # (draft_token_num=1, e.g. vs speculative_num_draft_tokens=64) --
        # passing the static constant there crashes with
        # "RuntimeError: shape '[1, 64]' is invalid for input of size 1"
        # the moment topk>1 triggers finalize_tree_path's compaction (topk==1
        # skips it entirely, which is why this was never caught: single-chain
        # decoding never exercises this branch). Reading draft_token_num off
        # batch.spec_info (the actual EagleVerifyInput for THIS call) instead
        # of the worker's static field fixes both the steps==0 case and any
        # other future caller whose verify_input tree size doesn't match the
        # launch-time constant (e.g. entropy_gate's per-step bypass).
        verify_input: EagleVerifyInput = batch.spec_info
        return run_eagle_verify(
            batch,
            target_worker=self.target_worker,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            plan_stream=self.plan_stream,
            plan_stream_ctx=self.plan_stream_ctx,
            topk=self.topk,
            num_steps=self.speculative_num_steps,
            num_draft_tokens=verify_input.draft_token_num,
            device=self.device,
            metadata_ready_pre_pad=False,
            finalize_tree_path=True,
        )

    def update_weights_from_tensor(self, recv_req: UpdateWeightsFromTensorReqInput):
        monkey_patch_torch_reductions()
        named_tensors = MultiprocessingSerializer.deserialize(
            recv_req.serialized_named_tensors[self.ps.tp_rank]
        )
        success, message = (
            self.draft_worker.draft_runner.weight_updater.update_weights_from_tensor(
                named_tensors=named_tensors,
                load_format=recv_req.load_format,
            )
        )
        if not success:
            return success, message

        success, message = (
            self.target_worker.model_runner.weight_updater.update_weights_from_tensor(
                named_tensors=named_tensors,
                load_format=recv_req.load_format,
            )
        )
        return success, message
