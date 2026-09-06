import contextlib
import copy
import logging
import time
from dataclasses import replace
from typing import List, Optional

import torch


import sys as _mvss_sys
import os as _mvss_os
import json as _mvss_json
_mvss_gate_singleton = None


class _EntropyGateV2NoopSamplingFilter:


    def filter_batch(self, keep_indices, keep_indices_device):
        return None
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
    if _conf_dump_ctr % 40 != 0:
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


_feature_log_sentinel = '/home/ubuntu/sglang_work/feature_log.enable'
_feature_log_path = _mvss_os.environ.get('FEATURE_LOG_PATH', '/home/ubuntu/sglang_work/feature_log.jsonl')
_feature_log_fh = None


def _feature_log_on():

    return _mvss_os.path.exists(_feature_log_sentinel)
_feature_pending = {}


_tau_calib_sentinel = '/home/ubuntu/sglang_work/tau_calib.enable'
_tau_calib_log_path = _mvss_os.environ.get('TAU_CALIB_LOG_PATH', '/home/ubuntu/sglang_work/tau_calib.jsonl')
_tau_calib_log_fh = None
_TAU_CALIB_DEPTHS = (0, 2, 4)


def _tau_calib_on():
    return _mvss_os.path.exists(_tau_calib_sentinel)


def _tau_calib_log_write(rows):
    global _tau_calib_log_fh
    if not rows:
        return
    if _tau_calib_log_fh is None:
        _tau_calib_log_fh = open(_tau_calib_log_path, 'a')
    for r in rows:
        _tau_calib_log_fh.write(_mvss_json.dumps(r) + '\n')
    _tau_calib_log_fh.flush()


_echo_trunc_debug_sentinel = '/home/ubuntu/sglang_work/echo_trunc_debug.enable'
_echo_trunc_log_path = _mvss_os.environ.get('ECHO_TRUNC_LOG_PATH', '/home/ubuntu/sglang_work/echo_trunc_debug.jsonl')
_echo_trunc_log_fh = None


def _echo_trunc_debug_enabled():

    return _mvss_os.path.exists(_echo_trunc_debug_sentinel)


def _echo_trunc_log_write(rows):
    global _echo_trunc_log_fh
    if not rows:
        return
    if _echo_trunc_log_fh is None:
        _echo_trunc_log_fh = open(_echo_trunc_log_path, 'a')
    for r in rows:
        _echo_trunc_log_fh.write(_mvss_json.dumps(r) + '\n')
    _echo_trunc_log_fh.flush()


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


_tree_dump_on = _mvss_os.environ.get('TREE_DUMP', '0') == '1'
_tree_dump_path = _mvss_os.environ.get('TREE_DUMP_PATH', '/home/ubuntu/sglang_work/tree_dump.jsonl')
_tree_dump_fh = None
_tree_dump_pending = None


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


_step_time_log_sentinel = '/home/ubuntu/sglang_work/step_time_log.enable'
_step_time_log_path = _mvss_os.environ.get('STEP_TIME_LOG_PATH', '/home/ubuntu/sglang_work/step_time_log.jsonl')
_step_time_log_fh = None


def _step_time_log_enabled():

    return _mvss_os.path.exists(_step_time_log_sentinel)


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

    global _budget_gate_singleton, _budget_ctrl_mtime
    _ctrl = _mvss_os.environ.get('BUDGET_CONTROL_FILE',
                                 '/home/ubuntu/sglang_work/budget_control.json')
    try:
        _m = _mvss_os.stat(_ctrl).st_mtime
    except OSError:
        _m = None
    if _m is not None and _m != _budget_ctrl_mtime:
        import json as _bj
        _mvss_sys.path.insert(0, '/home/ubuntu/projects/Speculative_decode_Echo/budget_gate')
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
        _mvss_sys.path.insert(0, '/home/ubuntu/projects/Speculative_decode_Echo/budget_gate')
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
            _mvss_sys.path.insert(0, '/home/ubuntu/projects/Speculative_decode_Echo/budget_gate')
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
        _mvss_sys.path.insert(0, '/home/ubuntu/projects/Speculative_decode_Echo/budget_gate')
        from sglang_mvss_gate import Gate
        _mvss_gate_singleton = Gate.from_env()
        print(f'[MVSS] gate initialized: {_mvss_gate_singleton}', flush=True)
    return _mvss_gate_singleton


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

        self.server_args = server_args
        self.gpu_id = gpu_id
        self.ps = ps
        self.nccl_port = nccl_port
        self.target_worker = target_worker


        self.device = server_args.device
        self.topk = server_args.speculative_eagle_topk
        if self.server_args.speculative_use_rejection_sampling:
            assert self.topk == 1, "Chain speculative sampling supports only topk=1"
        self.speculative_num_steps = server_args.speculative_num_steps
        self.speculative_num_draft_tokens = server_args.speculative_num_draft_tokens
        self.speculative_algorithm = SpeculativeAlgorithm.from_string(
            server_args.speculative_algorithm
        )


        self._topk1_parents_prealloc = None
        self._topk1_score_indices_prealloc = None
        self._rebuild_topk1_chain_buffers()


        self._adaedl_chain_lambda: Optional[float] = None
        self._adaedl_chain_running_ar: float = 0.0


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

                ps=replace(ps, pp_rank=0),
                nccl_port=nccl_port,
                is_draft_worker=True,
            )


        self.draft_runner = self.draft_worker.model_runner
        self._init_dsa_index_share_state()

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


        hf_config = self.draft_runner.model_config.hf_config


        self.index_share_for_mtp_iteration = (
            getattr(hf_config, "index_share_for_mtp_iteration", False)
            and self.topk == 1
        )


        self.dsa_index_topk = getattr(hf_config, "index_topk", None)
        self.seed_dsa_topk_from_draft_extend = (
            self.index_share_for_mtp_iteration and self.dsa_index_topk is not None
        )

    def _rebuild_topk1_chain_buffers(self) -> None:


        if self.topk != 1:
            return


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


        parent_width = num_steps if num_steps > 1 else 0
        self._topk1_parents_prealloc = torch.arange(
            -1, parent_width - 1, dtype=torch.long, device=self.device
        ).repeat(max_bs, 1)
        self._topk1_score_indices_prealloc = torch.arange(
            num_steps, dtype=torch.long, device=self.device
        ).repeat(max_bs, 1)

    def init_token_map(self):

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
                    f'{ "hot_vocab_size": {len(self.hot_token_id)}} '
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


            if (
                hasattr(self.draft_runner.model, "load_lm_head_from_target")
                and self.draft_runner.model.load_lm_head_from_target
            ):
                self.draft_runner.model.set_embed_and_head(embed, head)
                maybe_share_target_lm_head()
            else:
                self.draft_runner.model.set_embed(embed)


            if self.draft_runner.model.hot_token_id is not None:
                self.hot_token_id = self.draft_runner.model.hot_token_id.to(
                    embed.device
                )

        else:
            if self.hot_token_id is not None:
                head = head.clone()
                self.hot_token_id = self.hot_token_id.to(head.device)
                head.data = head.data[self.hot_token_id]


            self.draft_runner.model.set_embed_and_head(embed, head)
            maybe_share_target_lm_head()

    def init_attention_backend(self):


        self.draft_extend_attn_backend = None

        draft_backend_factory = DraftBackendFactory(
            self.server_args,
            self.draft_runner,
            self.topk,
            self.speculative_num_steps,
            seed_dsa_topk_from_draft_extend=self.seed_dsa_topk_from_draft_extend,
        )


        self.draft_attn_backend = draft_backend_factory.create_decode_backend()


        self.draft_extend_attn_backend = (
            draft_backend_factory.create_draft_extend_backend()
        )

        self.draft_runner.draft_attn_backend = self.draft_attn_backend
        if self.draft_extend_attn_backend is not None:
            self.draft_runner.attn_backend = self.draft_extend_attn_backend
        self.tree_mask_mode = default_tree_mask_mode()

    def _capture_cuda_graphs(self):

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


            from sglang.srt.layers.attention.dsa_backend import (
                DeepseekSparseAttnBackend,
            )

            graph_supported_backend_types.append(DeepseekSparseAttnBackend)
            from sglang.srt.layers.attention.deepseek_v4_backend import (
                DeepseekV4AttnBackend,
            )

            graph_supported_backend_types.append(DeepseekV4AttnBackend)
        if _is_cuda:


            from sglang.srt.layers.attention.flashmla_backend import FlashMLABackend

            graph_supported_backend_types.append(FlashMLABackend)

        graph_supported_backend = isinstance(
            self.draft_extend_attn_backend,
            tuple(graph_supported_backend_types),
        )
        supports_cuda_draft_extend_graph = (
            _is_cuda or _is_musa
        ) and graph_supported_backend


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

            if can_cuda_graph:
                parent_list, top_scores_index, draft_tokens, draft_probs = (
                    self.cuda_graph_runner.execute(forward_batch)
                )
            else:
                if (
                    not forward_batch.forward_mode.is_idle()
                    and self.speculative_num_steps > 1
                ):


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

        spec_info: EagleDraftInput = forward_batch.spec_info
        out_cache_loc = forward_batch.out_cache_loc
        topk_p, topk_index, hidden_states = (
            spec_info.topk_p,
            spec_info.topk_index,
            spec_info.hidden_states,
        )

        maybe_detect_nan(topk_p, "draft_forward: NaN in initial topk_p from spec_info")


        if _feature_log_on():
            self._feature_log_pending = None
        if _tau_calib_on():
            self._tau_calib_pending = None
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


        score_list: List[torch.Tensor] = []
        token_list: List[torch.Tensor] = []
        parents_list: List[torch.Tensor] = []
        if self.server_args.speculative_use_rejection_sampling:
            draft_probs_list: List[torch.Tensor] = [spec_info.draft_probs]

        topk1_chain_fits = (
            self.topk == 1
            and topk_index.shape[0] <= self._topk1_parents_prealloc.shape[0]
        )


        _adaedl_chain_mode = _budget_get_gate().mode == "adaedl_chain"


        draft_tokens_topk1 = None
        if (
            topk1_chain_fits
            and _is_cuda
            and self.hot_token_id is None
            and not self.server_args.speculative_use_rejection_sampling
            and not _adaedl_chain_mode
        ):
            draft_tokens_topk1 = torch.empty(
                (topk_index.shape[0], self.speculative_num_steps),
                dtype=topk_index.dtype,
                device=topk_index.device,
            )
            draft_tokens_topk1[:, :1].copy_(topk_index)


        _orig_bs = forward_batch.batch_size
        _mvss_gate = _budget_get_gate()
        _mvss_active = (
            draft_tokens_topk1 is None
            and not self.server_args.speculative_use_rejection_sampling
        )


        _kv_occupancy = None
        if _mvss_gate.dynamic_budget and self.token_to_kv_pool_allocator is not None:
            _kv_pool_size = self.token_to_kv_pool_allocator.size
            if _kv_pool_size:
                _kv_occupancy = 1.0 - (
                    self.token_to_kv_pool_allocator.available_size() / _kv_pool_size
                )


        _batch_h_mean = None
        _batch_h_std = None
        _batch_pmax_mean = None
        if (_mvss_gate.mode in ("entropy_v6", "entropy_v7", "entropy_v8", "entropy_v9", "entropy_v10")
                or _feature_log_on()) and self.topk > 1:
            _p0 = topk_p.clamp_min(1e-30)
            _p0 = _p0 / _p0.sum(dim=-1, keepdim=True)
            _row_h = -(_p0 * _p0.log()).sum(dim=-1)
            _row_pmax = _p0.max(dim=-1).values
            _batch_h_mean = float(_row_h.mean().item())
            if _feature_log_on():
                _batch_h_std = float(_row_h.std(unbiased=False).item()) if _row_h.numel() > 1 else 0.0
                _batch_pmax_mean = float(_row_pmax.mean().item())

        _budget_max = int(round(
            _orig_bs * _mvss_gate.effective_budget_depth(_kv_occupancy, _batch_h_mean)
        ))
        _budget_used = _orig_bs
        _budget_depth_hist = []


        _mvss_gate._revival_spent_this_call = 0
        if _mvss_active:
            active_idx = torch.arange(_orig_bs, device=topk_p.device)


            cur_positions = forward_batch.positions.clone()
            orig_req_pool_indices = forward_batch.req_pool_indices
            orig_seq_lens = forward_batch.seq_lens


            cur_entropy_sum = torch.zeros(_orig_bs, device=topk_p.device)


            _row_tau_mult = None


            _adaedl_chain_h = None


            if _feature_log_on():
                _feat_h_sum = torch.zeros(_orig_bs, device=topk_p.device)
                _feat_h_min = torch.full((_orig_bs,), float('inf'), device=topk_p.device)
                _feat_pmax_sum = torch.zeros(_orig_bs, device=topk_p.device)
                _feat_pmax_min = torch.full((_orig_bs,), float('inf'), device=topk_p.device)
                _feat_margin_sum = torch.zeros(_orig_bs, device=topk_p.device)
                _feat_depth_count = torch.zeros(_orig_bs, device=topk_p.device)


                _feat_h_sum_final = torch.zeros(_orig_bs, device=topk_p.device)
                _feat_h_min_final = torch.full((_orig_bs,), float('inf'), device=topk_p.device)
                _feat_pmax_sum_final = torch.zeros(_orig_bs, device=topk_p.device)
                _feat_pmax_min_final = torch.full((_orig_bs,), float('inf'), device=topk_p.device)
                _feat_margin_sum_final = torch.zeros(_orig_bs, device=topk_p.device)
                _feat_depth_count_final = torch.zeros(_orig_bs, device=topk_p.device)

            if _tau_calib_on():


                _tau_calib_conf = torch.full((_orig_bs, len(_TAU_CALIB_DEPTHS)), float('nan'), device=topk_p.device)

            def _scatter_full(tensor, fill_value):

                shape = (_orig_bs,) + tuple(tensor.shape[1:])
                full = torch.full(shape, fill_value, dtype=tensor.dtype, device=tensor.device)
                full[active_idx] = tensor
                return full

            def _gather_csr_subset(kv_indptr_full, kv_indices_full, zid_active):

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


        if _adaedl_chain_mode and self._adaedl_chain_lambda is None:
            self._adaedl_chain_lambda = _mvss_gate._adaedl_effective_lambda_init()


        scores = None
        if self.index_share_for_mtp_iteration:
            forward_batch.reuse_dsa_topk_indices = True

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


            if i == self.speculative_num_steps - 1:
                break


            if _mvss_active:


                if scores is not None:
                    confidence = scores.reshape(scores.shape[0], -1).max(dim=-1).values
                else:
                    confidence = topk_p[:, 0]
                _max_rows = _budget_max - _budget_used


                _conf_dump(i, confidence)
                if _tau_calib_on() and i in _TAU_CALIB_DEPTHS:


                    _tau_calib_conf[active_idx, _TAU_CALIB_DEPTHS.index(i)] = confidence


                if _feature_log_on():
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


                if _mvss_gate.mode in ("entropy_v1", "entropy_v2", "entropy_v4"):
                    _dist = scores if scores is not None else topk_p.unsqueeze(1)
                    _p = _dist.reshape(_dist.shape[0], -1).clamp_min(1e-30)
                    _p = _p / _p.sum(dim=-1, keepdim=True)
                    cur_entropy_sum = cur_entropy_sum + (-(_p * _p.log()).sum(dim=-1))


                    _step_top1 = _p.max(dim=-1).values
                    keep_mask = _mvss_gate.select(
                        i, confidence, _max_rows,
                        entropy_sum=cur_entropy_sum, step_top1=_step_top1,
                        step_revival_cap=_budget_max,
                    )
                elif _mvss_gate.mode == "entropy_v5":


                    if i == 0:
                        _dist0 = topk_p.clamp_min(1e-30)
                        _dist0 = _dist0 / _dist0.sum(dim=-1, keepdim=True)
                        _h0 = -(_dist0 * _dist0.log()).sum(dim=-1)
                        _row_tau_mult = _mvss_gate.row_tau_mult(_h0)
                    keep_mask = _mvss_gate.select(
                        i, confidence, _max_rows, row_tau_mult=_row_tau_mult,
                        step_revival_cap=_budget_max,
                    )
                elif _mvss_gate.mode == "adaedl_chain":


                    if _adaedl_chain_h is None:
                        keep_mask = torch.ones(
                            active_idx.shape[0], dtype=torch.bool, device=topk_p.device
                        )
                    else:
                        keep_mask = _mvss_gate.should_continue_chain(
                            _adaedl_chain_h, self._adaedl_chain_lambda
                        )
                else:
                    keep_mask = _mvss_gate.select(
                        i, confidence, _max_rows,
                        step_revival_cap=_budget_max,
                    )


                keep_local = keep_mask.nonzero(as_tuple=True)[0]
                _budget_used += keep_local.numel()
                _budget_depth_hist.append(keep_local.numel())
                if _echo_trunc_debug_enabled():


                    _cut_local = (~keep_mask).nonzero(as_tuple=True)[0]
                    if _cut_local.numel() > 0:
                        _cut_orig_idx = active_idx[_cut_local]
                        _cut_conf = confidence[_cut_local]
                        _echo_trunc_log_write([
                            {
                                "depth": i,
                                "orig_row": int(_cut_orig_idx[_j].item()),
                                "confidence": float(_cut_conf[_j].item()),
                                "budget_used_before_cut": int(_budget_used - keep_local.numel()),
                                "max_rows": int(_max_rows),
                            }
                            for _j in range(_cut_local.numel())
                        ])
                if _feature_log_on():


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


                        cur_entropy_sum = cur_entropy_sum[keep_local].contiguous()
                    if _mvss_gate.mode == "entropy_v5" and _row_tau_mult is not None:


                        _row_tau_mult = _row_tau_mult[keep_local].contiguous()
                    if _feature_log_on():
                        _feat_h_sum = _feat_h_sum[keep_local].contiguous()
                        _feat_h_min = _feat_h_min[keep_local].contiguous()
                        _feat_pmax_sum = _feat_pmax_sum[keep_local].contiguous()
                        _feat_pmax_min = _feat_pmax_min[keep_local].contiguous()
                        _feat_margin_sum = _feat_margin_sum[keep_local].contiguous()
                        _feat_depth_count = _feat_depth_count[keep_local].contiguous()
                    topk_p = topk_p[keep_local].contiguous()
                    topk_index = topk_index[keep_local].contiguous()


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

                forward_batch.input_ids = input_ids


                if (
                    self.draft_runner.model_config.hf_config.architectures[0]
                    == "Qwen3MoeForCausalLMMTP"
                ):
                    out_cache_loc = out_cache_loc.contiguous()
                forward_batch.out_cache_loc = out_cache_loc[i]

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


            if _adaedl_chain_mode:
                _ace_logits = logits_output.next_token_logits
                _ace_logp = torch.log_softmax(_ace_logits.float(), dim=-1)
                _adaedl_chain_h = -(_ace_logp.exp() * _ace_logp).sum(dim=-1)
            if self.server_args.speculative_use_rejection_sampling:
                probs, topk_p, topk_index = sample_draft_proposal(
                    logits_output.next_token_logits,
                    forward_batch.sampling_info.temperatures,
                )
                draft_probs_list.append(probs)
                forward_batch.positions.add_(1)
            elif self.topk == 1 and not _is_hip:
                if _is_cuda:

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


        if _feature_log_on() and _mvss_active:
            _feat_h_sum_final[active_idx] = _feat_h_sum
            _feat_h_min_final[active_idx] = _feat_h_min
            _feat_pmax_sum_final[active_idx] = _feat_pmax_sum
            _feat_pmax_min_final[active_idx] = _feat_pmax_min
            _feat_margin_sum_final[active_idx] = _feat_margin_sum
            _feat_depth_count_final[active_idx] = _feat_depth_count


        if _feature_log_on() and _mvss_active:
            _dc = _feat_depth_count_final.clamp_min(1.0)
            self._feature_log_pending = {
                "mode": _mvss_gate.mode,
                "h_mean": (_feat_h_sum_final / _dc).tolist(),
                "h_min": _feat_h_min_final.tolist(),
                "pmax_mean": (_feat_pmax_sum_final / _dc).tolist(),
                "pmax_min": _feat_pmax_min_final.tolist(),
                "margin_mean": (_feat_margin_sum_final / _dc).tolist(),
                "depth_reached": _feat_depth_count_final.tolist(),


                "batch_h_mean": _batch_h_mean,
                "batch_h_std": _batch_h_std,
                "batch_pmax_mean": _batch_pmax_mean,
            }
        elif _feature_log_on():
            self._feature_log_pending = None

        if _tau_calib_on() and _mvss_active:
            self._tau_calib_pending = {
                "mode": _mvss_gate.mode,
                "conf": _tau_calib_conf.tolist(),
            }
        elif _tau_calib_on():
            self._tau_calib_pending = None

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


        if not batch.forward_mode.is_idle():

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


        batch.spec_info = EagleDraftExtendInput(
            hidden_states=target_hidden_states,

            num_tokens_per_req=1,
            num_tokens_for_logprob_per_req=1,
        )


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

        draft_extend_input = EagleDraftExtendInput(
            hidden_states=batch_result.logits_output.hidden_states,

            num_correct_drafts=batch_result.accept_lens - 1,
            num_accept_tokens=batch_result.accept_lens,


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


        next_token_ids = batch_result.next_token_ids.to(torch.int64)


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


        can_cuda_graph = (
            self.cuda_graph_runner_for_draft_extend
            and self.cuda_graph_runner_for_draft_extend.can_run_graph(forward_batch)
        )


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


        dsa_seed_topk_indices = None
        if self.seed_dsa_topk_from_draft_extend:
            if can_cuda_graph:
                dsa_extend_topk_capture = (
                    self.cuda_graph_runner_for_draft_extend.buffers.dsa_seed_topk_capture
                )
            else:
                dsa_extend_topk_capture = forward_batch.spec_info.dsa_seed_topk_capture

            dsa_seed_topk_indices = dsa_extend_topk_capture[select_index]


        draft_logits_output.next_token_logits = draft_logits_output.next_token_logits[
            select_index
        ]
        if draft_logits_output.hidden_states is not None:
            draft_logits_output.hidden_states = draft_logits_output.hidden_states[
                select_index
            ]


        if self.server_args.speculative_use_rejection_sampling:
            ret_draft_probs, ret_topk_p, ret_topk_index = sample_draft_proposal(
                draft_logits_output.next_token_logits,
                batch.sampling_info.temperatures,
            )
        elif self.topk == 1 and not _is_hip:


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

        self.server_args = server_args
        self.topk = server_args.speculative_eagle_topk
        self.speculative_num_steps = server_args.speculative_num_steps
        self.speculative_num_draft_tokens = server_args.speculative_num_draft_tokens


        self._launch_speculative_num_steps = server_args.speculative_num_steps


        self._launch_speculative_num_draft_tokens = (
            server_args.speculative_num_draft_tokens
        )
        self.ps = ps
        self.gpu_id = gpu_id
        self.device = server_args.device
        self._target_worker = target_worker
        self.page_size = server_args.page_size
        self.speculative_algorithm = SpeculativeAlgorithm.from_string(
            server_args.speculative_algorithm
        )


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


        self.adaptive_controller: Optional[AdaptiveController] = None
        if server_args.speculative_adaptive:
            self.adaptive_controller = AdaptiveController(
                self,
                config_path=server_args.speculative_adaptive_config,
            )


        self._entropy_gate_bypass_state: Optional[SpecRuntimeState] = None
        self._entropy_gate_normal_state: Optional[SpecRuntimeState] = None


        self._entropy_gate_v4_shrunk_state: Optional[SpecRuntimeState] = None
        self._entropy_gate_v4_shrunk_depth_built: Optional[int] = None


        self._entropy_gate_last_topk_p = None
        self._entropy_gate_last_topk_index = None
        self._entropy_gate_last_hidden_states = None


        self._entropy_gate_vocab_h = None


        self._entropy_gate_bypass_streak = 0


        self._entropy_gate_v5_shrunk = False
        self._entropy_gate_v5_accept_window: list = []


        self._entropy_gate_v6_shrunk = False
        self._entropy_gate_v6_h_window: list = []


        self._entropy_gate_shape_switches = 0
        self._entropy_gate_prev_shrunk = False


        self._adaedl_states: dict = {}


        self._adaedl_rung_idx: Optional[int] = None


        self._adaedl_lambda: Optional[float] = None
        self._adaedl_running_ar: float = 0.0


        self.num_new_pages_per_topk = torch.empty(
            (), dtype=torch.int64, device=self.device
        )
        self.extend_lens = torch.empty((), dtype=torch.int64, device=self.device)

        self.plan_stream, self.plan_stream_ctx = get_plan_stream(self.device)

    @property
    def war_fastpath_runner(self):


        return self._draft_worker.draft_runner

    @property
    def spec_v2_attn_backends(self) -> tuple:


        return (
            self._target_worker.model_runner.attn_backend,
            self._draft_worker.draft_attn_backend,
            self._draft_worker.draft_extend_attn_backend
            or self._draft_worker.draft_runner.attn_backend,
        )

    def init_cuda_graphs(self):
        super().init_cuda_graphs()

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

            target_capture_mode = (
                CaptureHiddenMode.NULL
                if self.speculative_algorithm.is_standalone()
                else CaptureHiddenMode.FULL
            )
            batch_output = self.target_worker.forward_batch_generation(
                batch, capture_hidden_mode=target_capture_mode
            )


            batch_output.new_seq_lens = batch.seq_lens

            if on_publish is not None:
                on_publish(batch_output.new_seq_lens)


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


            _step_time_log_on = _step_time_log_enabled()
            _step_h_mean = None


            _step_row_h = None
            _eg2_mode = _mvss_gate.mode == "entropy_gate_v2"


            _eg3_mode = _mvss_gate.mode == "entropy_gate_v3"


            if (
                _step_time_log_on
                or _mvss_gate.mode == "entropy_gate"
                or _mvss_gate.mode == "entropy_gate_v4"


                or _mvss_gate.mode == "entropy_gate_v5"


                or _mvss_gate.mode == "entropy_gate_v6"


                or _mvss_gate.mode == "adaedl"
                or _eg2_mode
                or _eg3_mode
            ) and not batch.forward_mode.is_idle():
                _si = batch.spec_info
                if _si is not None and getattr(_si, "topk_p", None) is not None and self.topk > 1:
                    _stp = _si.topk_p.clamp_min(1e-30)
                    _stp = _stp / _stp.sum(dim=-1, keepdim=True)
                    _row_h_t = -(_stp * _stp.log()).sum(dim=-1)
                    _step_h_mean = float(_row_h_t.mean().item())


                    if _eg2_mode or _eg3_mode or _step_time_log_on:
                        _step_row_h = _row_h_t.tolist()
            if _step_time_log_on:
                torch.cuda.synchronize()
                _step_t0 = time.perf_counter()


            _entropy_gate_all_drafted = all(
                getattr(_r, "_entropy_gate_drafted", False) for _r in batch.reqs
            )


            _entropy_gate_streak = getattr(self, "_entropy_gate_bypass_streak", 0)
            _entropy_gate_dwell = _mvss_gate.effective_dwell_steps(_step_h_mean)
            _entropy_gate_within_dwell = (
                _mvss_gate.mode == "entropy_gate"
                and not _mvss_gate.entropy_gate_warm_drafter_on_bypass
                and _entropy_gate_dwell > 0
                and _entropy_gate_streak < _entropy_gate_dwell
            )
            if _entropy_gate_within_dwell:
                _entropy_gate_bypass = _mvss_gate.mode == "entropy_gate" and _entropy_gate_all_drafted
            else:
                _entropy_gate_bypass = (
                    _mvss_gate.mode == "entropy_gate"
                    and _entropy_gate_all_drafted
                    and _mvss_gate.should_bypass_speculation(_step_h_mean)
                )
            if _mvss_gate.mode == "entropy_gate":
                self._entropy_gate_bypass_streak = (
                    _entropy_gate_streak + 1 if _entropy_gate_bypass else 0
                )
                if not _entropy_gate_bypass:


                    self._entropy_gate_vocab_h = None


            _entropy_gate_v4_mode = _mvss_gate.mode == "entropy_gate_v4"
            _entropy_gate_v4_shrink = (
                _entropy_gate_v4_mode
                and self._launch_speculative_num_steps != 0
                and not batch.forward_mode.is_idle()
                and _mvss_gate.should_shrink_speculation(_step_h_mean)
            )


            _entropy_gate_v5_mode = _mvss_gate.mode == "entropy_gate_v5"
            _entropy_gate_v5_eligible = (
                _entropy_gate_v5_mode
                and self._launch_speculative_num_steps != 0
                and not batch.forward_mode.is_idle()
            )
            _entropy_gate_v5_shrink = False
            if _entropy_gate_v5_eligible:
                if self._entropy_gate_v5_shrunk:


                    if _mvss_gate.should_exit_shrink_v5(
                        self._entropy_gate_v5_accept_window
                    ):
                        self._entropy_gate_v5_shrunk = False
                        self._entropy_gate_v5_accept_window = []
                    else:
                        _entropy_gate_v5_shrink = True
                elif _mvss_gate.should_enter_shrink_v5(_step_h_mean):


                    self._entropy_gate_v5_shrunk = True
                    self._entropy_gate_v5_accept_window = []
                    _entropy_gate_v5_shrink = True
            elif _entropy_gate_v5_mode:
                self._entropy_gate_v5_shrunk = False
                self._entropy_gate_v5_accept_window = []


            _entropy_gate_v6_mode = _mvss_gate.mode == "entropy_gate_v6"
            _entropy_gate_v6_eligible = (
                _entropy_gate_v6_mode
                and self._launch_speculative_num_steps != 0
                and not batch.forward_mode.is_idle()
            )
            _entropy_gate_v6_shrink = False
            if _entropy_gate_v6_eligible:
                if self._entropy_gate_v6_shrunk:


                    if _step_h_mean is not None:
                        self._entropy_gate_v6_h_window.append(float(_step_h_mean))


                        _v6_keep = max(1, int(_mvss_gate.entropy_gate_v6_exit_window))
                        if len(self._entropy_gate_v6_h_window) > _v6_keep:
                            del self._entropy_gate_v6_h_window[:-_v6_keep]
                    if _mvss_gate.should_exit_shrink_v6(
                        self._entropy_gate_v6_h_window
                    ):
                        self._entropy_gate_v6_shrunk = False
                        self._entropy_gate_v6_h_window = []
                    else:
                        _entropy_gate_v6_shrink = True
                elif _mvss_gate.should_enter_shrink_v6(_step_h_mean):


                    self._entropy_gate_v6_shrunk = True
                    self._entropy_gate_v6_h_window = []
                    _entropy_gate_v6_shrink = True
            elif _entropy_gate_v6_mode:
                self._entropy_gate_v6_shrunk = False
                self._entropy_gate_v6_h_window = []


            if _entropy_gate_v4_mode or _entropy_gate_v5_mode or _entropy_gate_v6_mode:
                _entropy_gate_cur_shrunk = (
                    _entropy_gate_v6_shrink if _entropy_gate_v6_mode
                    else (
                        _entropy_gate_v5_shrink if _entropy_gate_v5_mode
                        else _entropy_gate_v4_shrink
                    )
                )
                if _entropy_gate_cur_shrunk != self._entropy_gate_prev_shrunk:
                    self._entropy_gate_shape_switches += 1
                    self._entropy_gate_prev_shrunk = _entropy_gate_cur_shrunk


            _adaedl_mode = _mvss_gate.mode == "adaedl"
            _adaedl_eligible = (
                _adaedl_mode
                and self._launch_speculative_num_steps != 0
                and not batch.forward_mode.is_idle()
            )
            _adaedl_target_depth = None
            if _adaedl_eligible:
                _adaedl_depths = tuple(int(x) for x in _mvss_gate.adaedl_depths)
                if self._adaedl_rung_idx is None:
                    self._adaedl_rung_idx = len(_adaedl_depths) - 1
                if self._adaedl_lambda is None:
                    self._adaedl_lambda = _mvss_gate._adaedl_effective_lambda_init()
                self._adaedl_ensure_states(_adaedl_depths)
                if _step_h_mean is not None:
                    if _mvss_gate.should_shrink_adaedl(_step_h_mean, self._adaedl_lambda):
                        self._adaedl_rung_idx = max(0, self._adaedl_rung_idx - 1)
                    elif _mvss_gate.should_grow_adaedl(_step_h_mean, self._adaedl_lambda):
                        self._adaedl_rung_idx = min(
                            len(_adaedl_depths) - 1, self._adaedl_rung_idx + 1
                        )
                _adaedl_target_depth = _adaedl_depths[self._adaedl_rung_idx]
                _adaedl_cur_shrunk = self._adaedl_rung_idx != len(_adaedl_depths) - 1
                if _adaedl_cur_shrunk != self._entropy_gate_prev_shrunk:
                    self._entropy_gate_shape_switches += 1
                    self._entropy_gate_prev_shrunk = _adaedl_cur_shrunk
            elif _adaedl_mode:
                self._adaedl_rung_idx = None


            _eg2_kept = None
            _eg2_orig_reqs = None
            _eg2_orig_seq_lens = None
            _eg2_orig_spec_info = None
            _eg2_orig_req_pool_indices = None
            _eg2_orig_seq_lens_cpu = None
            _eg2_orig_sampling = None
            _eg3_excluded = None
            if (
                (_eg2_mode or _eg3_mode)
                and _step_row_h is not None
                and self._launch_speculative_num_steps != 0
                and not _entropy_gate_bypass
                and not batch.forward_mode.is_idle()
            ):
                _eg2_kept = (
                    _mvss_gate.select_kept_rows_by_entropy(_step_row_h)
                    if _eg2_mode
                    else _mvss_gate.select_kept_rows_by_entropy_v3(_step_row_h)
                )
            if _eg2_kept is not None:
                if _eg3_mode:


                    _kept_lookup = set(_eg2_kept)
                    _eg3_excluded = [
                        _i for _i in range(len(batch.reqs)) if _i not in _kept_lookup
                    ]


                    _eg2_orig_req_pool_indices = batch.req_pool_indices
                    _eg2_orig_seq_lens_cpu = batch.seq_lens_cpu


                _eg2_orig_reqs = list(batch.reqs)
                _eg2_orig_seq_lens = batch.seq_lens
                _eg2_orig_spec_info = batch.spec_info
                _eg2_keep_dev = torch.tensor(
                    _eg2_kept, dtype=torch.int64, device=batch.seq_lens.device
                )


                _eg2_orig_sampling = batch.sampling_info
                batch.spec_info = None
                batch.sampling_info = _EntropyGateV2NoopSamplingFilter()
                batch.filter_batch(keep_indices=_eg2_kept)
                if _eg2_orig_sampling is not None:
                    _eg2_si_new = copy.copy(_eg2_orig_sampling)
                    for _f in (
                        "temperatures",
                        "top_ps",
                        "top_ks",
                        "min_ps",
                        "sampling_seed",
                        "logit_bias",
                        "acc_additive_penalties",
                        "acc_scaling_penalties",
                        "rids_int",
                        "bootstrap_room_ids_int",
                    ):
                        _v = getattr(_eg2_si_new, _f, None)
                        if isinstance(_v, torch.Tensor) and _v.shape[0] == len(_eg2_orig_reqs):
                            setattr(_eg2_si_new, _f, _v[_eg2_keep_dev])
                    for _f in ("grammars", "custom_params", "return_sampling_masks"):
                        _v = getattr(_eg2_si_new, _f, None)
                        if isinstance(_v, list) and len(_v) == len(_eg2_orig_reqs):
                            setattr(_eg2_si_new, _f, [_v[_i] for _i in _eg2_kept])
                    batch.sampling_info = _eg2_si_new
                _eg2_si = _eg2_orig_spec_info
                _eg2_new_si = copy.copy(_eg2_si)
                for _f in ("topk_p", "topk_index", "hidden_states",
                           "bonus_tokens", "draft_probs", "dsa_topk_indices",
                           "future_indices"):
                    _v = getattr(_eg2_si, _f, None)
                    if isinstance(_v, torch.Tensor) and _v.shape[0] == len(_eg2_orig_reqs):
                        setattr(_eg2_new_si, _f, _v[_eg2_keep_dev])
                batch.spec_info = _eg2_new_si

            if _step_time_log_on:


                _step_draft_elapsed = None
            if self._launch_speculative_num_steps == 0:


                verify_input = self._build_trivial_verify_input(batch)
            elif _entropy_gate_bypass:


                self._entropy_gate_ensure_shape_states()
                self.apply_runtime_state(self._entropy_gate_bypass_state)
                verify_input = self._build_trivial_verify_input(batch)
            else:
                if _entropy_gate_v4_mode or _entropy_gate_v5_mode or _entropy_gate_v6_mode:


                    _v4_depth = max(1, int(_mvss_gate.entropy_gate_v4_shrunk_depth))
                    self._entropy_gate_v4_ensure_shrunk_state(_v4_depth)
                    _entropy_gate_use_shrunk = (
                        _entropy_gate_v6_shrink if _entropy_gate_v6_mode
                        else (
                            _entropy_gate_v5_shrink if _entropy_gate_v5_mode
                            else _entropy_gate_v4_shrink
                        )
                    )
                    self.apply_runtime_state(
                        self._entropy_gate_v4_shrunk_state
                        if _entropy_gate_use_shrunk
                        else self._entropy_gate_normal_state
                    )
                elif _adaedl_mode and _adaedl_target_depth is not None:


                    self.apply_runtime_state(self._adaedl_states[_adaedl_target_depth])
                elif self._entropy_gate_normal_state is not None:


                    self.apply_runtime_state(self._entropy_gate_normal_state)
                if _step_time_log_on:
                    torch.cuda.synchronize()
                    _step_draft_t0 = time.perf_counter()
                with (
                    self.draft_worker.draft_tp_context(
                        self.draft_worker.draft_runner.tp_group
                    ),
                    speculative_moe_backend_context(),
                    speculative_moe_a2a_backend_context(),
                    spec_stage_span("draft"),
                ):
                    verify_input: EagleVerifyInput = self.draft_worker.draft(batch)
                if _step_time_log_on:
                    torch.cuda.synchronize()
                    _step_draft_elapsed = time.perf_counter() - _step_draft_t0
                if _mvss_gate.mode == "entropy_gate":
                    for _r in batch.reqs:
                        _r._entropy_gate_drafted = True
            assert verify_input.is_verify_input()
            batch.spec_info = verify_input
            if _step_time_log_on:
                torch.cuda.synchronize()
                _step_verify_t0 = time.perf_counter()
            batch_output = self.verify(batch)
            if _step_time_log_on:
                torch.cuda.synchronize()
                _step_verify_elapsed = time.perf_counter() - _step_verify_t0


            if _entropy_gate_v5_shrink and batch_output.accept_lens is not None:
                _v5_ceiling = _mvss_gate.entropy_gate_v5_shrunk_accept_ceiling()
                _v5_lens = batch_output.accept_lens.tolist()
                if _v5_lens:
                    self._entropy_gate_v5_accept_window.append(
                        sum(1 for _al in _v5_lens if _al >= _v5_ceiling)
                        / len(_v5_lens)
                    )


                    _v5_keep = max(1, int(_mvss_gate.entropy_gate_v5_exit_window))
                    if len(self._entropy_gate_v5_accept_window) > _v5_keep:
                        del self._entropy_gate_v5_accept_window[:-_v5_keep]


            if _adaedl_eligible and batch_output.accept_lens is not None:
                _adaedl_lens = batch_output.accept_lens.tolist()
                if _adaedl_lens:
                    _adaedl_max_depth = max(_adaedl_depths)
                    _adaedl_realized_ar = (
                        sum(_adaedl_lens) / len(_adaedl_lens)
                    ) / (_adaedl_max_depth + 1)
                    self._adaedl_lambda, self._adaedl_running_ar = (
                        _mvss_gate.adaedl_update_lambda(
                            self._adaedl_lambda,
                            _adaedl_realized_ar,
                            self._adaedl_running_ar,
                        )
                    )


            _adaedl_chain_eligible = (
                _mvss_gate.mode == "adaedl_chain"
                and _mvss_gate.entropy_gate_bypass_enabled
                and self._launch_speculative_num_steps != 0
                and not batch.forward_mode.is_idle()
            )
            if _adaedl_chain_eligible and batch_output.accept_lens is not None:
                _ace_lens = batch_output.accept_lens.tolist()
                if _ace_lens:
                    _ace_realized_ar = (
                        sum(_ace_lens) / len(_ace_lens)
                    ) / (self.speculative_num_steps + 1)


                    self._draft_worker._adaedl_chain_lambda, self._draft_worker._adaedl_chain_running_ar = (
                        _mvss_gate.adaedl_update_lambda(
                            self._draft_worker._adaedl_chain_lambda,
                            _ace_realized_ar,
                            self._draft_worker._adaedl_chain_running_ar,
                        )
                    )


            _eg3_excl_output = None
            if _eg3_mode and _eg3_excluded:
                self._entropy_gate_ensure_shape_states()
                self.apply_runtime_state(self._entropy_gate_bypass_state)
                try:
                    _eg3_excl_output = self._entropy_gate_v3_run_excluded(
                        batch,
                        _eg3_excluded,
                        _eg2_orig_reqs,
                        _eg2_orig_seq_lens,
                        _eg2_orig_seq_lens_cpu,
                        _eg2_orig_req_pool_indices,
                        _eg2_orig_spec_info,
                        _eg2_orig_sampling,
                    )
                finally:


                    self.apply_runtime_state(self._entropy_gate_normal_state)


            if _mvss_gate.mode == "entropy_gate" and _step_time_log_on:


                _ntl_diag = batch_output.logits_output.next_token_logits
                _dtn = verify_input.draft_token_num
                _bs_diag = _ntl_diag.shape[0] // _dtn
                _root_logits = _ntl_diag.view(_bs_diag, _dtn, -1)[:, 0, :]
                _root_probs = torch.softmax(_root_logits.float(), dim=-1)
                self._entropy_gate_vocab_h_diag = float(
                    (-(_root_probs * _root_probs.clamp_min(1e-30).log()).sum(dim=-1)).mean().item()
                )
            if _mvss_gate.mode == "entropy_gate" and _entropy_gate_bypass:
                _ntl = batch_output.logits_output.next_token_logits
                _probs = torch.softmax(_ntl.float(), dim=-1)
                self._entropy_gate_vocab_h = float(
                    (-(_probs * _probs.clamp_min(1e-30).log()).sum(dim=-1)).mean().item()
                )


            if _feature_log_on():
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


            if _tau_calib_on():
                _pending = getattr(self.draft_worker, '_tau_calib_pending', None)
                if _pending is not None and batch_output.accept_lens is not None:
                    _accept_lens = batch_output.accept_lens.tolist()
                    _rows = []
                    for _ri, _al in enumerate(_accept_lens):
                        for _di, _d in enumerate(_TAU_CALIB_DEPTHS):
                            _conf = _pending["conf"][_ri][_di]
                            if _conf != _conf:
                                continue
                            _rows.append({
                                "mode": _pending["mode"],
                                "depth": _d,
                                "confidence": _conf,
                                "accept_len": _al,
                                "accepted_past_depth": _al > _d,
                            })
                    _tau_calib_log_write(_rows)
                self.draft_worker._tau_calib_pending = None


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


            if _eg2_mode and _eg2_kept is not None and batch_output.new_seq_lens is not None:
                batch_output.new_seq_lens = self._entropy_gate_v2_scatter_rows(
                    batch_output.new_seq_lens,
                    _eg2_kept,
                    len(_eg2_orig_reqs),
                    excluded_fill=_eg2_orig_seq_lens,
                )


            if (
                _eg3_mode
                and _eg3_excl_output is not None
                and batch_output.new_seq_lens is not None
                and _eg3_excl_output.new_seq_lens is not None
            ):
                _eg3_nsl = self._entropy_gate_v2_scatter_rows(
                    batch_output.new_seq_lens,
                    _eg2_kept,
                    len(_eg2_orig_reqs),
                    excluded_fill=0,
                )
                _eg3_nsl[
                    torch.as_tensor(
                        _eg3_excluded, dtype=torch.int64, device=_eg3_nsl.device
                    )
                ] = _eg3_excl_output.new_seq_lens.to(dtype=_eg3_nsl.dtype)
                batch_output.new_seq_lens = _eg3_nsl

            if on_publish is not None:
                on_publish(batch_output.new_seq_lens)


            _entropy_gate_is_probe_step = (
                _entropy_gate_bypass
                and _mvss_gate.entropy_gate_probe_interval > 0
                and (self._entropy_gate_bypass_streak % _mvss_gate.entropy_gate_probe_interval) == 0
            )
            _entropy_gate_skip_extend = (
                _entropy_gate_bypass
                and not _mvss_gate.entropy_gate_warm_drafter_on_bypass
                and not _entropy_gate_is_probe_step
            )
            if (
                self.speculative_num_steps == 0
                and envs.SGLANG_SPEC_SKIP_ZERO_STEP_DRAFT_EXTEND.get()
            ):
                self._stub_skipped_draft_extend(batch, batch_output)
            elif _entropy_gate_skip_extend:
                self._entropy_gate_stub_skipped_draft_extend(batch, batch_output)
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
                if _mvss_gate.mode == "entropy_gate":


                    _ndi = batch_output.next_draft_input
                    self._entropy_gate_last_topk_p = _ndi.topk_p
                    self._entropy_gate_last_topk_index = _ndi.topk_index
                    self._entropy_gate_last_hidden_states = _ndi.hidden_states


            if _eg2_mode and _eg2_kept is not None:
                self._entropy_gate_v2_reexpand_output(
                    batch_output,
                    _eg2_kept,
                    _eg2_orig_reqs,
                    _eg2_orig_seq_lens,
                    _eg2_orig_spec_info,
                )
            elif _eg3_mode and _eg2_kept is not None and _eg3_excl_output is not None:


                self._entropy_gate_v3_merge_outputs(
                    batch_output,
                    _eg3_excl_output,
                    _eg2_kept,
                    _eg3_excluded,
                    len(_eg2_orig_reqs),
                )
                self._entropy_gate_v3_merge_draft_input(
                    batch_output,
                    _eg3_excl_output,
                    _eg2_kept,
                    _eg3_excluded,
                    len(_eg2_orig_reqs),
                    _eg2_orig_spec_info,
                )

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


                    "row_h_values": _step_row_h,
                    "elapsed_s": _step_elapsed,


                    "mean_accept_len": _step_mean_accept,


                    "vocab_h_mean": self._entropy_gate_vocab_h if _mvss_gate.mode == "entropy_gate" else None,


                    "vocab_h_diag": getattr(self, "_entropy_gate_vocab_h_diag", None) if _mvss_gate.mode == "entropy_gate" else None,


                    "draft_elapsed_s": _step_draft_elapsed,
                    "verify_elapsed_s": _step_verify_elapsed,


                    "shrunk": (
                        _entropy_gate_v6_shrink if _entropy_gate_v6_mode
                        else (
                            _entropy_gate_v5_shrink if _entropy_gate_v5_mode
                            else (_entropy_gate_v4_shrink if _entropy_gate_v4_mode else None)
                        )
                    ),
                    "switches": (
                        self._entropy_gate_shape_switches
                        if (_entropy_gate_v4_mode or _entropy_gate_v5_mode
                            or _entropy_gate_v6_mode) else None
                    ),
                    "v5_window": (
                        list(self._entropy_gate_v5_accept_window)
                        if _entropy_gate_v5_mode else None
                    ),


                    "v6_window": (
                        list(self._entropy_gate_v6_h_window)
                        if _entropy_gate_v6_mode else None
                    ),
                    "v6_window_avg": (
                        (sum(self._entropy_gate_v6_h_window)
                         / len(self._entropy_gate_v6_h_window))
                        if (_entropy_gate_v6_mode and self._entropy_gate_v6_h_window)
                        else None
                    ),
                })

            return batch_output

    def _entropy_gate_v3_run_excluded(
        self,
        batch: ScheduleBatch,
        excluded: List[int],
        orig_reqs: list,
        orig_seq_lens: torch.Tensor,
        orig_seq_lens_cpu,
        orig_req_pool_indices: torch.Tensor,
        orig_spec_info: EagleDraftInput,
        orig_sampling_info,
    ) -> GenerationBatchResult:

        _sub = copy.copy(batch)
        _idx = torch.as_tensor(
            excluded, dtype=torch.int64, device=orig_seq_lens.device
        )

        _sub.reqs = [orig_reqs[_i] for _i in excluded]
        _sub.req_pool_indices = orig_req_pool_indices[_idx]
        _sub.seq_lens = orig_seq_lens[_idx]
        if isinstance(orig_seq_lens_cpu, torch.Tensor):
            _sub.seq_lens_cpu = orig_seq_lens_cpu[_idx.cpu()]
        _sub.seq_lens_sum = int(_sub.seq_lens.sum().item())


        _sub.out_cache_loc = None


        if orig_sampling_info is not None:
            _sub_si = copy.copy(orig_sampling_info)
            for _f in (
                "temperatures",
                "top_ps",
                "top_ks",
                "min_ps",
                "sampling_seed",
                "logit_bias",
                "acc_additive_penalties",
                "acc_scaling_penalties",
                "rids_int",
                "bootstrap_room_ids_int",
            ):
                _v = getattr(_sub_si, _f, None)
                if isinstance(_v, torch.Tensor) and _v.shape[0] == len(orig_reqs):
                    setattr(_sub_si, _f, _v[_idx])
            for _f in ("grammars", "custom_params", "return_sampling_masks"):
                _v = getattr(_sub_si, _f, None)
                if isinstance(_v, list) and len(_v) == len(orig_reqs):
                    setattr(_sub_si, _f, [_v[_i] for _i in excluded])
            _sub.sampling_info = _sub_si


        _sub_di = copy.copy(orig_spec_info)
        for _f in ("topk_p", "topk_index", "hidden_states", "bonus_tokens",
                   "draft_probs", "dsa_topk_indices", "future_indices"):
            _v = getattr(orig_spec_info, _f, None)
            if isinstance(_v, torch.Tensor) and _v.shape[0] == len(orig_reqs):
                setattr(_sub_di, _f, _v[_idx])
        _sub.spec_info = _sub_di

        _verify_input = self._build_trivial_verify_input(_sub)
        assert _verify_input.is_verify_input()
        _sub.spec_info = _verify_input
        return self.verify(_sub)

    def _entropy_gate_v3_merge_outputs(
        self,
        kept_output: GenerationBatchResult,
        excl_output: GenerationBatchResult,
        kept_indices: List[int],
        excluded: List[int],
        orig_bs: int,
    ) -> None:


        for _field in ("accept_lens", "new_seq_lens"):
            _kv = getattr(kept_output, _field, None)
            _ev = getattr(excl_output, _field, None)
            if not isinstance(_kv, torch.Tensor):
                continue
            if _kv.shape[0] != len(kept_indices):


                if _kv.shape[0] == orig_bs and isinstance(_ev, torch.Tensor):
                    _kv[
                        torch.as_tensor(
                            excluded, dtype=torch.int64, device=_kv.device
                        )
                    ] = _ev.to(dtype=_kv.dtype)
                continue
            _out = self._entropy_gate_v2_scatter_rows(
                _kv, kept_indices, orig_bs, excluded_fill=0
            )
            if isinstance(_ev, torch.Tensor):
                _out[
                    torch.as_tensor(excluded, dtype=torch.int64, device=_out.device)
                ] = _ev.to(dtype=_out.dtype)
            setattr(kept_output, _field, _out)


        _stride = kept_output.speculative_num_draft_tokens
        _knti = kept_output.next_token_ids
        _enti = excl_output.next_token_ids
        if (
            isinstance(_knti, torch.Tensor)
            and _stride
            and _knti.shape[0] == len(kept_indices) * _stride
        ):
            _kept_rows = _knti.reshape(len(kept_indices), _stride)
            _merged = self._entropy_gate_v2_scatter_rows(
                _kept_rows, kept_indices, orig_bs, excluded_fill=0
            )
            if isinstance(_enti, torch.Tensor) and excluded:
                _e_stride = max(1, _enti.numel() // len(excluded))
                _e_rows = _enti.reshape(len(excluded), _e_stride)
                _e_idx = torch.as_tensor(
                    excluded, dtype=torch.int64, device=_merged.device
                )


                _w = min(_e_stride, _stride)
                _merged[_e_idx, :_w] = _e_rows[:, :_w].to(dtype=_merged.dtype)
            kept_output.next_token_ids = _merged.reshape(-1)

    def _entropy_gate_v3_merge_draft_input(
        self,
        kept_output: GenerationBatchResult,
        excl_output: GenerationBatchResult,
        kept_indices: List[int],
        excluded: List[int],
        orig_bs: int,
        orig_spec_info: EagleDraftInput,
    ) -> None:

        _ndi = kept_output.next_draft_input
        if _ndi is None:
            return
        _e_ndi = getattr(excl_output, "next_draft_input", None)
        _e_idx = torch.as_tensor(excluded, dtype=torch.int64) if excluded else None
        for _field in (
            "bonus_tokens",
            "topk_p",
            "topk_index",
            "hidden_states",
            "draft_probs",
            "dsa_topk_indices",
        ):
            _kept_v = getattr(_ndi, _field, None)
            if not isinstance(_kept_v, torch.Tensor):
                continue
            if _kept_v.shape[0] != len(kept_indices):
                continue
            _prev_v = getattr(orig_spec_info, _field, None)
            _fill = (
                _prev_v
                if isinstance(_prev_v, torch.Tensor) and _prev_v.shape[0] == orig_bs
                else 0
            )
            _out = self._entropy_gate_v2_scatter_rows(
                _kept_v, kept_indices, orig_bs, excluded_fill=_fill
            )


            _e_v = getattr(_e_ndi, _field, None) if _e_ndi is not None else None
            if (
                _e_idx is not None
                and isinstance(_e_v, torch.Tensor)
                and _e_v.shape[0] == len(excluded)
                and tuple(_e_v.shape[1:]) == tuple(_out.shape[1:])
            ):
                _out[_e_idx.to(_out.device)] = _e_v.to(
                    dtype=_out.dtype, device=_out.device
                )
            setattr(_ndi, _field, _out)

    def _entropy_gate_ensure_shape_states(self) -> None:

        if self._entropy_gate_bypass_state is not None:
            return
        with (
            self.draft_worker.draft_tp_context(
                self.draft_worker.draft_runner.tp_group
            ),
            speculative_moe_backend_context(),
            speculative_moe_a2a_backend_context(),
        ):
            self._entropy_gate_normal_state = self.build_adaptive_runtime_state(
                self.speculative_num_steps, self.speculative_num_draft_tokens
            )
            self._entropy_gate_bypass_state = self.build_adaptive_runtime_state(
                0, 1
            )

    def _entropy_gate_v4_ensure_shrunk_state(self, shrunk_depth: int) -> None:

        if (
            self._entropy_gate_v4_shrunk_state is not None
            and self._entropy_gate_v4_shrunk_depth_built == shrunk_depth
        ):
            return
        _draft_tokens = max(2, int(shrunk_depth) * int(self.topk))
        with (
            self.draft_worker.draft_tp_context(
                self.draft_worker.draft_runner.tp_group
            ),
            speculative_moe_backend_context(),
            speculative_moe_a2a_backend_context(),
        ):
            if self._entropy_gate_normal_state is None:


                self._entropy_gate_normal_state = self.build_adaptive_runtime_state(
                    self._launch_speculative_num_steps,
                    self._launch_speculative_num_draft_tokens,
                )
            self._entropy_gate_v4_shrunk_state = self.build_adaptive_runtime_state(
                int(shrunk_depth), _draft_tokens
            )
        self._entropy_gate_v4_shrunk_depth_built = int(shrunk_depth)

    def _adaedl_ensure_states(self, depths: tuple) -> None:

        if self._adaedl_states.get("_depths_built") == tuple(depths):
            return
        with (
            self.draft_worker.draft_tp_context(
                self.draft_worker.draft_runner.tp_group
            ),
            speculative_moe_backend_context(),
            speculative_moe_a2a_backend_context(),
        ):
            _states = {}
            for _depth in depths:
                _depth = int(_depth)
                _draft_tokens = max(2, _depth * int(self.topk))
                _states[_depth] = self.build_adaptive_runtime_state(
                    _depth, _draft_tokens
                )
        _states["_depths_built"] = tuple(depths)
        self._adaedl_states = _states

    @staticmethod
    def _entropy_gate_v2_scatter_rows(
        kept_tensor: torch.Tensor,
        kept_indices: List[int],
        orig_bs: int,
        *,
        excluded_fill,
    ) -> torch.Tensor:

        out_shape = (orig_bs,) + tuple(kept_tensor.shape[1:])
        if isinstance(excluded_fill, torch.Tensor) and tuple(
            excluded_fill.shape
        ) == out_shape:
            out = excluded_fill.to(
                dtype=kept_tensor.dtype, device=kept_tensor.device
            ).clone()
        elif isinstance(excluded_fill, torch.Tensor):


            out = torch.zeros(
                out_shape, dtype=kept_tensor.dtype, device=kept_tensor.device
            )
        else:
            out = torch.full(
                out_shape,
                excluded_fill,
                dtype=kept_tensor.dtype,
                device=kept_tensor.device,
            )
        idx = torch.as_tensor(kept_indices, dtype=torch.int64, device=kept_tensor.device)
        out[idx] = kept_tensor
        return out

    def _entropy_gate_v2_reexpand_output(
        self,
        batch_output: GenerationBatchResult,
        kept_indices: List[int],
        orig_reqs: list,
        orig_seq_lens: torch.Tensor,
        orig_spec_info: EagleDraftInput,
    ) -> None:

        orig_bs = len(orig_reqs)
        _kept_set = set(kept_indices)


        if batch_output.accept_lens is not None:
            batch_output.accept_lens = self._entropy_gate_v2_scatter_rows(
                batch_output.accept_lens, kept_indices, orig_bs, excluded_fill=0
            )


        for _i, _req in enumerate(orig_reqs):
            if _i in _kept_set:
                continue
            _hist = getattr(_req, "spec_correct_drafts_histogram", None)
            if _hist is None:
                continue
            if not _hist:


                _hist.append(0)
            _hist[-1] -= 1


        if (
            batch_output.new_seq_lens is not None
            and batch_output.new_seq_lens.shape[0] != orig_bs
        ):
            batch_output.new_seq_lens = self._entropy_gate_v2_scatter_rows(
                batch_output.new_seq_lens,
                kept_indices,
                orig_bs,
                excluded_fill=orig_seq_lens,
            )


        _stride = batch_output.speculative_num_draft_tokens
        if (
            batch_output.next_token_ids is not None
            and isinstance(batch_output.next_token_ids, torch.Tensor)
            and _stride
        ):
            _nti = batch_output.next_token_ids
            _kept_rows = _nti.reshape(len(kept_indices), _stride)
            batch_output.next_token_ids = self._entropy_gate_v2_scatter_rows(
                _kept_rows, kept_indices, orig_bs, excluded_fill=0
            ).reshape(-1)


        _ndi = batch_output.next_draft_input
        if _ndi is not None:
            for _field in (
                "bonus_tokens",
                "topk_p",
                "topk_index",
                "hidden_states",
                "draft_probs",
                "dsa_topk_indices",
            ):
                _kept_v = getattr(_ndi, _field, None)
                if not isinstance(_kept_v, torch.Tensor):
                    continue
                if _kept_v.shape[0] != len(kept_indices):

                    continue
                _prev_v = getattr(orig_spec_info, _field, None)
                if isinstance(_prev_v, torch.Tensor) and _prev_v.shape[0] == orig_bs:
                    _fill = _prev_v
                else:


                    _fill = 0
                setattr(
                    _ndi,
                    _field,
                    self._entropy_gate_v2_scatter_rows(
                        _kept_v, kept_indices, orig_bs, excluded_fill=_fill
                    ),
                )


    def _build_trivial_verify_input(self, batch: ScheduleBatch) -> EagleVerifyInput:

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

    def _entropy_gate_stub_skipped_draft_extend(
        self, batch: ScheduleBatch, batch_output: GenerationBatchResult
    ) -> None:

        cached_p = self._entropy_gate_last_topk_p
        cached_idx = self._entropy_gate_last_topk_index
        bs = batch.seq_lens.shape[0]
        if cached_p is None or cached_p.shape[0] != bs:
            self._stub_skipped_draft_extend(batch, batch_output)
            return
        next_draft_input: EagleDraftInput = batch_output.next_draft_input
        next_draft_input.topk_p = cached_p
        next_draft_input.topk_index = cached_idx
        cached_hidden = self._entropy_gate_last_hidden_states
        if cached_hidden is not None and cached_hidden.shape[0] == bs:
            next_draft_input.hidden_states = cached_hidden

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


    def build_adaptive_runtime_state(
        self,
        speculative_num_steps: int,
        speculative_num_draft_tokens: int,
        cuda_graph_bs=None,
    ) -> SpecRuntimeState:

        tic = time.perf_counter()
        before_mem = get_available_gpu_memory(self.device, self.gpu_id)

        with self._override_worker_state(
            speculative_num_steps,
            speculative_num_draft_tokens,
            cuda_graph_bs=cuda_graph_bs,
        ):
            self._draft_worker.init_attention_backend()
            self._draft_worker._capture_cuda_graphs()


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

        if self.speculative_num_steps == state.speculative_num_steps:
            return

        log_info_on_rank0(
            logger,
            "Switch adaptive runtime state: "
            f"steps {self.speculative_num_steps} -> {state.speculative_num_steps}, "
            f"draft_tokens {self.speculative_num_draft_tokens} -> "
            f"{state.speculative_num_draft_tokens}",
        )


        _swap_timed = _step_time_log_enabled()
        if _swap_timed:
            torch.cuda.synchronize()
            _swap_t0 = time.perf_counter()
            _swap_steps_from = self.speculative_num_steps
            _swap_steps_to = state.speculative_num_steps


        self.speculative_num_steps = state.speculative_num_steps
        self.speculative_num_draft_tokens = state.speculative_num_draft_tokens


        dw = self._draft_worker
        dw.speculative_num_steps = state.speculative_num_steps
        dw.speculative_num_draft_tokens = state.speculative_num_draft_tokens
        dw.draft_attn_backend = state.draft_attn_backend
        dw.draft_runner.draft_attn_backend = state.draft_attn_backend
        dw.cuda_graph_runner = state.cuda_graph_runner
        dw.draft_extend_attn_backend = state.draft_extend_attn_backend


        if state.draft_extend_attn_backend is not None:
            dw.draft_runner.attn_backend = state.draft_extend_attn_backend
        dw.cuda_graph_runner_for_draft_extend = state.cuda_graph_runner_for_draft_extend
        dw._rebuild_topk1_chain_buffers()


        self._target_worker.model_runner.attn_backend = state.target_attn_backend
        self._target_worker.model_runner.decode_cuda_graph_runner = (
            state.target_graph_runner
        )


        self.server_args.override(
            "adaptive_spec.restore",
            speculative_num_steps=state.speculative_num_steps,
            speculative_num_draft_tokens=state.speculative_num_draft_tokens,
        )

        if _swap_timed:
            torch.cuda.synchronize()
            _step_time_log_write({
                "event": "swap",
                "swap_elapsed_s": time.perf_counter() - _swap_t0,
                "switch_dir": "shrink" if _swap_steps_to < _swap_steps_from else "grow",
                "steps_from": _swap_steps_from,
                "steps_to": _swap_steps_to,
            })

    @contextlib.contextmanager
    def _override_worker_state(
        self,
        speculative_num_steps: int,
        speculative_num_draft_tokens: int,
        cuda_graph_bs: list[int] | None = None,
    ):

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
