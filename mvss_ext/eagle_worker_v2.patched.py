import contextlib
import copy
import logging
import time
from dataclasses import replace
from typing import List, Optional

import torch

# --- MVSS integration (added by patch_draft_forward.py) --------------------
import sys as _mvss_sys
import os as _mvss_os
import json as _mvss_json
_mvss_gate_singleton = None


class _EntropyGateV2NoopSamplingFilter:
    """Stand-in for batch.sampling_info during entropy_gate_v2's in-forward
    ScheduleBatch.filter_batch call.

    ScheduleBatch.filter_batch invokes self.sampling_info.filter_batch(...)
    unconditionally (schedule_batch.py -- unlike spec_info, which it
    guards with a truthiness check), and the real SamplingBatchInfo.
    filter_batch opens with an unconditional
    self.penalizer_orchestrator.filter(...). Inside a forward the
    orchestrator is None by design: the scheduler's _forward_isolation
    substitutes sampling_info.copy_for_forward(), which is
    dataclasses.replace(self, penalizer_orchestrator=None) taken after the
    penalties have been folded into a standing buffer, exactly so the
    forward carries no orchestrator dependency. Calling the stock method
    there raises AttributeError (confirmed live before this shim existed).

    Swapping this in for the duration of the call lets the batch-level
    filter do its own work untouched, while entropy_gate_v2 filters the
    real sampling_info's row-indexed tensors itself immediately
    afterwards. Nothing else ever sees this object: it is installed and
    replaced within a few statements, and _forward_isolation restores the
    scheduler's original sampling_info when the forward returns.
    """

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
# Sentinel FILE, not env var -- same reason as _echo_trunc_debug_sentinel
# below: env vars set before server launch do not reliably reach the
# SGLang scheduler subprocess (confirmed again calibrating entropy_v6_h_ref
# for Qwen3-32B: FEATURE_LOG=1 was visible in the launcher process's own
# environ but absent from the scheduler subprocess's, via /proc/<pid>/environ).
_feature_log_sentinel = '/home/ubuntu/sglang_work/feature_log.enable'
_feature_log_path = _mvss_os.environ.get('FEATURE_LOG_PATH', '/home/ubuntu/sglang_work/feature_log.jsonl')
_feature_log_fh = None


def _feature_log_on():
    """True iff the sentinel file exists -- checked fresh every call (cheap
    stat), not cached, mirroring _echo_trunc_debug_enabled's pattern."""
    return _mvss_os.path.exists(_feature_log_sentinel)
_feature_pending = {}  # id(batch) -> per-request feature dict, consumed after verify

# Tau calibration logging: per-row CONFIDENCE at each candidate calibration
# depth (0, 2, 4 -- matching echo_full's tau schedule), joined against that
# row's eventual accept_len after verify, in uniform mode (no gate-selection
# bias in the calibration data itself -- same reasoning as feature_log's own
# mode=uniform convention). Answers the specific question tau is supposed to
# answer: "at depth d, does this row's cumulative confidence predict whether
# extending past d actually gets used (accept_len > d)?" -- which the
# existing FEATURE_LOG mechanism above does NOT answer (it logs per-request
# aggregates like h_mean/pmax_mean across ALL depths reached, not per-depth
# confidence at specific fixed depths).
#
# Sentinel FILE, not env var -- same reason as every other debug flag in
# this file.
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

# ECHO Phase-2 (paper-faithful width expansion) development flag. OFF by
# default -- zero cost, zero behavior change for every existing mode
# (echo_full's revival path is untouched) until a "echo_paper" mode exists
# and opts in. First slice: just CAPTURE per-row state at the exact moment
# a row is cut (mirrors the existing narrowing hook at
# `if keep_local.numel() < keep_mask.shape[0]:`), log it, verify it's
# correct BEFORE any budget is spent acting on it. See sglang_budget_gate.py
# module docstring's echo_full entry for why the current revival mechanism
# (un-cutting rows back into the depth loop) is NOT the paper's Phase 2
# (widening truncated rows' branch count at their cut depth, not reviving
# their depth).
#
# Sentinel FILE, not env var -- same reason as _step_time_log_sentinel
# below: env vars set before server launch do not reliably reach the
# SGLang scheduler subprocess (root-caused earlier in this project's
# history; confirmed again while developing this flag -- ECHO_TRUNC_DEBUG=1
# was visible in the launcher process's own environ but absent from the
# scheduler subprocess's, so the flag silently read False there and no
# capture ever fired despite echo_full genuinely running and cutting rows).
_echo_trunc_debug_sentinel = '/home/ubuntu/sglang_work/echo_trunc_debug.enable'
_echo_trunc_log_path = _mvss_os.environ.get('ECHO_TRUNC_LOG_PATH', '/home/ubuntu/sglang_work/echo_trunc_debug.jsonl')
_echo_trunc_log_fh = None


def _echo_trunc_debug_enabled():
    """True iff the sentinel file exists -- checked fresh every call (cheap
    stat), not cached, mirroring _step_time_log_enabled's pattern below."""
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
# kernels is meaningless otherwise) -- only paid when enabled.
#
# LIVE FILE CHECK, NOT A BOOT-TIME ENV VAR: STEP_TIME_LOG=1 set via shell
# export/prefix does NOT reliably reach this module -- confirmed empirically
# that the sglang scheduler subprocess's actual os.environ (verified via
# /proc/<pid>/environ) does not contain custom env vars set on the parent
# shell before launch, even though sglang's own source has no env-filtering
# code (multiprocessing's spawn method should inherit environ wholesale per
# CPython semantics; root cause not fully isolated, something upstream of
# this module clears it before the scheduler forks). Every other file-based
# control in this module (BudgetGate's control file, MVSS_SGLANG_CONTROL_
# FILE) reads via the SAME live-file-stat pattern for exactly this reason --
# it works regardless of env propagation since it's pure file I/O, checked
# fresh on every call rather than latched once at import time.
_step_time_log_sentinel = '/home/ubuntu/sglang_work/step_time_log.enable'
_step_time_log_path = _mvss_os.environ.get('STEP_TIME_LOG_PATH', '/home/ubuntu/sglang_work/step_time_log.jsonl')
_step_time_log_fh = None


def _step_time_log_enabled():
    """True iff the sentinel file exists -- checked fresh every call (cheap
    stat), not cached, so toggling take effect on the very next decode step
    without a server restart. See the module-level comment above for why
    this replaced a boot-time STEP_TIME_LOG env var."""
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
                or _feature_log_on()) and self.topk > 1:
            _p0 = topk_p.clamp_min(1e-30)
            _p0 = _p0 / _p0.sum(dim=-1, keepdim=True)
            _row_h = -(_p0 * _p0.log()).sum(dim=-1)
            _row_pmax = _p0.max(dim=-1).values
            _batch_h_mean = float(_row_h.mean().item())
            if _feature_log_on():
                _batch_h_std = float(_row_h.std(unbiased=False).item()) if _row_h.numel() > 1 else 0.0
                _batch_pmax_mean = float(_row_pmax.mean().item())
        # Budget pool, in row-steps. Step 0 has already committed _orig_bs rows.
        _budget_max = int(round(
            _orig_bs * _mvss_gate.effective_budget_depth(_kv_occupancy, _batch_h_mean)
        ))
        _budget_used = _orig_bs
        _budget_depth_hist = []
        # Reset echo_full's cumulative revival-spend counter once per draft
        # call -- `_mvss_gate` is a process-lifetime singleton reused
        # across every request, so without this reset revival's real spend
        # cap (echo_revival_budget_frac * K_max) would silently shrink call
        # over call, eventually hitting 0 and disabling revival entirely
        # after enough calls. See select()'s step_revival_cap docstring for
        # why this exists.
        _mvss_gate._revival_spent_this_call = 0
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
            if _feature_log_on():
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

            if _tau_calib_on():
                # One column per calibration depth (0, 2, 4) -- NaN-filled by
                # default so a row that never reaches a given depth (cut
                # earlier, or the request's own accept_len ended the tree
                # first) is distinguishable from a genuine confidence of 0.0,
                # not silently zero (same NaN-safety reasoning as the
                # feature-log accumulators above, which caught a 98.8%
                # silent-NaN bug from a naive end-of-loop-only scatter).
                _tau_calib_conf = torch.full((_orig_bs, len(_TAU_CALIB_DEPTHS)), float('nan'), device=topk_p.device)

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
                # Passed to select() as `step_revival_cap` -- K_max (the
                # call's ORIGINAL full pool), UNCHANGED at every depth. The
                # gate caps Priority-2 revival's CUMULATIVE spend against
                # this internally (echo_revival_budget_frac * K_max, via
                # self._revival_spent_this_call). A per-step share of the
                # REMAINING budget was tried first and confirmed empirically
                # to never constrain anything at budget_depth values large
                # relative to batch size (this project's most-used config,
                # budget_depth=8 on N<=8 batches) -- see select()'s
                # step_revival_cap docstring for the full history.
                _conf_dump(i, confidence)
                if _tau_calib_on() and i in _TAU_CALIB_DEPTHS:
                    # confidence here is row-aligned to active_idx at depth i,
                    # BEFORE this depth's gate decision narrows anything --
                    # exactly the value tau_d would be compared against for
                    # a row still active at this depth. Scatter into the
                    # per-orig-batch-row column for this depth; rows not in
                    # active_idx (already cut by an EARLIER depth's decision
                    # in a non-uniform mode, or simply narrower calls) keep
                    # their NaN fill.
                    _tau_calib_conf[active_idx, _TAU_CALIB_DEPTHS.index(i)] = confidence
                # FEATURE_LOG only: H (top-k-restricted entropy, nats), Pmax
                # (this step's own top-1 prob, non-cumulative), margin
                # (top1-top2) -- computed from the same row-aligned `scores`/
                # topk_p.unsqueeze(1) tensor entropy_v1 uses (see its comment
                # below for why raw topk_p at this point isn't row-aligned).
                # Accumulated into running sums/mins BEFORE this depth's gate
                # decision narrows active_idx, then narrowed in lockstep
                # exactly like cur_entropy_sum, so the accumulators always
                # match whichever rows are still active.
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
                        step_revival_cap=_budget_max,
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
                        step_revival_cap=_budget_max,
                    )
                else:
                    keep_mask = _mvss_gate.select(
                        i, confidence, _max_rows,
                        step_revival_cap=_budget_max,
                    )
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
                if _echo_trunc_debug_enabled():
                    # Development-only capture of the ECHO paper's Phase-2
                    # trunc_set: for every row `keep_mask` cuts THIS depth,
                    # log its original batch index, this cut depth, and its
                    # cut-time confidence -- all still valid here since this
                    # runs BEFORE any narrowing below. Zero effect on
                    # `mask`/`active_idx`/budget: this branch only reads and
                    # logs, it does not act on trunc_set yet (that's the next
                    # slice, once this capture is verified correct).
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
                    if _feature_log_on():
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
        if _feature_log_on() and _mvss_active:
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
        elif _feature_log_on():
            self._feature_log_pending = None

        if _tau_calib_on() and _mvss_active:
            self._tau_calib_pending = {
                "mode": _mvss_gate.mode,
                "conf": _tau_calib_conf.tolist(),  # (orig_bs, len(_TAU_CALIB_DEPTHS)), NaN where not reached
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
        # entropy_gate: self.speculative_num_steps is MUTATED by
        # apply_runtime_state (it IS the live "which shape is active right
        # now" flag) -- checking it directly to detect "boot-time static
        # steps=0 config" breaks the moment entropy_gate switches TO its
        # own steps=0 bypass state, since the two become indistinguishable
        # (confirmed empirically: caused a permanent bypass lock-in, every
        # subsequent step took the static branch and never re-evaluated
        # should_bypass_speculation again, regardless of entropy dropping
        # back down). This immutable copy of the ORIGINAL launch-time value
        # is what the static-config check must use instead.
        self._launch_speculative_num_steps = server_args.speculative_num_steps
        # Same hazard, same fix, for the draft-token count: apply_runtime_
        # state ALSO writes speculative_num_draft_tokens back onto
        # server_args (see its "Sync server_args" override), so
        # server_args is not a stable record of the launch shape either
        # once any switch has happened. entropy_gate_v4 rebuilds its
        # normal state lazily and possibly mid-run, so it needs a copy
        # taken here, before anything can mutate it.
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

        # entropy_gate: lazily-built, cached SpecRuntimeState for the
        # bypass shape (steps=0, draft_tokens=1). Built via THIS worker's
        # own build_adaptive_runtime_state (the exact mechanism
        # AdaptiveController uses for step-count switching -- see
        # apply_runtime_state's docstring: "Switching adaptive steps means
        # swapping the entire state atomically"), independent of whether
        # --speculative-adaptive is enabled. NOT built at __init__ time --
        # target/draft attention backends don't exist yet this early (see
        # init_cuda_graphs's own "after target and draft backends exist"
        # comment for adaptive_controller's states); built on first
        # entropy_gate bypass instead, see forward_batch_generation.
        self._entropy_gate_bypass_state: Optional[SpecRuntimeState] = None
        self._entropy_gate_normal_state: Optional[SpecRuntimeState] = None
        # entropy_gate_v4: the THIRD shape -- a small REAL tree
        # (steps=entropy_gate_v4_shrunk_depth, draft_tokens=depth*topk),
        # sitting between the normal 8-step/64-token tree and the
        # steps=0/draft_tokens=1 bypass. Built by the SAME
        # build_adaptive_runtime_state call the other two use and cached
        # here for the same reason (each build initializes attention
        # backends and captures CUDA graphs -- far too expensive to
        # repeat per step).
        #
        # Cached SEPARATELY from the bypass/normal pair rather than
        # alongside them in _entropy_gate_ensure_shape_states: v4 never
        # needs the bypass state at all (it constructs no trivial verify),
        # and entropy_gate/v3 never need the shrunk one, so building all
        # three together would make every mode pay the other modes'
        # backend/graph memory. Keyed by the depth it was built for so a
        # control-file change to entropy_gate_v4_shrunk_depth rebuilds
        # instead of silently keeping the old shape -- the sweep switches
        # depth live, and a stale cached state there would report one
        # depth's numbers under another depth's label.
        self._entropy_gate_v4_shrunk_state: Optional[SpecRuntimeState] = None
        self._entropy_gate_v4_shrunk_depth_built: Optional[int] = None
        # entropy_gate Strategy B (entropy_gate_warm_drafter_on_bypass=
        # False): cache of the last REAL (non-stubbed) next_draft_input
        # fields, refreshed every time a genuine draft-extend runs (see
        # forward_batch_generation's else-branch) and restored (not
        # zeroed) by _entropy_gate_stub_skipped_draft_extend on a bypassed
        # step -- fixes a self-reinforcing bypass lock-in a zeroed topk_p
        # would otherwise cause (uniform distribution -> maximum possible
        # entropy -> always reads as "should bypass", confirmed
        # empirically). None until the first real draft-extend of the
        # server's life; entropy_gate's bypass-eligibility guard
        # (_entropy_gate_drafted) already ensures at least one real
        # draft() has run for every row before any bypass is attempted, so
        # these are guaranteed populated before first use.
        self._entropy_gate_last_topk_p = None
        self._entropy_gate_last_topk_index = None
        self._entropy_gate_last_hidden_states = None
        # entropy_gate: target-model-derived full-vocabulary entropy,
        # DIAGNOSTIC ONLY (STEP_TIME_LOG's vocab_h_mean field) -- measured
        # to correlate with mean_accept_len at only r=-0.243, far weaker
        # than the draft model's own top-k entropy at r=-0.854, so it is
        # NOT used for any bypass/return decision (see entropy_gate_
        # warm_drafter_on_bypass's docstring in sglang_budget_gate.py for
        # the full history). Kept only so the correlation stays visible
        # in ongoing logs. Refreshed every bypassed step from
        # next_token_logits (already computed for the trivial verify, no
        # extra forward pass).
        self._entropy_gate_vocab_h = None
        # entropy_gate: consecutive-steps-bypassed counter, for
        # entropy_gate_bypass_dwell_steps' hysteresis and entropy_gate_
        # probe_interval's periodic real draft-extend (see forward_batch_
        # generation's bypass-decision block). Reset to 0 the instant a
        # step is NOT bypassed.
        self._entropy_gate_bypass_streak = 0
        # entropy_gate_v5: the asymmetric gate's two pieces of state.
        #
        # _entropy_gate_v5_shrunk is the LATCH -- True while the mode is in
        # its degraded (shrunk-tree) state. v4 has no equivalent because v4
        # is stateless: it recomputes "am I above the cutoff" from scratch
        # every step and the answer IS the state. v5 needs a real latch
        # precisely because its exit condition is not the negation of its
        # entry condition (entropy in, realized acceptance out), so
        # "degraded" is no longer a pure function of this step's entropy.
        #
        # _entropy_gate_v5_accept_window is the rolling evidence buffer: one
        # float per shrunk step, each the FRACTION of that step's rows whose
        # accept_len hit the shrunk tree's own ceiling (see
        # should_exit_shrink_v5 and entropy_gate_v5_exit_saturation for why
        # saturation rather than mean accept length). Appended after
        # verify() returns, since that is when the step's realized
        # accept_lens exist -- the decision made at the TOP of a step
        # therefore reads only PRIOR steps' outcomes, which is exactly the
        # lagging-signal property v5 wants and is why no lookahead or
        # re-ordering is needed to implement it.
        #
        # PER-WORKER, NOT PER-REQUEST -- and that is correct, not a
        # shortcut. The quantity being smoothed is a property of the STEP
        # (which shape should this decode step run), and a step has one
        # shape for the whole batch; there is no per-request shape to
        # track. This is the same scope _entropy_gate_bypass_streak already
        # uses, and the same scope _step_h_mean itself has (a mean over
        # whichever rows are co-scheduled). It does NOT create a new class
        # of cross-request coupling: under temperature=0 the tree shape
        # changes how MANY tokens a step accepts, never WHICH -- verify()
        # accepts the greedy-argmax prefix against the same target model
        # either way -- so a request's output text is invariant to which
        # shape its steps ran under. That is why v4's batch-mean gate
        # measured 16/16 byte-identical despite the same coupling, and v5
        # is tested against the same bar rather than assumed to inherit it.
        self._entropy_gate_v5_shrunk = False
        self._entropy_gate_v5_accept_window: list = []
        # entropy_gate_v6: the SAME two pieces of state v5 has, deliberately
        # mirrored field-for-field rather than shared -- v6 is a controlled
        # single-variable A/B against v5 (see the entropy_gate_v6 block in
        # sglang_budget_gate.py), and separate attributes guarantee neither
        # mode can ever observe the other's buffer if both are exercised in
        # one server's lifetime by a live control-file switch.
        #
        # _entropy_gate_v6_shrunk is the latch, identical in role to
        # _entropy_gate_v5_shrunk: True while the mode is in its degraded
        # (shrunk-tree) state. Needed for the same reason v5 needs one --
        # the exit condition is not the negation of the entry condition
        # (single-step entropy in, WINDOWED-AVERAGE entropy out), so
        # "degraded" is not a pure function of this step's reading the way
        # it is under v4.
        #
        # _entropy_gate_v6_h_window is the rolling evidence buffer, and it
        # is the ONE thing that differs from v5 anywhere in this file: v5
        # buffers realized accept-length SATURATION FRACTIONS (computed
        # after verify() returns), v6 buffers the raw _step_h_mean entropy
        # readings that entropy_gate/v4 already compute at the TOP of every
        # step. Because the signal is available before draft() rather than
        # after verify(), v6 appends at decision time rather than post-
        # verify -- see the append site in forward_batch_generation for why
        # that keeps the same "decide on prior evidence" property v5 has.
        #
        # PER-WORKER, NOT PER-REQUEST, for exactly the reasons spelled out
        # for v5 above: the quantity being smoothed is a property of the
        # STEP (one tree shape per step for the whole batch), it is the
        # same scope _step_h_mean itself already has, and under
        # temperature=0 tree shape changes how MANY tokens a step accepts,
        # never WHICH -- so a request's output text is invariant to it.
        # Verified the same way v4/v5 were rather than assumed inherited.
        self._entropy_gate_v6_shrunk = False
        self._entropy_gate_v6_h_window: list = []
        # entropy_gate_v5 / v4 diagnostics: count of normal<->shrunk
        # transitions since the last counter reset, exposed in STEP_TIME_LOG
        # so v5's whole hypothesis (hysteresis => measurably fewer state
        # switches than v4) can be COUNTED on a real workload rather than
        # inferred from throughput. Incremented on an actual change of
        # shape, not on every shrunk step.
        self._entropy_gate_shape_switches = 0
        self._entropy_gate_prev_shrunk = False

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
            # Checked once per call (cheap stat), not cached at import time
            # -- see _step_time_log_enabled's docstring for why this is a
            # live file check instead of a boot-time env var.
            _step_time_log_on = _step_time_log_enabled()
            _step_h_mean = None
            # entropy_gate_v2: the SAME top-k-restricted Shannon entropy
            # (nats) _step_h_mean is the .mean() of, kept at PER-ROW
            # granularity -- shape (active_rows,), one value per row of
            # spec_info.topk_p, in batch.reqs order. Computed from the
            # identical clamp/renormalize/-(p*log p).sum(-1) expression
            # rather than a parallel one, so v2's per-row verdicts and
            # entropy_gate's batch-mean verdict can never disagree because
            # of a numerical difference in how the entropy was formed --
            # only because of the mean-vs-per-row question actually under
            # test. Costs the same single .item()-class D2H sync the
            # scalar path already pays (one .tolist() on a (bs,) tensor),
            # and only on entropy_gate_v2 steps.
            _step_row_h = None
            _eg2_mode = _mvss_gate.mode == "entropy_gate_v2"
            # entropy_gate_v3 needs the SAME per-row entropy vector v2 does
            # (it computes an identical split -- see
            # select_kept_rows_by_entropy_v3), so it joins the same
            # single-.tolist() collection below rather than recomputing.
            _eg3_mode = _mvss_gate.mode == "entropy_gate_v3"
            # entropy_gate_v4 MUST be in this condition. _step_h_mean is
            # the ONLY input to should_shrink_speculation, and it stays
            # None on any step this block skips -- and None means "no
            # signal, no action", i.e. never shrink. Omitting v4 here
            # made the mode silently inert: it loaded, logged its config,
            # built both runtime states, and then ran plain echo_full
            # forever, EXCEPT when the STEP_TIME_LOG sentinel happened to
            # be present (which sets _step_time_log_on and so computed
            # the entropy anyway as a side effect of diagnostics).
            # Caught empirically -- the same config measured 325 tok/s /
            # MAT 2.616 (exactly echo_full's) with the log off and 482
            # tok/s / MAT 2.299 with it on. A diagnostic flag must never
            # be load-bearing for a policy decision; it is listed first
            # here only because it also legitimately wants the value.
            if (
                _step_time_log_on
                or _mvss_gate.mode == "entropy_gate"
                or _mvss_gate.mode == "entropy_gate_v4"
                # entropy_gate_v5 MUST be here too, for the identical
                # reason v4 must (see the note just above): _step_h_mean is
                # the sole input to should_enter_shrink_v5, so omitting the
                # mode here would leave it None on every step, the gate
                # would never ENTER the degraded state at all, and the mode
                # would silently run as plain echo_full -- while still
                # loading, logging its config and building both shapes.
                # That failure is invisible except as a throughput number
                # that happens to match echo_full's, which is exactly how
                # it went undetected for v4.
                or _mvss_gate.mode == "entropy_gate_v5"
                # entropy_gate_v6 MUST be here for the same reason v4 and
                # v5 must, and the stakes are HIGHER for v6 than for
                # either: _step_h_mean is the sole input to BOTH of v6's
                # rules (should_enter_shrink_v6 AND the window that feeds
                # should_exit_shrink_v6), so leaving it None would make
                # the mode inert in both directions -- never entering,
                # never buffering -- while still loading, logging its
                # config and building both shapes. That is precisely the
                # failure that went undetected for v4 and showed up only
                # as a throughput number coincidentally equal to
                # echo_full's, and for v6 it would be even more
                # misleading: an inert v6 reports ZERO transitions, which
                # is exactly the "one-way latch" signature this mode
                # exists to test for. A silently-disabled v6 and a
                # permanently-latched v6 would be indistinguishable in the
                # headline metric.
                or _mvss_gate.mode == "entropy_gate_v6"
                or _eg2_mode
                or _eg3_mode
            ) and not batch.forward_mode.is_idle():
                _si = batch.spec_info
                if _si is not None and getattr(_si, "topk_p", None) is not None and self.topk > 1:
                    _stp = _si.topk_p.clamp_min(1e-30)
                    _stp = _stp / _stp.sum(dim=-1, keepdim=True)
                    _row_h_t = -(_stp * _stp.log()).sum(dim=-1)
                    _step_h_mean = float(_row_h_t.mean().item())
                    # Also collected when STEP_TIME_LOG is on in ANY mode,
                    # so the row_h_values field below can build a real
                    # per-ROW entropy histogram from live traffic. That
                    # histogram is what entropy_gate_h_cutoff was never
                    # calibrated against: the cutoff came from
                    # results/entropy_bins_45.json, whose 45 rows are batch
                    # MEANS, and v3 measured MAT collapsing to ~1.15 at
                    # h=1.35 -- consistent with a per-row right tail far
                    # fatter than the mean distribution's, but never
                    # actually measured until this field existed. Same
                    # single .tolist() the v2/v3 paths already pay, and
                    # only on steps where the (already opt-in, sentinel-
                    # file-gated) log is live, so the non-diagnostic hot
                    # path is byte-for-byte unchanged.
                    if _eg2_mode or _eg3_mode or _step_time_log_on:
                        _step_row_h = _row_h_t.tolist()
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
            # §5's explicit warning).
            #
            # SHAPE-SAFE REDESIGN (v2): the first implementation reused
            # _build_trivial_verify_input while leaving speculative_num_
            # draft_tokens fixed at its normal-mode value (64) -- this
            # crashed with an illegal CUDA memory access inside the target
            # model's own extend-attention kernel the moment a trivial
            # verify followed a REAL prior draft()/verify cycle
            # (CUDA_LAUNCH_BLOCKING=1 confirmed this as the true fault
            # site). Root cause: switching verify shape (draft_token_num
            # 64->1) WITHOUT also switching speculative_num_draft_tokens
            # and re-initializing the attention backends for the new shape
            # left the target attention backend's internal state built for
            # the OLD (64-wide) shape while being fed 1-wide verify
            # buffers. SGLang's own AdaptiveController (adaptive_runtime_
            # state.py) exists for exactly this class of problem --
            # "Switching adaptive steps means swapping the entire state
            # atomically" (SpecRuntimeState's docstring) -- and always
            # changes speculative_num_draft_tokens together with
            # speculative_num_steps (see AdaptiveController.init_states:
            # speculative_num_draft_tokens=steps+1) precisely because the
            # two must never drift apart. This redesign reuses that SAME
            # mechanism (build_adaptive_runtime_state + apply_runtime_state)
            # directly, independent of whether --speculative-adaptive is
            # enabled, instead of hand-rolling a shape switch: atomically
            # swap to a lazily-built, cached steps=0/draft_tokens=1
            # SpecRuntimeState (correct attention backends included) on a
            # bypassed step, then atomically swap back before the next real
            # draft() call.
            #
            # CORRECTNESS GUARD (still required): _draft_extend_for_decode's
            # select_index (a few methods below) indexes into a
            # speculative_num_draft_tokens-wide KV block that only exists
            # because a PRECEDING real draft() call allocated it
            # (prepare_for_draft). A row fresh off prefill has NO such block
            # yet -- prefill's own _draft_extend_for_prefill uses a
            # different, 1-token-wide layout -- so bypassing on a row's
            # first decode step is still unsafe regardless of the atomic
            # state switch above (this guard is orthogonal to the shape-
            # switching bug just fixed). Track per-Req whether a real
            # draft() has ever run for it (_entropy_gate_drafted, set below
            # after a real draft() call) and require EVERY row in the
            # current batch to have it before allowing a bypass -- decision
            # granularity stays at the batch level (spec §5), so one fresh
            # row anywhere in the batch forces a real draft() for the whole
            # step, same as any other batch-level gate decision here.
            _entropy_gate_all_drafted = all(
                getattr(_r, "_entropy_gate_drafted", False) for _r in batch.reqs
            )
            # Strategy B mid-streak: _step_h_mean (from spec_info.topk_p)
            # is STALE the moment a bypass streak begins -- the draft
            # model never runs while bypassed under Strategy B, so that
            # tensor stops being refreshed (confirmed empirically: without
            # this branch, a cached/restored stale reading just freezes
            # the gate at whatever entropy triggered entry, forever).
            # self._entropy_gate_vocab_h holds the FRESH, target-model-
            # derived reading from the immediately preceding step (set
            # after verify() below) whenever that step was itself a
            # bypass -- SUPERSEDED by the periodic-real-probe design (see
            # entropy_gate_probe_interval's docstring): the target-vocab
            # signal correlates with mean_accept_len at only -0.243
            # (measured), far weaker than the draft model's own top-k
            # entropy at -0.854 -- it is simply the wrong proxy, not a
            # threshold-tuning problem, and no amount of cutoff/dwell/
            # smoothing on top of it fixed the underlying weak signal
            # (tried: fixed dwell alone, instantaneous early-exit,
            # rolling-window-smoothed early-exit -- all tuned against a
            # fundamentally unreliable input). The fix instead makes
            # _step_h_mean ITSELF periodically fresh and REAL: every
            # entropy_gate_probe_interval-th bypassed step runs the actual
            # draft-model forward pass (see _entropy_gate_is_probe_step
            # below), so should_bypass_speculation's existing draft-based
            # check can be used uniformly for both entry AND return
            # decisions, no separate vocab-based method needed.
            #
            # Dwell is still useful here too: _step_h_mean is only
            # refreshed on probe steps, so between probes it's necessarily
            # stale (holding the LAST probe's reading, via the existing
            # cache/restore stub) -- dwell prevents a single probe's read
            # from causing an immediate flap before the signal has had a
            # chance to stabilize across at least one full probe interval.
            # entropy_dependent via effective_dwell_steps(): a flat dwell
            # measured to lose real throughput on one side of the entropy
            # range no matter which value was picked (see entropy_gate_
            # bypass_dwell_steps's docstring for the 5-bin sweep) --
            # low-entropy batches want dwell=0 (return to spec fast),
            # high-entropy batches want a real dwell floor (stay committed
            # long enough for a probe to confirm it's still worth it).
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
                    # Left the bypass streak (or never entered one) -- clear
                    # the diagnostic-only vocab-h reading (see its field
                    # comment in __init__) so it never straddles two
                    # different streaks in STEP_TIME_LOG.
                    self._entropy_gate_vocab_h = None

            # === entropy_gate_v4: SHRUNK REAL TREE above the cutoff ==========
            # Same batch-level gate as entropy_gate (one verdict per decode
            # step from the same _step_h_mean, same calibrated cutoff -- see
            # should_shrink_speculation), and the same atomic shape switch.
            # The ONE difference, which is the entire experiment: where
            # entropy_gate answers "above cutoff" with a 1-node trivial
            # verify, v4 answers it with a small REAL tree (steps=
            # entropy_gate_v4_shrunk_depth, draft_tokens=depth*topk) and
            # then calls draft()+verify() completely normally.
            #
            # NO _entropy_gate_all_drafted GUARD, deliberately -- and this
            # is a real difference from the bypass, not an oversight. That
            # guard exists because a trivial verify indexes into a
            # speculative_num_draft_tokens-wide KV block that only a
            # PRECEDING real draft() (prepare_for_draft) allocates, so a
            # row fresh off prefill has no such block and bypassing it is
            # unsafe. v4's shrunk branch calls the real draft() itself, so
            # prepare_for_draft runs for the shrunk shape on this very step
            # and allocates the block it will then index -- there is no
            # "borrowed from a previous step's allocation" step to be
            # missing. Requiring the guard anyway would only force a
            # pointless full-depth step for every batch containing a fresh
            # row.
            #
            # Decided BEFORE the v2/v3 filter block below so a v4 step can
            # never be confused with a per-row split (v4 is batch-level;
            # _eg2_mode/_eg3_mode are both False under mode=
            # entropy_gate_v4, so the filter block is a no-op regardless --
            # this ordering just makes that independence explicit).
            _entropy_gate_v4_mode = _mvss_gate.mode == "entropy_gate_v4"
            _entropy_gate_v4_shrink = (
                _entropy_gate_v4_mode
                and self._launch_speculative_num_steps != 0
                and not batch.forward_mode.is_idle()
                and _mvss_gate.should_shrink_speculation(_step_h_mean)
            )

            # === entropy_gate_v5: ASYMMETRIC gate, same shrunk tree ==========
            # v5 reuses v4's degraded state EXACTLY -- the same shrunk
            # SpecRuntimeState, built from the same
            # entropy_gate_v4_shrunk_depth by the same
            # _entropy_gate_v4_ensure_shrunk_state, applied by the same
            # apply_runtime_state call below (the shape-switch block is
            # shared, not duplicated). v5's ONLY contribution is WHEN the
            # mode leaves that state.
            #
            #   ENTRY  (normal -> shrunk): _step_h_mean > cutoff. Bit-
            #     identical to v4's rule, on the same shared calibrated
            #     cutoff (should_enter_shrink_v5 delegates to v4's
            #     effective-cutoff helper), so the two modes differ on the
            #     exit rule ALONE and the A/B is clean.
            #   EXIT   (shrunk -> normal): NOT the negation of entry.
            #     Requires a FULL rolling window of realized per-step
            #     saturation fractions to average at or above
            #     entropy_gate_v5_exit_saturation -- see
            #     should_exit_shrink_v5. Entropy is not consulted at all
            #     while degraded.
            #
            # This is why v5 needs a LATCH (_entropy_gate_v5_shrunk) where
            # v4 needs none: under v4 "shrunk" is a pure function of this
            # step's entropy and is recomputed from nothing each step; under
            # v5 the two directions read different signals, so the current
            # state genuinely has to be remembered.
            #
            # The window is CLEARED on entry (below), which is what makes
            # the mechanism hysteresis rather than a re-tuned instantaneous
            # check: fresh into the degraded state, v5 is structurally
            # unable to promote for at least entropy_gate_v5_exit_window
            # real steps, no matter what entropy does. v4 can promote on
            # the very next step. That difference is the entire experiment.
            #
            # Guarded on the same conditions as v4's shrink (real-draft
            # step, non-idle, mode+flag), and the latch is force-cleared
            # when those guards fail so the mode can never be left latched
            # into a degraded state it is not actually running.
            _entropy_gate_v5_mode = _mvss_gate.mode == "entropy_gate_v5"
            _entropy_gate_v5_eligible = (
                _entropy_gate_v5_mode
                and self._launch_speculative_num_steps != 0
                and not batch.forward_mode.is_idle()
            )
            _entropy_gate_v5_shrink = False
            if _entropy_gate_v5_eligible:
                if self._entropy_gate_v5_shrunk:
                    # Already degraded: entropy is IGNORED. The only way
                    # out is sustained realized-acceptance evidence.
                    if _mvss_gate.should_exit_shrink_v5(
                        self._entropy_gate_v5_accept_window
                    ):
                        self._entropy_gate_v5_shrunk = False
                        self._entropy_gate_v5_accept_window = []
                    else:
                        _entropy_gate_v5_shrink = True
                elif _mvss_gate.should_enter_shrink_v5(_step_h_mean):
                    # Normal -> degraded. Clear the window so the exit rule
                    # starts from zero evidence for THIS episode; carrying
                    # a previous episode's samples over would let a stale
                    # window promote almost immediately.
                    self._entropy_gate_v5_shrunk = True
                    self._entropy_gate_v5_accept_window = []
                    _entropy_gate_v5_shrink = True
            elif _entropy_gate_v5_mode:
                self._entropy_gate_v5_shrunk = False
                self._entropy_gate_v5_accept_window = []

            # === entropy_gate_v6: SAME LATCH, ENTROPY AS THE EXIT SIGNAL =====
            # Structurally a line-for-line copy of the v5 block directly
            # above -- same eligibility guards, same latch, same
            # clear-the-window-on-entry, same force-clear when the guards
            # fail, same shared shrunk shape applied by the same
            # apply_runtime_state call below. That duplication is
            # deliberate and is the experiment: v6 answers "was v5's
            # failure the LATCH MECHANISM or the SATURATION SIGNAL?" by
            # keeping every other line the same and swapping only the
            # signal the exit rule reads (see the entropy_gate_v6 block in
            # sglang_budget_gate.py).
            #
            #   ENTRY (normal -> shrunk): _step_h_mean > cutoff. Bit-
            #     identical to v4's and v5's rule, same shared calibrated
            #     cutoff via the same effective-cutoff helper.
            #   EXIT  (shrunk -> normal): the WINDOWED MEAN of the last
            #     entropy_gate_v6_exit_window _step_h_mean readings falls
            #     BELOW that same cutoff. v5 instead required a window of
            #     realized accept-length saturation to rise above a
            #     SEPARATE 0.75 threshold -- which measured min 0.172 /
            #     mean 0.471 / max 0.656 and so never fired once.
            #
            # WHERE THE WINDOW IS APPENDED, and why it is here rather than
            # after verify(). v5's evidence (accept_lens) does not exist
            # until verify() returns, so v5 appends post-verify and its
            # decision necessarily reads only PRIOR steps' outcomes. v6's
            # evidence is _step_h_mean, which is already in hand at the top
            # of the step -- so appending here, BEFORE the exit check, is
            # both possible and correct: the window then includes THIS
            # step's reading, which is the freshest evidence available and
            # exactly what an entropy-driven exit should consult. It does
            # NOT create lookahead: _step_h_mean is derived from
            # spec_info.topk_p carried in from the PREVIOUS step's
            # draft-extend, so it is a measurement of the past either way.
            #
            # Appended only while ALREADY SHRUNK (inside the latch branch),
            # never on a full-tree step. Two reasons, one of which is
            # subtle: (1) the window is per-degraded-episode by
            # construction, cleared on entry, so mixing in full-tree steps
            # would let a previous episode's readings promote a fresh one
            # almost immediately; (2) more importantly, _step_h_mean is not
            # shape-independent -- it is the entropy of the DRAFT model's
            # top-k distribution at the tree root, and the shrunk and full
            # trees run different draft shapes, so full-tree readings are
            # not drawn from the same distribution as shrunk-tree ones.
            # Comparing a mixed-shape average against a cutoff calibrated
            # on one shape would silently change what the threshold means.
            _entropy_gate_v6_mode = _mvss_gate.mode == "entropy_gate_v6"
            _entropy_gate_v6_eligible = (
                _entropy_gate_v6_mode
                and self._launch_speculative_num_steps != 0
                and not batch.forward_mode.is_idle()
            )
            _entropy_gate_v6_shrink = False
            if _entropy_gate_v6_eligible:
                if self._entropy_gate_v6_shrunk:
                    # Already degraded. Record this step's entropy, then ask
                    # whether the SMOOTHED signal has come back down. A
                    # single sub-cutoff reading cannot promote -- it moves
                    # an 8-sample mean by an eighth -- which is the whole
                    # difference from v4's instantaneous recheck.
                    if _step_h_mean is not None:
                        self._entropy_gate_v6_h_window.append(float(_step_h_mean))
                        # Bound the buffer: should_exit_shrink_v6 only reads
                        # the last entropy_gate_v6_exit_window entries, and
                        # a degraded episode can run for thousands of steps
                        # if the batch stays hard (v5's did exactly that),
                        # which would grow this list without limit. Same
                        # trim v5's accept window uses.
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
                    # Normal -> degraded. Clear the window so this episode
                    # starts from zero evidence, exactly as v5 does; a
                    # carried-over window could promote on the very next
                    # step and the mechanism would stop being hysteresis.
                    self._entropy_gate_v6_shrunk = True
                    self._entropy_gate_v6_h_window = []
                    _entropy_gate_v6_shrink = True
            elif _entropy_gate_v6_mode:
                self._entropy_gate_v6_shrunk = False
                self._entropy_gate_v6_h_window = []

            # Shape-switch counter, for the v4-vs-v5-vs-v6 flapping
            # comparison (see _entropy_gate_shape_switches in __init__).
            # Counts an actual CHANGE of active shape, in whichever of the
            # three modes is live, so all three are counted by identical
            # logic. For v6 this counter IS the headline measurement, not a
            # diagnostic: v5 proved throughput alone cannot tell a working
            # hysteresis gate from a one-way latch (its 622 tok/s came with
            # 0 transitions), so "does v6 actually exit and re-enter" has to
            # be COUNTED. Identical counting logic across modes is what
            # makes v6's count directly comparable to v5's measured 0.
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

            # === entropy_gate_v2: PER-ROW exclusion ==========================
            # Unlike entropy_gate (one SPEC-or-BYPASS verdict for the whole
            # batch from _step_h_mean), v2 asks entropy_gate_h_cutoff of
            # each row's OWN entropy and drops the above-cutoff rows from
            # THIS forward entirely -- see select_kept_rows_by_entropy and
            # entropy_gate_v2_min_kept_rows in sglang_budget_gate.py.
            #
            # Excluded rows get NO work at all: no draft, no verify, not
            # even a trivial 1-node verify. That is the structural
            # difference from entropy_gate's bypass, and the reason this
            # mode does not reach the confirmed-unfixed
            # extend_attention_fwd illegal-memory-access (which requires a
            # draft_token_num=1 verify to follow real spec steps for the
            # same request -- a shape transition v2 never performs).
            #
            # SAFETY: filtering is skipped entirely on any step that isn't
            # a real draft()+verify() step -- an idle batch, the static
            # _launch_speculative_num_steps==0 config, or (defensively) a
            # concurrent entropy_gate bypass. Those paths build their
            # verify input from batch-wide state whose row count must stay
            # exactly as the scheduler handed it over.
            #
            # === entropy_gate_v3: PER-ROW DEMOTION ==========================
            # v3 computes the IDENTICAL split (same helper, same cutoff,
            # same floor -- see select_kept_rows_by_entropy_v3) and reuses
            # this whole filter block unchanged, because narrowing the
            # batch to the kept rows is exactly what both modes need before
            # the real draft()+verify(). The modes diverge only AFTER that
            # verify: v2 synthesizes a no-op for the non-kept rows, while
            # v3 runs them through a second, cheap trivial verify so they
            # decode a real token in this same step (see
            # _entropy_gate_v3_run_excluded and the entropy_gate_v3 block
            # comment in sglang_budget_gate.py for why that one change is
            # the entire difference).
            #
            # v3 needs one thing v2 does not: a runnable ScheduleBatch view
            # of the EXCLUDED rows. That view is built from the same
            # pre-filter snapshots taken here (_eg2_orig_*), so nothing
            # extra is captured -- the snapshot list below is already
            # exactly what the second sub-batch has to be reconstructed
            # from.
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
                    # The complement, in ORIGINAL row order -- the rows the
                    # second (trivial) verify will run, and the order every
                    # merge scatter below indexes them by.
                    _kept_lookup = set(_eg2_kept)
                    _eg3_excluded = [
                        _i for _i in range(len(batch.reqs)) if _i not in _kept_lookup
                    ]
                    # Snapshot the row-indexed batch fields the excluded
                    # sub-batch must be rebuilt from, BEFORE filter_batch
                    # narrows them in place -- this is the last point they
                    # are still full-M.
                    #
                    # out_cache_loc is deliberately NOT among them: the
                    # verify path allocates its own. eagle_prepare_for_
                    # verify (eagle_utils.py) sets batch.out_cache_loc =
                    # assign_extend_cache_locs_func(req_pool_indices,
                    # req_to_token, start_offset=seq_lens, end_offset=
                    # seq_lens + draft_token_num, ...), i.e. the KV slots
                    # for a verify are derived fresh from the sub-batch's
                    # OWN req_pool_indices/seq_lens on every call. So the
                    # excluded sub-batch gets correct, non-overlapping KV
                    # slots for its 1-token write purely by carrying the
                    # right req_pool_indices and seq_lens -- no manual slot
                    # arithmetic, and no risk of aliasing the kept half's
                    # tree region (which was allocated from the same
                    # function against a disjoint set of req_pool_indices).
                    _eg2_orig_req_pool_indices = batch.req_pool_indices
                    _eg2_orig_seq_lens_cpu = batch.seq_lens_cpu
                # Snapshot everything the re-expansion needs BEFORE the
                # filter mutates batch in place. batch.seq_lens is the
                # full-M pre-step length vector, and an excluded row's
                # new_seq_lens is exactly its OLD seq_len (it advances by
                # zero tokens). spec_info holds this step's incoming
                # topk_p/topk_index/hidden_states/bonus_tokens, which for
                # an excluded row must be relayed forward UNCHANGED --
                # FutureMap.stash writes those buffers unconditionally for
                # every published row (overlap_utils.py), so an excluded
                # row that is not re-supplied here would have its relay
                # slot overwritten with another row's values. Carrying its
                # own previous values through is what makes the exclusion
                # a true no-op rather than a corruption.
                _eg2_orig_reqs = list(batch.reqs)
                _eg2_orig_seq_lens = batch.seq_lens
                _eg2_orig_spec_info = batch.spec_info
                _eg2_keep_dev = torch.tensor(
                    _eg2_kept, dtype=torch.int64, device=batch.seq_lens.device
                )
                # In-place; deliberately NOT batch.copy() (a partial
                # snapshot, not a runnable batch). The scheduler's
                # _forward_isolation already snapshots every ScheduleBatch
                # dataclass field before this call and restores them in a
                # finally block, so the full-M batch the scheduler sees
                # after we return is restored for us.
                #
                # NOTE: ScheduleBatch.filter_batch DOES delegate to
                # spec_info.filter_batch, but EagleDraftInput.filter_batch
                # early-returns after filtering ONLY future_indices
                # whenever future_indices is set (eagle_info.py) -- and in
                # the overlap path it is ALWAYS set and never cleared
                # (scheduler.py assigns it every iteration; nothing in
                # managers/ or speculative/ ever sets it back to None).
                # _resolve_spec_extras has by this point already
                # materialized real full-M topk_p / topk_index /
                # bonus_tokens / hidden_states from the FutureMap buffers,
                # so that early return would leave exactly the tensors
                # draft() consumes at the OLD width while req_pool_indices
                # / seq_lens moved to the new one -- a silent row-count
                # mismatch feeding the draft attention kernels. Filter
                # them explicitly here instead, on a fresh EagleDraftInput
                # so the caller's object (restored by _forward_isolation)
                # is never mutated.
                # Detach spec_info AND sampling_info across the
                # filter_batch call, then handle each explicitly below.
                #
                # spec_info: ScheduleBatch.filter_batch does delegate to
                # spec_info.filter_batch, but that would double-filter
                # what the explicit gather below already does.
                #
                # sampling_info: delegation here CRASHES. Confirmed live
                # (AttributeError: 'NoneType' object has no attribute
                # 'filter', sampling_batch_info.py:300). SamplingBatchInfo.
                # filter_batch opens with an UNCONDITIONAL
                # self.penalizer_orchestrator.filter(...), because it was
                # written for the scheduler's own between-iteration
                # filtering, where the orchestrator is live. Inside a
                # forward it never is: _forward_isolation's step 2
                # deliberately swaps in sampling_info.copy_for_forward(),
                # which is `dataclasses.replace(self,
                # penalizer_orchestrator=None)` after folding the
                # penalties into a pre-allocated buffer -- precisely so
                # the forward has no orchestrator dependency. So the
                # orchestrator is None BY DESIGN at this point and there
                # is nothing to filter on it; the accumulated penalty
                # BUFFERS it left behind (acc_additive_penalties /
                # acc_scaling_penalties) are row-indexed and DO need
                # filtering, which is what the loop below does. Doing it
                # here rather than fixing sampling_batch_info.py keeps
                # this change inside the two patched files.
                # sampling_info cannot simply be set to None across the
                # call the way spec_info can: ScheduleBatch.filter_batch
                # guards spec_info with `if self.spec_info:` but calls
                # self.sampling_info.filter_batch(...) UNCONDITIONALLY.
                # Stand in a no-op shim for the duration so the batch-level
                # filter completes, then install the correctly-filtered
                # copy below.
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
                # None on any step that skips draft() entirely (static
                # steps==0 config, or entropy_gate bypass) -- only the
                # real-draft() branch below sets this to an actual
                # elapsed time. Distinguishes "no drafter cost this step"
                # from "drafter cost not measured."
                _step_draft_elapsed = None
            if self._launch_speculative_num_steps == 0:
                # Drafting statically disabled at BOOT (high batch size) --
                # unrelated static config path, unchanged from before this
                # redesign. Checked against the immutable launch-time value,
                # NOT self.speculative_num_steps (see
                # _launch_speculative_num_steps's field comment for why:
                # that attribute is mutated by apply_runtime_state, so using
                # it here would make entropy_gate's own bypass state
                # indistinguishable from this static config and lock the
                # gate into permanent bypass).
                verify_input = self._build_trivial_verify_input(batch)
            elif _entropy_gate_bypass:
                # build_adaptive_runtime_state's _override_worker_state
                # fully restores the worker to its pre-call state in its
                # own finally block, so after the (possibly no-op) build
                # the worker is still at normal (steps=8) -- switch to
                # bypass explicitly for THIS step.
                self._entropy_gate_ensure_shape_states()
                self.apply_runtime_state(self._entropy_gate_bypass_state)
                verify_input = self._build_trivial_verify_input(batch)
            else:
                if _entropy_gate_v4_mode or _entropy_gate_v5_mode or _entropy_gate_v6_mode:
                    # entropy_gate_v4 / v5 / v6: pick the shape for
                    # THIS step and then
                    # fall straight through to the ordinary draft() call
                    # below -- that fall-through is the whole point, and the
                    # reason this branch is ~5 lines rather than a parallel
                    # copy of the bypass path. Both v4 shapes run a real
                    # draft()+verify(); only speculative_num_steps /
                    # speculative_num_draft_tokens differ, and
                    # apply_runtime_state swaps those together with their
                    # attention backends and graph runners atomically, so
                    # everything downstream (verify, draft_extend, the
                    # result merge) reads a consistent shape without knowing
                    # which one it got.
                    #
                    # Building the shrunk state is unconditional once the
                    # mode is live, not deferred to the first above-cutoff
                    # step: build_adaptive_runtime_state captures CUDA
                    # graphs and initializes attention backends, which is
                    # seconds of work, and paying it inside a decode step
                    # mid-request would show up as a latency spike attributed
                    # to whatever request happened to be first past the
                    # cutoff. It also guarantees the NORMAL state exists
                    # before any switch, which is what makes the
                    # switch-back below safe.
                    #
                    # v5 AND v6 share this block verbatim, reading the SAME
                    # entropy_gate_v4_shrunk_depth field and the SAME
                    # cached shrunk state -- both are experiments on the
                    # exit RULE, so their degraded SHAPE must be identical
                    # to v4's or the comparison measures two things at
                    # once. v6 in particular is a single-variable A/B
                    # against v5, so sharing the shape here (rather than
                    # giving v6 its own depth field or its own cached
                    # state) is what guarantees the ONLY difference between
                    # the two modes is which signal the exit rule reads.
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
                elif self._entropy_gate_normal_state is not None:
                    # Switch back from a prior bypass step before drafting --
                    # apply_runtime_state no-ops if already at this state
                    # (see its own early-return check), so this is free on
                    # every step that wasn't preceded by a bypass.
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

            # === entropy_gate_v5: feed the rolling evidence window =========
            # THIS is the step's ground truth: accept_lens is a first-class
            # GenerationBatchResult field that verify() has just filled in,
            # one entry per row, already used by STEP_TIME_LOG's
            # mean_accept_len -- no new tensor, no extra forward, no extra
            # D2H sync beyond the one .tolist() the diagnostic path already
            # demonstrates is cheap at this batch size.
            #
            # Recorded ONLY on steps that actually ran the shrunk tree.
            # A full-tree step's accept lengths are measured against a
            # DIFFERENT ceiling (8+1 rather than depth+1), so mixing them
            # into the window would compare saturation fractions computed
            # against two different denominators and make the threshold
            # meaningless. The window is per-degraded-episode by
            # construction (cleared on entry), so it only ever holds
            # samples from one shape.
            #
            # The fraction stored is "rows at the shrunk tree's own
            # ceiling / rows", not the mean accept length -- see
            # should_exit_shrink_v5 and entropy_gate_v5_exit_saturation for
            # why the mean is close to uninformative when the degraded
            # state caps it, and why running out of DEPTH is the signal
            # that actually means "a bigger tree would accept more".
            #
            # Appended AFTER the decision at the top of this step, so the
            # decision only ever reads PRIOR steps' outcomes. That lag is
            # intended, not a limitation: it is what makes the exit signal
            # a record of what really happened rather than a prediction.
            if _entropy_gate_v5_shrink and batch_output.accept_lens is not None:
                _v5_ceiling = _mvss_gate.entropy_gate_v5_shrunk_accept_ceiling()
                _v5_lens = batch_output.accept_lens.tolist()
                if _v5_lens:
                    self._entropy_gate_v5_accept_window.append(
                        sum(1 for _al in _v5_lens if _al >= _v5_ceiling)
                        / len(_v5_lens)
                    )
                    # Bound the buffer. should_exit_shrink_v5 only ever
                    # reads the last entropy_gate_v5_exit_window entries,
                    # so anything older is dead weight -- and a degraded
                    # episode can in principle run for thousands of steps
                    # (a batch that stays hard never exits), which would
                    # grow this list without limit.
                    _v5_keep = max(1, int(_mvss_gate.entropy_gate_v5_exit_window))
                    if len(self._entropy_gate_v5_accept_window) > _v5_keep:
                        del self._entropy_gate_v5_accept_window[:-_v5_keep]

            # === entropy_gate_v3: SECOND (trivial) verify, same step =========
            # The kept rows have just completed their real tree verify. Now
            # give the above-cutoff rows their cheap 1-node verify so they
            # decode a real token too, instead of v2's stall. Sequential
            # rather than concurrent BECAUSE IT HAS TO BE: apply_runtime_
            # state is global worker mutation (it rebinds
            # self.speculative_num_steps/draft_tokens, the draft worker's
            # attention backends and cuda-graph runners, and the TARGET
            # model runner's attn_backend + decode_cuda_graph_runner --
            # single-valued fields on one worker), so "two tree shapes live
            # at once" has no representation. Same step is what matters:
            # v2's deficit came from deferring an excluded row's progress
            # to a LATER scheduler iteration, and nothing here defers
            # anything.
            #
            # ORDERING -- the second verify runs HERE, but its results are
            # NOT merged into batch_output here. CONFIRMED BY CRASH: an
            # earlier revision merged immediately at this point and the
            # scheduler died in _draft_extend_for_decode with
            # "RuntimeError: The size of tensor a (512) must match the size
            # of tensor b (64) at non-singleton dimension 0"
            # (cuda_graph_buffer_registry._foreach_copy). Cause:
            # _draft_extend_for_decode reads batch_result.accept_lens and
            # batch_result.next_token_ids and indexes them against
            # batch.seq_lens -- which is still the narrowed KEPT view, by
            # design, since that is the half whose tree verify produced the
            # hidden states it consumes. Widening those two fields to M
            # rows before it runs hands it 8*64=512 token slots where it
            # expects 1*64=64. So the merge is deferred until after
            # draft_extend (see the _entropy_gate_v3_merge_outputs call
            # further down), and the ONLY thing widened early is
            # new_seq_lens, which draft_extend never reads and on_publish
            # requires at full M width.
            #
            # The worker is switched BACK to the normal shape immediately
            # after the trivial verify so draft_extend runs against the
            # same shape its kept-half hidden states were produced at.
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
                    # Restore unconditionally: leaving the worker at the
                    # steps=0 shape would make the NEXT step's draft() run
                    # against a 1-wide attention backend -- the exact
                    # shape-drift class that produced the confirmed
                    # extend_attention_fwd illegal memory access documented
                    # above.
                    self.apply_runtime_state(self._entropy_gate_normal_state)
            # entropy_gate: while bypassed, the draft model's own entropy
            # signal (_step_h_mean, from spec_info.topk_p) goes stale --
            # it only gets refreshed on periodic probe steps (see
            # entropy_gate_probe_interval's docstring). The TARGET model's
            # own next_token_logits, by contrast, is computed fresh on
            # EVERY bypassed step anyway (needed for the trivial verify's
            # own sampling); entropy over the full vocabulary from that
            # tensor was tried as a free, always-fresh replacement signal,
            # but measured to correlate with mean_accept_len at only
            # r=-0.243 vs the draft's own top-k entropy's r=-0.854 -- the
            # wrong proxy, not a bad threshold. Computed and logged below
            # PURELY as an ongoing diagnostic now; the actual gate
            # decision never consults it.
            if _mvss_gate.mode == "entropy_gate" and _step_time_log_on:
                # DIAGNOSTIC (correlation check): compute the SAME vocab
                # entropy on the ROOT position for BOTH spec and bypass
                # steps, to test whether it actually correlates with
                # mean_accept_len (i.e. whether it's a valid proxy at all
                # for "should we return to spec") -- not used for the
                # actual gate decision here, only logged. Root position =
                # index 0 of each row's draft_token_num-wide block.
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
            # FEATURE_LOG only: join this call's per-row draft-time features
            # (stashed by draft_forward on self.draft_worker) against
            # batch_output.accept_lens -- already a first-class
            # GenerationBatchResult field, no new patching of stock SGLang
            # code needed (accept_index, exact per-node accept/reject, is
            # NOT exposed the same way -- it's local inside run_eagle_verify
            # in eagle_worker_common.py; per-request accept_lens is the
            # ground truth actually available here). Row order is stable:
            # same batch, no reordering between draft() and verify().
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
            # TAU_CALIB only: same join pattern as FEATURE_LOG above -- for
            # each row, at each calibration depth d, "accepted_past_d" is
            # True iff the row's real accept_len exceeds d, i.e. whether the
            # token drafted at depth d actually got used in the accepted
            # path. NaN confidence (row never reached depth d, either cut
            # earlier by a non-uniform mode or the tree ended first) is
            # skipped rather than logged as a spurious data point.
            if _tau_calib_on():
                _pending = getattr(self.draft_worker, '_tau_calib_pending', None)
                if _pending is not None and batch_output.accept_lens is not None:
                    _accept_lens = batch_output.accept_lens.tolist()
                    _rows = []
                    for _ri, _al in enumerate(_accept_lens):
                        for _di, _d in enumerate(_TAU_CALIB_DEPTHS):
                            _conf = _pending["conf"][_ri][_di]
                            if _conf != _conf:  # NaN check without importing math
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
            # entropy_gate_v2: on_publish is called by the scheduler with
            # future_indices captured BEFORE this method ran, i.e. the
            # FULL-M batch.req_pool_indices (scheduler.py: `future_indices
            # = batch.req_pool_indices` sits just inside _forward_isolation
            # and above the forward_batch_generation call, so our in-place
            # filter cannot have narrowed it). FutureMap.publish does
            # `new_seq_lens_buf[indices] = new_seq_lens`, an elementwise
            # scatter that requires new_seq_lens to be M-long and in the
            # ORIGINAL row order. verify() produced an N-long one for the
            # kept subset, so new_seq_lens specifically must be re-expanded
            # HERE, ahead of the publish -- the remaining row-indexed
            # fields are re-expanded after draft_extend (which itself must
            # run on the still-filtered N-row view). An excluded row's
            # published length is its UNCHANGED pre-step seq_len: it
            # accepted no tokens and committed nothing to KV.
            #
            # entropy_gate_v3 does NOT take this branch: its merge above
            # has already widened new_seq_lens to M rows, and each excluded
            # row's published length there is its verify's REAL output
            # (pre-step length + 1, because the row decoded a token) rather
            # than the unchanged pre-step length v2 carries through. Using
            # v2's fill here would publish a length one short of what the
            # row actually committed to KV.
            if _eg2_mode and _eg2_kept is not None and batch_output.new_seq_lens is not None:
                batch_output.new_seq_lens = self._entropy_gate_v2_scatter_rows(
                    batch_output.new_seq_lens,
                    _eg2_kept,
                    len(_eg2_orig_reqs),
                    excluded_fill=_eg2_orig_seq_lens,
                )
            # entropy_gate_v3: widen ONLY new_seq_lens ahead of on_publish.
            # It is the one row-indexed output the publish fence needs at
            # full M width and the one _draft_extend_for_decode never reads
            # -- accept_lens and next_token_ids must stay narrow until
            # draft_extend has run (see the crash documented at the second
            # verify above). Each excluded row's published length is its
            # trivial verify's REAL output: it decoded a token, so its
            # length advanced by one and its KV holds that token.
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
            # Publish before draft_extend so the fence is at verify-end.
            if on_publish is not None:
                on_publish(batch_output.new_seq_lens)
            # Strategy A vs B (see sglang_budget_gate.py's entropy_gate_
            # warm_drafter_on_bypass docstring): Strategy A (default,
            # implemented first per explicit user instruction) runs
            # _draft_extend_for_decode unconditionally on every bypassed
            # step, at the cost of a full extra draft-model forward pass
            # (measured: ~33-38% throughput overhead vs genuine no-spec
            # decoding, entirely explained by this one extra forward --
            # see results/entropy_gate_vs_echo_full_by_bin.json vs
            # results/nospec_throughput_by_bin.json at high h). Strategy B
            # (entropy_gate_warm_drafter_on_bypass=False) skips it instead.
            #
            # NOT routed through SGLang's own _stub_skipped_draft_extend
            # (used by the static steps==0+SGLANG_SPEC_SKIP_ZERO_STEP_
            # DRAFT_EXTEND config) -- that stub ZEROES topk_p, which is
            # correct THERE (that path never returns to spec, so a stale
            # signal is never read again) but is a genuine bug for
            # entropy_gate: a zeroed topk_p normalizes to a UNIFORM
            # distribution, i.e. MAXIMUM possible entropy (ln(topk)), which
            # is always above any reasonable h_cutoff -- confirmed
            # empirically: this caused a permanent bypass lock-in, stuck at
            # MAT~1.0 even at the lowest-entropy bin (h=1.047, cutoff=1.35),
            # since every post-bypass entropy READING was itself corrupted
            # by the previous bypass's zeroing, a self-reinforcing loop.
            # entropy_gate's own stub instead CACHES and RESTORES the last
            # REAL topk_p/topk_index/hidden_states (captured right before
            # entering a bypass streak, in the draft() branch below) --
            # stale for the tree-draft's sake (same documented cold-
            # recovery cost as the static config), but genuine enough for
            # should_bypass_speculation to keep reading real signal and
            # correctly decide to return to SPEC once entropy actually
            # drops, instead of being locked out by its own artifact.
            # Periodic REAL probe (see entropy_gate_probe_interval's
            # docstring): the target-vocab entropy signal correlates only
            # -0.243 with mean_accept_len (measured), far weaker than the
            # draft model's own top-k entropy at -0.854 -- confirming the
            # "free" target-derived signal is simply the wrong proxy, not
            # a threshold-tuning problem. Since the draft model's forward
            # pass is a single indivisible GPU operation (it both catches
            # up the draft KV cache AND produces topk_p; there is no
            # cheaper sub-operation to extract just the entropy), the
            # fix is to run that REAL forward pass periodically while
            # bypassed (every entropy_gate_probe_interval-th bypassed
            # step) instead of never (pure Strategy B) or always
            # (Strategy A) -- trading some skipped-forward-pass savings
            # for a genuinely strong, correctly-correlated signal at a
            # regular cadence.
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
                    # Cache this call's REAL (freshly-computed) next_draft_
                    # input fields -- the ones _entropy_gate_stub_skipped_
                    # draft_extend restores instead of zeroing on a future
                    # bypassed step. Overwritten every time a real draft-
                    # extend runs, so it always holds the MOST RECENT
                    # genuine reading, not a first-ever snapshot.
                    _ndi = batch_output.next_draft_input
                    self._entropy_gate_last_topk_p = _ndi.topk_p
                    self._entropy_gate_last_topk_index = _ndi.topk_index
                    self._entropy_gate_last_hidden_states = _ndi.hidden_states

            # entropy_gate_v2: restore batch_output to the ORIGINAL M rows
            # in the ORIGINAL order, now that every stage that had to see
            # the narrowed N-row view (draft, verify, draft_extend) has
            # run. Everything downstream -- the FutureMap stash, the
            # scheduler's `batch.spec_info = batch_result.next_draft_input`
            # assignment, and batch_result_processor's
            # `for i, req in enumerate(batch.reqs)` loop -- indexes these
            # tensors positionally against the full-M batch that
            # _forward_isolation restores the moment we return. See
            # _entropy_gate_v2_reexpand_output for the per-field
            # treatment and for why each excluded row's no-op result is
            # built the way it is.
            if _eg2_mode and _eg2_kept is not None:
                self._entropy_gate_v2_reexpand_output(
                    batch_output,
                    _eg2_kept,
                    _eg2_orig_reqs,
                    _eg2_orig_seq_lens,
                    _eg2_orig_spec_info,
                )
            elif _eg3_mode and _eg2_kept is not None and _eg3_excl_output is not None:
                # v3's counterpart, and it MUST run here rather than right
                # after the second verify: _draft_extend_for_decode indexes
                # batch_output.accept_lens / next_token_ids against the
                # narrowed kept batch, so widening them any earlier crashes
                # it (confirmed -- see the second verify's ordering note).
                # By this point draft_extend is done with them and
                # next_draft_input exists, so both merges can run together.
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
                    # The PER-ROW entropy vector h_mean is the .mean() of,
                    # one float per active row in batch.reqs order (None on
                    # steps with no entropy signal -- idle batch, topk<=1,
                    # or no spec_info). Logged because every cutoff in this
                    # project so far was calibrated against batch MEANS
                    # (results/entropy_bins_45.json) while entropy_gate_v2
                    # and _v3 both threshold PER-ROW values; flattening this
                    # field across a real run is the only way to know what
                    # percentile a given cutoff actually sits at for the
                    # distribution those modes really see.
                    "row_h_values": _step_row_h,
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
                    # Fresh target-vocab entropy for THIS step, if it was
                    # an entropy_gate bypass (None otherwise) -- DIAGNOSTIC
                    # ONLY now (see the field comment in __init__): proven
                    # to correlate with mean_accept_len at only r=-0.243,
                    # too weak to gate on, kept just for ongoing visibility.
                    "vocab_h_mean": self._entropy_gate_vocab_h if _mvss_gate.mode == "entropy_gate" else None,
                    # DIAGNOSTIC: root-position vocab entropy on EVERY
                    # step (spec or bypass), for the vocab_h-vs-accept_len
                    # correlation check -- not used for any gate decision.
                    "vocab_h_diag": getattr(self, "_entropy_gate_vocab_h_diag", None) if _mvss_gate.mode == "entropy_gate" else None,
                    # Per-step drafter/verifier wall-clock split, each
                    # bracketed by its own torch.cuda.synchronize() so the
                    # two numbers are independently meaningful (not just
                    # a share of one combined async region). draft_elapsed_s
                    # is None on any step that skipped draft() entirely
                    # (static steps==0, or entropy_gate bypass) -- see
                    # _step_draft_elapsed's initialization above.
                    "draft_elapsed_s": _step_draft_elapsed,
                    "verify_elapsed_s": _step_verify_elapsed,
                    # entropy_gate_v4/v5 state-machine trace. `shrunk` is
                    # whether THIS step ran the shrunk tree (spec_steps
                    # above already implies it, but only indirectly and
                    # only while the depth happens to differ); `switches`
                    # is the cumulative count of actual normal<->shrunk
                    # changes, which is the number v5's whole hypothesis is
                    # about -- hysteresis should produce measurably FEWER
                    # of these than v4 on the same workload. Counted by
                    # identical logic for both modes so the comparison is
                    # apples to apples. `v5_window` is how much evidence
                    # the exit rule has accumulated for the current
                    # degraded episode, for confirming the window really
                    # is being cleared on entry and filled while shrunk.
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
                    # entropy_gate_v6's exit evidence, logged for the same
                    # reason v5_window is: to confirm from the trace that
                    # the window really is cleared on entry and filled
                    # while shrunk, and -- the point of the whole mode --
                    # to read off the ACTUAL windowed-average entropy the
                    # exit rule is seeing, so a v6 that never exits can be
                    # diagnosed as "the average genuinely never dropped
                    # below the cutoff" rather than left ambiguous. v5's
                    # equivalent trace is exactly what proved its 0.75
                    # threshold sat outside the signal's realized support
                    # (min 0.172 / mean 0.471 / max 0.656); this field is
                    # what makes the same diagnosis possible for v6.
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
        """`entropy_gate_v3` only: run the ABOVE-cutoff rows through the
        cheap 1-node trivial verify -- the exact mechanism entropy_gate
        uses for its whole-batch bypass -- and return their real
        GenerationBatchResult.

        This is v3's whole difference from v2. A v2 excluded row gets a
        synthesized accept_len=0 no-op and makes no progress at all; a v3
        "excluded" row is really only DEMOTED, and comes back from here
        with a genuinely sampled token (accept_len=1, seq_len += 1),
        having skipped nothing but the draft tree.

        WHY A SEPARATE ScheduleBatch RATHER THAN RE-FILTERING `batch`.
        The caller's `batch` has already been narrowed in place to the KEPT
        rows and is still needed in that state -- _draft_extend_for_decode
        runs on it after we return, and it must see exactly the rows whose
        tree verify produced the hidden states it consumes. Re-filtering it
        to the complement would destroy that. copy.copy gives an
        independent field namespace over the same tensors (nothing here
        mutates a tensor in place; every assignment rebinds), and is
        preferred over ScheduleBatch.copy(), which is documented in
        schedule_batch.py as carrying "only fields that will be used by
        process_batch_result" -- it omits seq_lens and sampling_info, both
        of which a verify forward reads.

        WHY THE ROW-INDEXED FIELDS ARE RE-DERIVED FROM THE PRE-FILTER
        SNAPSHOTS. Every tensor below is gathered at `excluded` out of the
        FULL-M originals captured before filter_batch ran, not out of the
        narrowed batch (which no longer contains these rows at all).
        seq_lens in particular must be each excluded row's true pre-step
        length: eagle_prepare_for_verify derives this sub-batch's KV write
        slots as [seq_lens, seq_lens + 1) per row, so a wrong length here
        would write the new token into the wrong KV position -- the exact
        silent corruption the determinism check exists to catch.

        SHAPE STATE. The caller has already switched the worker to the
        cached steps=0/draft_tokens=1 bypass state (apply_runtime_state is
        global worker mutation -- see the entropy_gate_v3 block comment in
        sglang_budget_gate.py -- so the two shapes are necessarily
        sequential, not concurrent). _build_trivial_verify_input +
        self.verify then run at draft_token_num=1, and self.verify reads
        that width off batch.spec_info rather than the worker's static
        constant (see its own BUGFIX comment), so the compaction inside
        run_eagle_verify is correctly shaped for the 1-node tree.
        """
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
        # Freshly allocated by eagle_prepare_for_verify from this
        # sub-batch's own req_pool_indices/seq_lens; carrying the kept
        # half's slots over would alias their tree region.
        _sub.out_cache_loc = None

        # sampling_info: same row-indexed field set entropy_gate_v2's
        # filter path handles (see the block comment at its filter_batch
        # call for why SamplingBatchInfo.filter_batch cannot be used inside
        # a forward -- penalizer_orchestrator is None by design there).
        # Gathered rather than filtered, for the same reason.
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

        # spec_info: the trivial verify roots its single node at
        # bonus_tokens (see _build_trivial_verify_input), so that field is
        # load-bearing and must be this sub-batch's own rows. The rest are
        # gathered too so nothing downstream can read a stale full-M width.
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
        """`entropy_gate_v3` only: merge the excluded rows' REAL trivial-
        verify result into the kept rows' REAL tree-verify result, in
        original row order. Mutates kept_output in place (it is the object
        the caller returns).

        HOW THIS DIFFERS FROM v2's RE-EXPANSION, which is the new work in
        this mode. v2 widened ONE real result and filled the gaps with a
        synthesized no-op, so every excluded row's value was a constant
        (0) or a carried-through copy of its own input. Here both halves
        are genuine results, produced at DIFFERENT tree widths, so each
        row-indexed field needs its two real halves interleaved -- and the
        flat token buffer needs re-striding first, because the two halves
        do not even agree on what a "row" is wide.

        FIELD BY FIELD:

        accept_lens -- 1-D, one entry per row, directly interleavable.
          Every value from BOTH halves is >= 1 (a trivial verify always
          accepts its root and samples a bonus token), which is why the
          negative-histogram-index bug v2 had to pre-compensate for cannot
          occur in this mode: the result processor's
          num_correct_drafts = accept_len - 1 is >= 0 for every row, so
          `hist[n] += 1` is never handed n = -1 and the stock bounds guard
          (which only extends for too-LARGE n) is sufficient. No
          pre-compensation is applied here, deliberately -- unlike v2's
          cancelled write, a v3 demoted row's histogram entry is genuinely
          correct, since a trivial verify IS a real verify round that
          happened to have 0 correct drafts.

        new_seq_lens -- 1-D, interleaved the same way. An excluded row's
          value is its own verify's real output (pre-step length + 1), NOT
          a carried-through pre-step length as in v2.

        next_token_ids -- the field that actually forces work. It is a
          FLAT (rows * stride,) buffer read as
          [i*stride : i*stride + accept_lens[i]], and the two halves have
          DIFFERENT strides: the kept half's is
          speculative_num_draft_tokens (the tree width, e.g. 64), the
          excluded half's is 1 (its verify ran at draft_token_num=1). They
          cannot be scattered into one buffer as-is. The merge therefore
          adopts the WIDE stride for the output -- it must, since the
          downstream reader uses batch_output.speculative_num_draft_tokens
          as a single stride for all rows -- and copies each excluded row's
          1 token into the FIRST slot of its wide row, leaving the rest
          zero. That is exactly what the reader needs: with accept_len=1
          the slice is [i*stride : i*stride + 1], i.e. only that first slot
          is ever read.

        next_draft_input -- row-indexed relay fields (bonus_tokens,
          topk_p, topk_index, hidden_states, ...) that FutureMap.stash
          writes unconditionally for every published row. Both halves
          produce real values here, EXCEPT that only the kept half runs
          _draft_extend_for_decode; the excluded half's next_draft_input
          comes from its verify alone. Fields the excluded half genuinely
          has (bonus_tokens above all -- the token its next trivial verify
          would root on) are interleaved; fields it lacks fall back to the
          v2 treatment of carrying the row's own incoming value through,
          via the caller's orig_spec_info. Handled by the caller
          (_entropy_gate_v3_merge_draft_input) because it needs that
          snapshot.

        Node-indexed fields (logits_output.hidden_states,
        next_token_logits) are left alone for the same reason v2 leaves
        them: they are (rows * draft_token_num) wide over two different
        tree shapes, nothing downstream of this point indexes them
        per-request, and the only consumer that does need them
        (_draft_extend_for_decode) has already run on the correctly-sized
        kept view.
        """
        # accept_lens / new_seq_lens: plain per-row interleave.
        for _field in ("accept_lens", "new_seq_lens"):
            _kv = getattr(kept_output, _field, None)
            _ev = getattr(excl_output, _field, None)
            if not isinstance(_kv, torch.Tensor):
                continue
            if _kv.shape[0] != len(kept_indices):
                # Already widened (new_seq_lens may have been scattered
                # ahead of on_publish) -- scatter only the excluded half in.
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

        # next_token_ids: re-stride the narrow (excluded) half up to the
        # wide (kept) stride, then interleave. See docstring.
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
                # Copy only the leading min(stride) columns: the excluded
                # half is 1 wide and only its column 0 is ever read (its
                # accept_len is 1).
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
        """`entropy_gate_v3` only: widen next_draft_input to M rows, taking
        each row's values from whichever half actually produced them.

        See _entropy_gate_v3_merge_outputs' docstring for the field-by-
        field reasoning. The fallback for a field the excluded half did not
        produce is v2's: carry that row's OWN incoming value through from
        the pre-filter spec_info, which leaves its FutureMap relay slot
        byte-identical to what it held before the step. That fallback is
        load-bearing for topk_p/topk_index/hidden_states specifically,
        because only the KEPT half runs _draft_extend_for_decode -- the
        excluded half never ran the draft model at all this step, so it has
        no fresh draft state to offer, exactly like a Strategy-B bypassed
        step (whose own stub restores the last real values rather than
        zeroing them, see _entropy_gate_stub_skipped_draft_extend for why
        zeroing corrupts the entropy signal).
        """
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
            # Prefer the excluded half's REAL value where it produced one
            # (bonus_tokens is the important case: it is the token its next
            # trivial verify roots on, and carrying a stale one through
            # would re-decode the previous token).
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
        """Lazily build and cache the two SpecRuntimeStates the trivial-
        verify path needs: the NORMAL (steps=N, draft_tokens=N+1) shape and
        the BYPASS (steps=0, draft_tokens=1) shape.

        Factored out of entropy_gate's own bypass branch so entropy_gate_v3
        can reuse the identical states rather than building a second,
        parallel pair -- these are expensive objects (each builds attention
        backends and captures CUDA graphs) and there is no reason for two
        modes that switch between the SAME two shapes to hold separate
        copies. Both modes cache on the same two attributes, and only one
        gate mode is ever live for a given control-file config anyway.

        Leaves the worker at whatever state it was in on entry:
        build_adaptive_runtime_state's _override_worker_state restores the
        worker in its own finally block, so this method is purely a
        constructor -- the caller performs the actual apply_runtime_state
        switch it wants. (entropy_gate's original inline version switched
        to bypass as a side effect of building; that switch now lives at
        its call site, so the two callers can each choose.)
        """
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
        """`entropy_gate_v4` only: lazily build and cache the SHRUNK shape
        -- a small REAL tree at speculative_num_steps=shrunk_depth -- plus
        the NORMAL shape v4 switches back to.

        WHAT draft_tokens THE SHRUNK SHAPE GETS, AND WHY. The full shape is
        steps=8, topk=8, num_draft_tokens=64 = steps * topk. The bypass
        shape is steps=0, draft_tokens=1 -- i.e. the pair is ALWAYS chosen
        together and never allowed to drift (AdaptiveController does the
        same with draft_tokens=steps+1 for its topk=1 chains; see
        apply_runtime_state's docstring and the shape-drift crash the
        entropy_gate bypass branch documents). The shrunk shape follows the
        full shape's own relation, steps * topk: depth 2 -> 16, depth 3 ->
        24 draft tokens.

        That is safe by construction against organize_draft_results, which
        is the one place num_draft_tokens must fit the drafter's output:
        it does torch.topk(score_list, num_draft_token - 1) over the
        concatenated per-depth candidate pool, whose width for S steps at
        topk=8 is 8 + (S-1)*64 -- 72 at S=2 and 200 at S=3, both far above
        the 15 / 23 this asks for. So the shrunk tree is a genuine top-k
        compaction of a real multi-depth candidate pool, not a padded or
        truncated one.

        Rebuilds when shrunk_depth changes (see the cache fields'
        comment in __init__). The previous state is dropped rather than
        kept in a per-depth dict: the sweep visits each depth once per
        run, and holding several sets of attention backends + CUDA graph
        captures alive at once is real GPU memory for no benefit.

        Leaves the worker at whatever state it was in on entry --
        build_adaptive_runtime_state's _override_worker_state restores it
        in its own finally block -- so this is purely a constructor and
        the caller performs the apply_runtime_state switch it wants,
        exactly as _entropy_gate_ensure_shape_states does.
        """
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
                # From the IMMUTABLE launch-time values, not
                # self.speculative_num_steps/draft_tokens. Those two are
                # mutated in place by apply_runtime_state (they ARE the
                # "which shape is live right now" flags -- see
                # _launch_speculative_num_steps's field comment for the
                # bypass lock-in this same aliasing already caused once).
                # _entropy_gate_ensure_shape_states can safely read them
                # because it only ever runs before the first switch of the
                # server's life; this method cannot make that assumption,
                # since a control-file depth change re-enters it while the
                # worker may still be parked at the OLD shrunk shape --
                # which would capture a 2-step tree as the "normal" state
                # and permanently cap the below-cutoff branch at depth 2.
                self._entropy_gate_normal_state = self.build_adaptive_runtime_state(
                    self._launch_speculative_num_steps,
                    self._launch_speculative_num_draft_tokens,
                )
            self._entropy_gate_v4_shrunk_state = self.build_adaptive_runtime_state(
                int(shrunk_depth), _draft_tokens
            )
        self._entropy_gate_v4_shrunk_depth_built = int(shrunk_depth)

    @staticmethod
    def _entropy_gate_v2_scatter_rows(
        kept_tensor: torch.Tensor,
        kept_indices: List[int],
        orig_bs: int,
        *,
        excluded_fill,
    ) -> torch.Tensor:
        """Place `kept_tensor`'s N rows back at `kept_indices` inside a
        fresh M-row tensor, filling the excluded rows from `excluded_fill`.

        `excluded_fill` is either a scalar (broadcast into every excluded
        row) or a full M-row tensor to take excluded rows FROM -- the
        latter is how a row's own pre-step value is carried through
        unchanged, which is what "this row did not run" has to mean for
        seq_lens and for every relayed draft-input field.

        Shape/dtype/device all follow `kept_tensor`, so this works
        unchanged for 1-D (accept_lens, new_seq_lens, bonus_tokens) and
        2-D (topk_p, topk_index, hidden_states) row-indexed tensors alike.
        """
        out_shape = (orig_bs,) + tuple(kept_tensor.shape[1:])
        if isinstance(excluded_fill, torch.Tensor) and tuple(
            excluded_fill.shape
        ) == out_shape:
            out = excluded_fill.to(
                dtype=kept_tensor.dtype, device=kept_tensor.device
            ).clone()
        elif isinstance(excluded_fill, torch.Tensor):
            # Fill tensor exists but its per-row shape does not match this
            # tensor's (e.g. a field whose width changed this step) --
            # fall back to the shape-valid zero stub rather than risk a
            # wrong-shaped carry-through.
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
        """`entropy_gate_v2` only: widen an N-row batch_output back to the
        original M rows, in original order, synthesizing a no-op result for
        each excluded row. Mutates batch_output in place.

        WHAT AN EXCLUDED ROW'S NO-OP RESULT IS. The closest existing
        precedent for "this row must produce a syntactically valid result
        without having really speculated" is the trivial-verify bypass
        (_build_trivial_verify_input + _stub_skipped_draft_extend), and
        this follows its shape conventions -- but with one deliberate,
        load-bearing difference: that path still DECODES one real token
        (accept_len=1, seq_len += 1), because it runs an actual 1-node
        target forward. An entropy_gate_v2 excluded row runs no forward at
        all, so its accept_len is 0, not 1. That is not a stylistic
        choice; accept_lens is the single number the rest of the system
        derives progress from:
          * new_seq_lens = batch.seq_lens + accept_lens (eagle_worker_
            common.run_eagle_verify) -- 0 keeps the row's length put.
          * `req.kv_committed_len += num_accept_tokens` and the
            `next_token_ids[i*stride : i*stride + accept_lens[i]]` slice
            in batch_result_processor._resolve_spec_v2_tokens -- 0 yields
            an EMPTY accepted-token list, so the row emits no text this
            step and commits nothing to KV, which is exactly right for a
            row whose KV cache was never written this forward.
        Writing 1 here instead would claim a token that was never sampled
        and advance kv_committed_len past the row's real KV contents --
        precisely the silent corruption this re-expansion exists to
        prevent.

        THE ONE PLACE accept_len=0 LEAKS, AND HOW IT IS HANDLED. The
        result processor derives num_correct_drafts_per_req_cpu as
        `[x - 1 for x in accept_lens]`, so an excluded row's is -1, and it
        feeds that straight into
        Req.update_spec_correct_drafts_histogram, whose bounds guard only
        covers indices that are too LARGE:

            if len(hist) <= n: hist.extend([0] * (n - len(hist) + 1))
            hist[n] += 1

        For n=-1 that guard is False, so `hist[-1] += 1` runs -- which
        raises IndexError on a request's FIRST decode step (hist is still
        the empty list initialized at schedule_batch.py:1025) and, worse,
        SILENTLY increments the wrong (last) bucket on every later step.
        Both were confirmed live: the IndexError crashed the scheduler on
        the first mixed-batch smoke run of this mode
        (batch_result_processor.py:596 -> schedule_batch.py:1133).

        accept_len=1 is not an available alternative -- it would claim a
        token the row never sampled (see above) -- and the processor
        cannot be patched, since this mode is constrained to the worker
        and the gate policy file. So each excluded Req's histogram is
        PRE-COMPENSATED here, immediately before the processor runs:
        ensure the list is non-empty (so hist[-1] is addressable at all),
        then DECREMENT the exact slot the processor's `hist[-1] += 1` is
        about to increment. The two writes cancel, leaving the reported
        histogram byte-identical to what it would be had the row never
        been part of the step -- which is the correct accounting, since a
        step a row sat out is not a verify round with -1 correct drafts,
        it is not a verify round at all.

        Two residual inaccuracies in this mode's REPORTED METRICS ONLY
        (neither affects generated tokens or KV state), documented rather
        than papered over, because correcting either would require
        reaching into batch_result_processor.py:
          * spec_verify_ct still increments for an excluded row (the
            processor bumps it unconditionally for any non-finished req),
            so it over-counts verify rounds by the number of steps a row
            sat out. This inflates the denominator of the accept-length
            figure reported in meta_info for entropy_gate_v2 runs.
          * result.num_correct_drafts (the batch-level sum) absorbs a -1
            per excluded row for the metrics reporter.
        Throughput measured externally (tokens produced / wall time, as
        the smoke and comparison scripts do) is unaffected by both.

        WHY next_draft_input NEEDS EVERY FIELD, NOT JUST bonus_tokens.
        FutureMap.stash (overlap_utils.py) writes output_tokens_buf,
        topk_p_buf, topk_index_buf, hidden_states_buf and (when present)
        draft_probs_buf / dsa_topk_indices_buf at the published
        future_indices -- unconditionally, for every row in the M-row
        index vector. A field left N-wide would either shape-error or,
        worse, scatter the wrong rows' values into the excluded rows'
        relay slots, and the corruption would only surface on the NEXT
        step when those rows draft from another request's hidden state.
        So every excluded row is re-supplied with its OWN incoming values,
        taken from the pre-filter spec_info (which _resolve_spec_extras
        had already materialized from those same buffers at the top of
        this forward). Round-tripping a row's relay slot through itself
        leaves it byte-identical to what it held before the step -- the
        true definition of "this row did not advance."
        """
        orig_bs = len(orig_reqs)
        _kept_set = set(kept_indices)

        # accept_lens: 0 for excluded rows (see docstring).
        if batch_output.accept_lens is not None:
            batch_output.accept_lens = self._entropy_gate_v2_scatter_rows(
                batch_output.accept_lens, kept_indices, orig_bs, excluded_fill=0
            )

        # Pre-compensate each excluded row's correct-drafts histogram for
        # the processor's imminent `hist[-1] += 1` (num_correct_drafts =
        # accept_len - 1 = -1). See this method's docstring for the full
        # derivation; the two writes cancel exactly.
        for _i, _req in enumerate(orig_reqs):
            if _i in _kept_set:
                continue
            _hist = getattr(_req, "spec_correct_drafts_histogram", None)
            if _hist is None:
                continue
            if not _hist:
                # Empty on a request's first decode step -- hist[-1] would
                # raise IndexError (the stock guard only extends for
                # indices that are too large). Give it the bucket the
                # processor's write needs.
                _hist.append(0)
            _hist[-1] -= 1

        # new_seq_lens may already have been widened before on_publish;
        # widen it here only if that did not happen (non-overlap path,
        # where on_publish is None).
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

        # next_token_ids ("predict") is NOT one row per request: it is a
        # flat (bs * stride,) tensor read as `next_token_ids[i * stride :
        # i * stride + accept_lens[i]]`, where stride is
        # batch_output.speculative_num_draft_tokens. Re-expansion is
        # therefore a reshape-to-(N, stride), row-scatter, flatten -- with
        # excluded rows filled with 0, a value that is never read because
        # their accept_lens is 0 and the slice above is empty. (Filling
        # with a real token id would be no safer and would risk masking a
        # bug where the slice IS read.)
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

        # next_draft_input: carry each excluded row's OWN incoming relay
        # values straight back through (see docstring). Field list is
        # taken from EagleDraftInput's actual row-indexed tensors --
        # exactly the set RelayPayload.from_draft_input forwards into
        # FutureMap.stash, plus bonus_tokens.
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
                    # Not row-indexed (or already full width) -- leave it.
                    continue
                _prev_v = getattr(orig_spec_info, _field, None)
                if isinstance(_prev_v, torch.Tensor) and _prev_v.shape[0] == orig_bs:
                    _fill = _prev_v
                else:
                    # No previous value to carry (e.g. a field this step
                    # produced for the first time) -- zeros are the same
                    # shape-valid stub _stub_skipped_draft_extend uses.
                    _fill = 0
                setattr(
                    _ndi,
                    _field,
                    self._entropy_gate_v2_scatter_rows(
                        _kept_v, kept_indices, orig_bs, excluded_fill=_fill
                    ),
                )

        # logits_output.hidden_states is node-indexed over the verify tree
        # (bs * num_draft_tokens rows), NOT one row per request, and is
        # consumed only by _draft_extend_for_decode -- which has already
        # run, on the correctly-sized filtered view -- and by
        # return_hidden_states requests. Deliberately left alone: widening
        # it would require inventing tree nodes for rows that have no
        # tree, and nothing downstream of this point indexes it per-req.
        # Likewise next_token_logits (also node-indexed) and the scalar /
        # non-row fields (can_run_cuda_graph, speculative_num_draft_tokens,
        # copy_done, extra_keep_alive_refs, the *_ct counters) need no
        # treatment: they are either per-batch or derived downstream from
        # the accept_lens this method already widened.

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

    def _entropy_gate_stub_skipped_draft_extend(
        self, batch: ScheduleBatch, batch_output: GenerationBatchResult
    ) -> None:
        """entropy_gate Strategy B only: fill next_draft_input by RESTORING
        the last real (cached) topk_p/topk_index/hidden_states, instead of
        zeroing them the way _stub_skipped_draft_extend does.

        Zeroing is correct for THAT stub's use case (the static steps==0
        config, which never returns to spec, so a stale/meaningless signal
        is genuinely never read again) but is a real bug here: a zeroed
        topk_p normalizes to a UNIFORM distribution -- i.e. MAXIMUM
        possible entropy (ln(topk)) -- which always reads as "should
        bypass" to should_bypass_speculation, causing a self-reinforcing
        lock-in (confirmed empirically: stuck at MAT~1.0 even at the
        lowest-entropy bin, h=1.047, cutoff=1.35). Restoring the last
        GENUINE reading instead keeps that decision honest: stale (same
        documented cold-recovery cost as the static stub) but not
        artificially maxed-out, so the gate correctly returns to SPEC once
        entropy actually drops.

        Falls back to _stub_skipped_draft_extend's zero-fill if the cache
        is empty (should not happen in practice -- entropy_gate's
        _entropy_gate_drafted guard ensures at least one real draft-extend
        has populated the cache before any bypass is attempted) or if the
        batch size has changed since the cache was captured (rows joined/
        left between the caching step and now).
        """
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
