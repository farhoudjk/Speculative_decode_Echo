import logging
import time
from typing import List, Optional, Tuple

import torch

# --- MVSS integration: entropy_gate / v4 / v5 / v6, ported from the
# sglang-0.5.16-targeted mvss_ext/eagle_worker_v2.patched.py onto sglang
# 0.5.10's ACTUAL active EAGLE worker class for this repo's launch configs.
#
# IMPORTANT: this repo's launch scripts (all of them, none set
# SGLANG_ENABLE_SPEC_V2 or override --speculative-eagle-topk to 1) run with
# disable_overlap_schedule=True, which routes sglang/srt/speculative/
# spec_info.py's worker-class selection to EAGLEWorker (this file,
# eagle_worker.py) -- NOT EAGLEWorkerV2 (eagle_worker_v2.py). An earlier
# attempt at this port targeted eagle_worker_v2.py and confirmed-never-
# executed under this launch config (verified: zero "[BUDGET]" log lines
# appeared despite the server serving real requests). sglang 0.5.16 only
# ever had eagle_worker_v2.py (confirmed via that wheel's file listing --
# no non-v2 eagle_worker.py existed in 0.5.16 at all), so the original
# patch's target class has no forced 1:1 correspondence in 0.5.10; this
# file is the one this repo's configs actually exercise.
#
# CUDA graphs are out of scope here too: every launch script passes
# --disable-cuda-graph, and EAGLEWorker.init_cuda_graphs() early-returns
# under server_args.disable_cuda_graph before any graph runner is built.
import sys as _mvss_sys
import os as _mvss_os
import json as _mvss_json

_budget_gate_singleton = None
_budget_ctrl_mtime = None

_step_time_log_sentinel = _mvss_os.environ.get(
    'STEP_TIME_LOG_SENTINEL', '/root/sglang_work/step_time_log.enable'
)
_step_time_log_path = _mvss_os.environ.get(
    'STEP_TIME_LOG_PATH', '/root/sglang_work/step_time_log.jsonl'
)
_step_time_log_fh = None


def _step_time_log_enabled():
    """True iff the sentinel file exists -- checked fresh every call (cheap
    stat), not cached, so toggling takes effect on the very next decode
    step without a server restart."""
    return _mvss_os.path.exists(_step_time_log_sentinel)


def _step_time_log_write(row):
    global _step_time_log_fh
    try:
        if _step_time_log_fh is None:
            _step_time_log_fh = open(_step_time_log_path, 'a')
        _step_time_log_fh.write(_mvss_json.dumps(row) + '\n')
        _step_time_log_fh.flush()
    except Exception:
        pass


def _budget_get_gate():
    """Budget-pool scheduler, hot-reloaded from a control file so policy
    arms can be switched inside one server process."""
    global _budget_gate_singleton, _budget_ctrl_mtime
    _ctrl = _mvss_os.environ.get(
        'BUDGET_CONTROL_FILE', '/root/sglang_work/budget_control.json'
    )
    try:
        _m = _mvss_os.stat(_ctrl).st_mtime
    except OSError:
        _m = None
    if _m is not None and _m != _budget_ctrl_mtime:
        _mvss_sys.path.insert(0, '/workspace/projects/Speculative_decode_Echo/mvss_ext')
        from sglang_budget_gate import BudgetGate
        try:
            with open(_ctrl) as _f:
                _cfg = _mvss_json.load(_f)
            _budget_gate_singleton = BudgetGate.from_dict(_cfg)
            _budget_ctrl_mtime = _m
            print(f'[BUDGET] gate switched: {_budget_gate_singleton}', flush=True)
        except Exception as _e:
            print(f'[BUDGET] control read failed, keeping gate: {_e}', flush=True)
    if _budget_gate_singleton is None:
        _mvss_sys.path.insert(0, '/workspace/projects/Speculative_decode_Echo/mvss_ext')
        from sglang_budget_gate import BudgetGate
        _budget_gate_singleton = BudgetGate.from_env()
        print(f'[BUDGET] gate initialized: {_budget_gate_singleton}', flush=True)
    return _budget_gate_singleton
# ---------------------------------------------------------------------------

from sglang.srt.distributed import get_tp_group
from sglang.srt.hardware_backend.npu.graph_runner.eagle_draft_npu_graph_runner import (
    EAGLEDraftNpuGraphRunner,
)
from sglang.srt.layers.dp_attention import get_attention_tp_group
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.moe.utils import (
    speculative_moe_a2a_backend_context,
    speculative_moe_backend_context,
)
from sglang.srt.layers.utils.logprob import add_output_logprobs_for_spec_v1
from sglang.srt.managers.io_struct import UpdateWeightsFromTensorReqInput
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.mem_cache.common import (
    alloc_paged_token_slots_extend,
    alloc_token_slots,
    get_last_loc,
)
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.draft_utils import DraftBackendFactory
from sglang.srt.speculative.eagle_draft_cuda_graph_runner import (
    EAGLEDraftCudaGraphRunner,
)
from sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner import (
    EAGLEDraftExtendCudaGraphRunner,
)
from sglang.srt.speculative.eagle_info import (
    EagleDraftInput,
    EagleVerifyInput,
    EagleVerifyOutput,
)
from sglang.srt.speculative.eagle_utils import (
    build_tree_kernel_efficient,
    organize_draft_results,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_utils import (
    assign_draft_cache_locs,
    draft_tp_context,
    fast_topk,
    generate_token_bitmask,
    get_last_loc_large_page_size_large_top_k,
    load_token_map,
    maybe_detect_nan,
    maybe_detect_oob,
    select_top_k_tokens,
)
from sglang.srt.utils import (
    MultiprocessingSerializer,
    empty_context,
    get_available_gpu_memory,
    is_cuda,
    is_npu,
    next_power_of_2,
)
from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions

_is_npu = is_npu()

if is_cuda():
    from sgl_kernel import segment_packbits  # noqa: F401

logger = logging.getLogger(__name__)


class EAGLEWorker(TpModelWorker):

    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        tp_rank: int,
        dp_rank: Optional[int],
        moe_ep_rank: int,
        attn_cp_rank: int,
        moe_dp_rank: int,
        nccl_port: int,
        target_worker: TpModelWorker,
    ):
        # Parse arguments
        self.server_args = server_args
        self.topk = server_args.speculative_eagle_topk
        self.speculative_num_steps = server_args.speculative_num_steps
        self.speculative_num_draft_tokens = server_args.speculative_num_draft_tokens
        self.gpu_id = gpu_id
        self.device = server_args.device
        self.target_worker = target_worker
        self.page_size = server_args.page_size
        self.speculative_algorithm = SpeculativeAlgorithm.from_string(
            server_args.speculative_algorithm
        )

        # Override the context length of the draft model to be the same as the target model.
        server_args.context_length = target_worker.model_runner.model_config.context_len

        # Do not capture cuda graph in `super().__init__()`
        # It will be captured later.
        backup_disable_cuda_graph = server_args.disable_cuda_graph
        server_args.disable_cuda_graph = True
        # Share the allocator with a target worker.
        # Draft and target worker own their own KV cache pools.
        self.req_to_token_pool, self.token_to_kv_pool_allocator = (
            target_worker.get_memory_pool()
        )

        # Load hot token ids
        if self.speculative_algorithm.is_eagle3():
            if server_args.speculative_token_map is not None:
                logger.warning(
                    "Speculative token map specified, but EAGLE3 models already have this. Ignoring the specified token map."
                )
            self.hot_token_id = None
        elif server_args.speculative_token_map is not None:
            self.hot_token_id = load_token_map(server_args.speculative_token_map)
            server_args.json_model_override_args = (
                f'{{"hot_vocab_size": {len(self.hot_token_id)}}}'
            )
        else:
            self.hot_token_id = None

        # Init draft worker
        if server_args.enable_dp_attention and self.speculative_algorithm.is_eagle3():
            ctx = draft_tp_context(get_attention_tp_group())
        else:
            ctx = empty_context()
        with (
            ctx
        ), speculative_moe_backend_context(), speculative_moe_a2a_backend_context():
            super().__init__(
                server_args=server_args,
                gpu_id=gpu_id,
                tp_rank=tp_rank,
                pp_rank=0,  # FIXME
                dp_rank=dp_rank,
                moe_ep_rank=moe_ep_rank,
                attn_cp_rank=attn_cp_rank,
                moe_dp_rank=moe_dp_rank,
                nccl_port=nccl_port,
                is_draft_worker=True,
                req_to_token_pool=self.req_to_token_pool,
                token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
                memory_pool_config=target_worker.model_runner.memory_pool_config,
            )

        embed, head = self.target_worker.model_runner.model.get_embed_and_head()

        if self.speculative_algorithm.is_eagle3():
            # most cases EAGLE3 models don't share lm_head
            # but some models (e.g. nvidia/gpt-oss-120b-Eagle3) shares
            if (
                hasattr(self.draft_model_runner.model, "load_lm_head_from_target")
                and self.draft_model_runner.model.load_lm_head_from_target
            ):
                self.draft_model_runner.model.set_embed_and_head(embed, head)
            else:
                self.draft_model_runner.model.set_embed(embed)

            # grab hot token ids
            if self.draft_model_runner.model.hot_token_id is not None:
                self.hot_token_id = self.draft_model_runner.model.hot_token_id.to(
                    embed.device
                )

        else:
            if self.hot_token_id is not None:
                head = head.clone()
                self.hot_token_id = self.hot_token_id.to(head.device)
                head.data = head.data[self.hot_token_id]

            # Share the embedding and lm_head
            self.draft_model_runner.model.set_embed_and_head(embed, head)

        # Init attention backend and cuda graphs
        self.draft_model_runner.server_args.disable_cuda_graph = (
            backup_disable_cuda_graph
        )
        self.draft_tp_context = (
            draft_tp_context if server_args.enable_dp_attention else empty_context
        )
        self.eagle_use_aux_hidden_state = False
        if self.speculative_algorithm.is_eagle3():
            self.eagle_use_aux_hidden_state = True
            eagle_config = getattr(
                self.draft_model_runner.model_config.hf_config, "eagle_config", {}
            )
            self.eagle_use_aux_hidden_state = eagle_config.get(
                "use_aux_hidden_state", True
            )
        with self.draft_tp_context(
            self.draft_model_runner.tp_group
        ), speculative_moe_backend_context(), speculative_moe_a2a_backend_context():
            self.init_attention_backend()
            self.init_cuda_graphs()

        # Some dummy tensors
        self.num_new_pages_per_topk = torch.empty(
            (), dtype=torch.int64, device=self.device
        )
        self.extend_lens = torch.empty((), dtype=torch.int64, device=self.device)

        # --- MVSS: entropy_gate / v4 / v5 / v6 state -----------------------
        # Immutable copies of the launch-time shape (self.speculative_num_
        # steps/draft_tokens are mutated in place by _mvss_apply_shape_state
        # once that exists -- using them to detect "boot-time static
        # steps=0 config" would make that indistinguishable from entropy_
        # gate's own bypass state).
        self._launch_speculative_num_steps = server_args.speculative_num_steps
        self._launch_speculative_num_draft_tokens = (
            server_args.speculative_num_draft_tokens
        )
        # Lazily-built, cached shape states (see _mvss_build_shape_state/
        # _mvss_apply_shape_state below). Not built here: this runs inside
        # __init__ before the CALLER'S OWN init_attention_backend/
        # init_cuda_graphs call a few lines above has necessarily settled
        # -- built on first entropy_gate bypass/shrink instead.
        self._entropy_gate_bypass_state = None
        self._entropy_gate_normal_state = None
        self._entropy_gate_v4_shrunk_state = None
        self._entropy_gate_v4_shrunk_depth_built = None
        # entropy_gate: consecutive-steps-bypassed counter (dwell hysteresis).
        self._entropy_gate_bypass_streak = 0
        # entropy_gate_v5: asymmetric gate's latch + rolling evidence buffer
        # (fraction of rows hitting the shrunk tree's accept ceiling,
        # appended post-verify).
        self._entropy_gate_v5_shrunk = False
        self._entropy_gate_v5_accept_window: list = []
        # entropy_gate_v6: same latch/window shape as v5, but the window
        # buffers raw _step_h_mean entropy readings (appended at decision
        # time, before verify) instead of realized accept-length saturation.
        self._entropy_gate_v6_shrunk = False
        self._entropy_gate_v6_h_window: list = []
        # Shape-switch counter, for the v4-vs-v5-vs-v6 flapping comparison.
        self._entropy_gate_shape_switches = 0
        self._entropy_gate_prev_shrunk = False
        # ------------------------------------------------------------------

    def init_attention_backend(self):
        # Create multi-step attn backends and cuda graph runners
        draft_backend_factory = DraftBackendFactory(
            self.server_args,
            self.draft_model_runner,
            self.topk,
            self.speculative_num_steps,
        )

        # Initialize decode attention backend
        self.draft_attn_backend = draft_backend_factory.create_decode_backend()

        # Initialize draft extend attention backend (respects speculative_attention_mode setting)
        self.draft_extend_attn_backend = (
            draft_backend_factory.create_draft_extend_backend()
        )

        self.draft_model_runner.draft_attn_backend = self.draft_attn_backend

    def init_cuda_graphs(self):
        """Capture cuda graphs."""
        self.cuda_graph_runner = None
        self.cuda_graph_runner_for_draft_extend = None

        if self.server_args.disable_cuda_graph:
            return

        Device2DraftCudaGraphRunner = {
            "npu": EAGLEDraftNpuGraphRunner,
            "cuda": EAGLEDraftCudaGraphRunner,
        }
        # Capture draft
        if self.speculative_num_steps > 1:
            tic = time.perf_counter()
            before_mem = get_available_gpu_memory(self.device, self.gpu_id)
            logger.info(
                f"Capture draft cuda graph begin. This can take up to several minutes. avail mem={before_mem:.2f} GB"
            )
            self.cuda_graph_runner = Device2DraftCudaGraphRunner[
                self.target_worker.device
            ](self)
            after_mem = get_available_gpu_memory(self.device, self.gpu_id)
            logger.info(
                f"Capture draft cuda graph end. Time elapsed: {time.perf_counter() - tic:.2f} s. mem usage={(before_mem - after_mem):.2f} GB. avail mem={after_mem:.2f} GB."
            )

        # Capture extend
        if self.draft_extend_attn_backend and not _is_npu:
            tic = time.perf_counter()
            before_mem = get_available_gpu_memory(self.device, self.gpu_id)
            logger.info(
                f"Capture draft extend cuda graph begin. This can take up to several minutes. avail mem={before_mem:.2f} GB"
            )
            self.cuda_graph_runner_for_draft_extend = EAGLEDraftExtendCudaGraphRunner(
                self
            )
            after_mem = get_available_gpu_memory(self.device, self.gpu_id)
            logger.info(
                f"Capture draft extend cuda graph end. Time elapsed: {time.perf_counter() - tic:.2f} s. mem usage={(before_mem - after_mem):.2f} GB. avail mem={after_mem:.2f} GB."
            )

    @property
    def draft_model_runner(self):
        return self.model_runner

    def forward_batch_generation(self, batch: ScheduleBatch) -> GenerationBatchResult:
        """Run speculative decoding forward.

        NOTE: Many states of batch is modified as you go through. It is not guaranteed that
        the final output batch have the same state as the input.

        Args:
            batch: The batch to run forward. The state of the batch is modified as it runs.
        Returns:
            A tuple of the final logit output of the target model, next tokens accepted,
            the batch id (used for overlap schedule), and number of accepted tokens.
        """
        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            (
                logits_output,
                next_token_ids,
                seq_lens_cpu,
                can_run_cuda_graph,
            ) = self.forward_target_extend(batch)
            with self.draft_tp_context(
                self.draft_model_runner.tp_group
            ), speculative_moe_backend_context(), speculative_moe_a2a_backend_context():
                self.forward_draft_extend(
                    batch,
                    logits_output.hidden_states,
                    next_token_ids,
                    seq_lens_cpu,
                    logits_output.mm_input_embeds,
                )
            return GenerationBatchResult(
                logits_output=logits_output,
                next_token_ids=next_token_ids,
                num_accepted_tokens=0,
                can_run_cuda_graph=can_run_cuda_graph,
            )
        else:
            # === MVSS: entropy_gate / v4 / v5 / v6 decision block ==========
            # Ported from eagle_worker_v2.patched.py's forward_batch_
            # generation gate block (originally written against sglang
            # 0.5.16's EAGLEWorkerV2), re-targeted at 0.5.10's EAGLEWorker
            # (this class) -- the class this repo's launch configs actually
            # use (disable_overlap_schedule=True, topk=8). batch.reqs IS
            # available here (ScheduleBatch), so the original's Req._entropy_
            # gate_drafted per-request tracking ports directly with no
            # workaround. entropy_gate_v2/v3 (per-row split modes) are
            # explicitly NOT ported -- out of scope per the approved plan.
            _mvss_gate = _budget_get_gate()
            _is_idle = batch.forward_mode.is_idle()

            _step_time_log_on = _step_time_log_enabled()
            _step_h_mean = None
            if (
                _step_time_log_on
                or _mvss_gate.mode in (
                    "entropy_gate",
                    "entropy_gate_v4",
                    "entropy_gate_v5",
                    "entropy_gate_v6",
                )
            ) and not _is_idle:
                _si = batch.spec_info
                if _si is not None and getattr(_si, "topk_p", None) is not None and self.topk > 1:
                    _stp = _si.topk_p.clamp_min(1e-30)
                    _stp = _stp / _stp.sum(dim=-1, keepdim=True)
                    _row_h_t = -(_stp * _stp.log()).sum(dim=-1)
                    _step_h_mean = float(_row_h_t.mean().item())

            if _step_time_log_on:
                torch.cuda.synchronize()
                _step_t0 = time.perf_counter()

            # entropy_gate: bypass eligibility guard. A trivial (1-node)
            # verify indexes into a speculative_num_draft_tokens-wide KV
            # block that only a PRECEDING real draft() call allocates -- a
            # row fresh off prefill has no such block yet, so bypassing on
            # its first decode step is unsafe regardless of the atomic
            # shape switch. Require every row currently in the batch to
            # have had a real draft() before allowing a bypass.
            _entropy_gate_all_drafted = (not _is_idle) and bool(batch.reqs) and all(
                getattr(_r, "_entropy_gate_drafted", False) for _r in batch.reqs
            )

            _entropy_gate_streak = self._entropy_gate_bypass_streak
            _entropy_gate_dwell = _mvss_gate.effective_dwell_steps(_step_h_mean)
            _entropy_gate_within_dwell = (
                _mvss_gate.mode == "entropy_gate"
                and _entropy_gate_dwell > 0
                and _entropy_gate_streak < _entropy_gate_dwell
            )
            if _entropy_gate_within_dwell:
                _entropy_gate_bypass = (
                    _mvss_gate.mode == "entropy_gate" and _entropy_gate_all_drafted
                )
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

            # === entropy_gate_v4: shrunk real tree above the cutoff ========
            _entropy_gate_v4_mode = _mvss_gate.mode == "entropy_gate_v4"
            _entropy_gate_v4_shrink = (
                _entropy_gate_v4_mode
                and self._launch_speculative_num_steps != 0
                and not _is_idle
                and _mvss_gate.should_shrink_speculation(_step_h_mean)
            )

            # === entropy_gate_v5: asymmetric gate, same shrunk tree ========
            _entropy_gate_v5_mode = _mvss_gate.mode == "entropy_gate_v5"
            _entropy_gate_v5_eligible = (
                _entropy_gate_v5_mode
                and self._launch_speculative_num_steps != 0
                and not _is_idle
            )
            _entropy_gate_v5_shrink = False
            if _entropy_gate_v5_eligible:
                if self._entropy_gate_v5_shrunk:
                    if _mvss_gate.should_exit_shrink_v5(self._entropy_gate_v5_accept_window):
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

            # === entropy_gate_v6: same latch, entropy as the exit signal ===
            _entropy_gate_v6_mode = _mvss_gate.mode == "entropy_gate_v6"
            _entropy_gate_v6_eligible = (
                _entropy_gate_v6_mode
                and self._launch_speculative_num_steps != 0
                and not _is_idle
            )
            _entropy_gate_v6_shrink = False
            if _entropy_gate_v6_eligible:
                if self._entropy_gate_v6_shrunk:
                    if _step_h_mean is not None:
                        self._entropy_gate_v6_h_window.append(float(_step_h_mean))
                        _v6_keep = max(1, int(_mvss_gate.entropy_gate_v6_exit_window))
                        if len(self._entropy_gate_v6_h_window) > _v6_keep:
                            del self._entropy_gate_v6_h_window[:-_v6_keep]
                    if _mvss_gate.should_exit_shrink_v6(self._entropy_gate_v6_h_window):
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
                    else (_entropy_gate_v5_shrink if _entropy_gate_v5_mode else _entropy_gate_v4_shrink)
                )
                if _entropy_gate_cur_shrunk != self._entropy_gate_prev_shrunk:
                    self._entropy_gate_shape_switches += 1
                    self._entropy_gate_prev_shrunk = _entropy_gate_cur_shrunk

            _step_draft_elapsed = None
            if self._launch_speculative_num_steps == 0:
                spec_info = self._build_trivial_verify_input(batch)
            elif _entropy_gate_bypass:
                self._entropy_gate_ensure_shape_states()
                self._mvss_apply_shape_state(self._entropy_gate_bypass_state)
                spec_info = self._build_trivial_verify_input(batch)
            else:
                if _entropy_gate_v4_mode or _entropy_gate_v5_mode or _entropy_gate_v6_mode:
                    _v4_depth = max(1, int(_mvss_gate.entropy_gate_v4_shrunk_depth))
                    self._entropy_gate_v4_ensure_shrunk_state(_v4_depth)
                    _entropy_gate_use_shrunk = (
                        _entropy_gate_v6_shrink if _entropy_gate_v6_mode
                        else (_entropy_gate_v5_shrink if _entropy_gate_v5_mode else _entropy_gate_v4_shrink)
                    )
                    self._mvss_apply_shape_state(
                        self._entropy_gate_v4_shrunk_state
                        if _entropy_gate_use_shrunk
                        else self._entropy_gate_normal_state
                    )
                elif self._entropy_gate_normal_state is not None:
                    self._mvss_apply_shape_state(self._entropy_gate_normal_state)

                if _step_time_log_on:
                    torch.cuda.synchronize()
                    _step_draft_t0 = time.perf_counter()
                with self.draft_tp_context(
                    self.draft_model_runner.tp_group
                ), speculative_moe_backend_context(), speculative_moe_a2a_backend_context():
                    spec_info = self.draft(batch)
                if _step_time_log_on:
                    torch.cuda.synchronize()
                    _step_draft_elapsed = time.perf_counter() - _step_draft_t0
                if _mvss_gate.mode == "entropy_gate" and not _is_idle:
                    for _r in batch.reqs:
                        _r._entropy_gate_drafted = True

            if _step_time_log_on:
                torch.cuda.synchronize()
                _step_verify_t0 = time.perf_counter()
            logits_output, verify_output, model_worker_batch, can_run_cuda_graph = (
                self.verify(batch, spec_info)
            )
            if _step_time_log_on:
                torch.cuda.synchronize()
                _step_verify_elapsed = time.perf_counter() - _step_verify_t0

            # entropy_gate_v5: feed the rolling evidence window from THIS
            # step's realized accept lengths (ground truth, one entry per
            # row, only on steps that ran the shrunk tree).
            if _entropy_gate_v5_shrink and verify_output.accept_length_per_req_cpu:
                _v5_ceiling = _mvss_gate.entropy_gate_v5_shrunk_accept_ceiling()
                _v5_lens = verify_output.accept_length_per_req_cpu
                self._entropy_gate_v5_accept_window.append(
                    sum(1 for _al in _v5_lens if _al >= _v5_ceiling) / len(_v5_lens)
                )
                _v5_keep = max(1, int(_mvss_gate.entropy_gate_v5_exit_window))
                if len(self._entropy_gate_v5_accept_window) > _v5_keep:
                    del self._entropy_gate_v5_accept_window[:-_v5_keep]

            with self.draft_tp_context(
                self.draft_model_runner.tp_group
            ), speculative_moe_backend_context(), speculative_moe_a2a_backend_context():
                # NOTE: We should use `check_forward_draft_extend_after_decode`
                # when DP attention is enabled, but it is slow. Skip it for now.
                if (
                    self.server_args.enable_dp_attention
                    or batch.spec_info.verified_id.shape[0] > 0
                ):
                    # decode is not finished
                    self.forward_draft_extend_after_decode(batch)

            if _step_time_log_on:
                _step_time_log_write({
                    "t": time.perf_counter(),
                    "mode": _mvss_gate.mode,
                    "h_mean": _step_h_mean,
                    "bypass": bool(_entropy_gate_bypass),
                    "v4_shrink": bool(_entropy_gate_v4_shrink),
                    "v5_shrink": bool(_entropy_gate_v5_shrink),
                    "v6_shrink": bool(_entropy_gate_v6_shrink),
                    "shape_switches": self._entropy_gate_shape_switches,
                    "speculative_num_steps": self.speculative_num_steps,
                    "draft_elapsed": _step_draft_elapsed,
                    "verify_elapsed": _step_verify_elapsed,
                    "total_elapsed": time.perf_counter() - _step_t0,
                })

            return GenerationBatchResult(
                logits_output=logits_output,
                next_token_ids=verify_output.verified_id,
                num_accepted_tokens=sum(verify_output.accept_length_per_req_cpu),
                accept_length_per_req_cpu=verify_output.accept_length_per_req_cpu,
                can_run_cuda_graph=can_run_cuda_graph,
            )

    def check_forward_draft_extend_after_decode(self, batch: ScheduleBatch):
        local_need_forward = batch.spec_info.verified_id.shape[0] > 0
        if not self.server_args.enable_dp_attention:
            return local_need_forward

        global_need_forward = torch.tensor(
            [
                (local_need_forward),
            ],
            dtype=torch.int64,
        )
        torch.distributed.all_reduce(
            global_need_forward, group=get_tp_group().cpu_group
        )
        global_need_forward_cnt = global_need_forward[0].item()
        need_forward = global_need_forward_cnt > 0
        return need_forward

    def forward_target_extend(
        self, batch: ScheduleBatch
    ) -> Tuple[LogitsProcessorOutput, torch.Tensor, Optional[torch.Tensor], bool]:
        """Run the target extend.

        Args:
            batch: The batch to run. States could be modified.

        Returns:
            logits_output: The output of logits. It will contain the full hidden states.
            next_token_ids: Next token ids generated.
            seq_lens_cpu: CPU copy of sequence lengths for the draft prefill path.
            can_run_cuda_graph: Whether the target prefill ran with cuda graph.
        """
        # Forward with the target model and get hidden states.
        # We need the full hidden states to prefill the KV cache of the draft model.
        model_worker_batch = batch.get_model_worker_batch()
        model_worker_batch.capture_hidden_mode = CaptureHiddenMode.FULL
        batch_result = self.target_worker.forward_batch_generation(model_worker_batch)
        logits_output, next_token_ids = (
            batch_result.logits_output,
            batch_result.next_token_ids,
        )
        return (
            logits_output,
            next_token_ids,
            model_worker_batch.seq_lens_cpu,
            batch_result.can_run_cuda_graph,
        )

    def _draft_preprocess_decode(self, batch: ScheduleBatch):
        batch.maybe_evict_swa()
        for req in batch.reqs:
            req.decode_batch_idx += 1

        # Parse args
        num_seqs = batch.batch_size()
        spec_info = batch.spec_info

        # Accumulate penalty
        if batch.sampling_info.penalizer_orchestrator.is_required:
            # This is a relaxed version of penalties for speculative decoding.
            batch.sampling_info.penalizer_orchestrator.cumulate_output_tokens(
                spec_info.verified_id.to(torch.int64)
            )

        # Allocate cache locations
        # Layout of the out_cache_loc
        # [       topk 0         ] [       topk 1         ]
        # [iter=0, iter=1, iter=2] [iter=0, iter=1, iter=2]
        if self.page_size == 1:
            alloc_len_per_decode = self.speculative_num_steps * self.topk
            # TODO: We only need self.speculative_num_steps - 1 * topk cache loc
            out_cache_loc, token_to_kv_pool_state_backup = alloc_token_slots(
                batch.tree_cache,
                num_seqs * alloc_len_per_decode,
                backup_state=True,
            )
        else:
            if self.topk == 1:
                prefix_lens, seq_lens, last_loc = get_last_loc_large_page_size_top_k_1(
                    batch.req_to_token_pool.req_to_token,
                    batch.req_pool_indices,
                    batch.seq_lens,
                    self.speculative_num_steps,
                )
                prefix_lens_cpu = batch.seq_lens_cpu
                seq_lens_cpu = batch.seq_lens_cpu + self.speculative_num_steps
                extend_num_tokens = num_seqs * self.speculative_num_steps
            else:
                # In this case, the last partial page needs to be duplicated.
                # KV cache layout in batch.req_to_token_pool.req_to_token:
                #
                # | -------- | -- xxxx .. | -- xxxx .. | -- xxxx .. |
                #    prefix     top-k = 0    tok-k = 1    top-k = 2
                #
                #  "-" means prefix tokens
                #  "x" means speculative draft tokens
                #  "." means padded tokens

                (
                    prefix_lens,
                    seq_lens,
                    last_loc,
                    self.num_new_pages_per_topk,
                    self.extend_lens,
                    last_page_lens,
                ) = get_last_loc_large_page_size_large_top_k(
                    batch.req_to_token_pool.req_to_token,
                    batch.req_pool_indices,
                    batch.seq_lens,
                    self.speculative_num_steps,
                    self.topk,
                    self.page_size,
                )
                prefix_lens_cpu = batch.seq_lens_cpu
                last_page_lens_cpu = prefix_lens_cpu % self.page_size
                num_new_pages_per_topk = (
                    last_page_lens_cpu + self.speculative_num_steps + self.page_size - 1
                ) // self.page_size
                seq_lens_cpu = (
                    prefix_lens_cpu // self.page_size * self.page_size
                    + num_new_pages_per_topk * (self.page_size * self.topk)
                )
                extend_num_tokens = torch.sum((seq_lens_cpu - prefix_lens_cpu)).item()

            out_cache_loc, token_to_kv_pool_state_backup = (
                alloc_paged_token_slots_extend(
                    batch.tree_cache,
                    prefix_lens,
                    prefix_lens_cpu,
                    seq_lens,
                    seq_lens_cpu,
                    last_loc,
                    extend_num_tokens,
                    backup_state=True,
                )
            )

        if self.page_size > 1 and self.topk > 1:
            last_page_lens_cumsum = torch.cumsum(last_page_lens, dim=0)
            duplicate_cache_len = torch.sum(last_page_lens_cpu).item() * (self.topk - 1)
            target_cache_loc = torch.zeros(
                duplicate_cache_len, dtype=torch.int32, device=self.device
            )
            source_cache_loc = torch.zeros(
                duplicate_cache_len, dtype=torch.int32, device=self.device
            )
        else:
            # When source_cache_loc is not needed, simply skip
            duplicate_cache_len = 0
            source_cache_loc, target_cache_loc, last_page_lens_cumsum = None, None, None

        assign_draft_cache_locs[(num_seqs,)](
            batch.req_pool_indices,
            batch.req_to_token_pool.req_to_token,
            batch.seq_lens,
            self.extend_lens,
            self.num_new_pages_per_topk,
            out_cache_loc,
            source_cache_loc,
            target_cache_loc,
            last_page_lens_cumsum,
            duplicate_cache_len,
            batch.req_to_token_pool.req_to_token.shape[1],
            self.topk,
            self.speculative_num_steps,
            self.page_size,
            next_power_of_2(num_seqs),
            next_power_of_2(self.speculative_num_steps + self.page_size),
        )

        if self.page_size > 1 and self.topk > 1:
            if duplicate_cache_len > 0:
                self.draft_model_runner.token_to_kv_pool.move_kv_cache(
                    target_cache_loc, source_cache_loc
                )
            # Remove padded slots
            # TODO: We only need self.speculative_num_steps - 1 cache loc
            out_cache_loc = out_cache_loc[
                : num_seqs * self.topk * self.speculative_num_steps
            ]

        batch.out_cache_loc = out_cache_loc
        batch.seq_lens_sum = torch.sum(batch.seq_lens).item()
        batch.return_hidden_states = False
        spec_info.positions = batch.seq_lens.repeat_interleave(self.topk, dim=0)
        self.token_to_kv_pool_allocator.restore_state(token_to_kv_pool_state_backup)

    def _draft_preprocess_idle(self, batch: ScheduleBatch):
        batch.spec_info = EagleDraftInput.create_idle_input(
            device=self.device,
            hidden_size=self.model_config.hidden_size,
            dtype=self.model_config.dtype,
            topk=self.topk,
            capture_hidden_mode=CaptureHiddenMode.LAST,
        )

    def draft(self, batch: ScheduleBatch):
        # Parse args
        if batch.forward_mode.is_idle():
            self._draft_preprocess_idle(batch)
        else:
            self._draft_preprocess_decode(batch)

        spec_info = batch.spec_info
        assert isinstance(spec_info, EagleDraftInput)

        spec_info.capture_hidden_mode = CaptureHiddenMode.LAST
        spec_info.num_tokens_per_req = self.topk
        spec_info.num_tokens_for_logprob_per_req = self.topk
        batch.return_hidden_states = False

        # Get forward batch
        model_worker_batch = batch.get_model_worker_batch()
        assert model_worker_batch.capture_hidden_mode == CaptureHiddenMode.LAST
        forward_batch = ForwardBatch.init_new(
            model_worker_batch, self.draft_model_runner
        )
        can_cuda_graph = self.cuda_graph_runner and self.cuda_graph_runner.can_run(
            forward_batch
        )
        if can_cuda_graph:
            parent_list, top_scores_index, draft_tokens = self.cuda_graph_runner.replay(
                forward_batch
            )
        else:
            forward_batch.can_run_dp_cuda_graph = False
            if (
                not forward_batch.forward_mode.is_idle()
                and self.speculative_num_steps > 1
            ):
                # Skip attention backend init for idle mode or 1-step draft
                self.draft_attn_backend.init_forward_metadata(forward_batch)
            # Run forward steps
            parent_list, top_scores_index, draft_tokens = self.draft_forward(
                forward_batch
            )

        if batch.forward_mode.is_idle():
            return EagleVerifyInput.create_idle_input(
                self.topk,
                self.speculative_num_steps,
                self.speculative_num_draft_tokens,
            )

        (
            tree_mask,
            position,
            retrive_index,
            retrive_next_token,
            retrive_next_sibling,
            draft_tokens,
        ) = build_tree_kernel_efficient(
            spec_info.verified_id,
            parent_list,
            top_scores_index,
            draft_tokens,
            batch.seq_lens,
            batch.seq_lens_sum,
            self.topk,
            self.speculative_num_steps,
            self.speculative_num_draft_tokens,
        )

        return EagleVerifyInput(
            draft_token=draft_tokens,
            custom_mask=tree_mask,
            positions=position,
            retrive_index=retrive_index,
            retrive_next_token=retrive_next_token,
            retrive_next_sibling=retrive_next_sibling,
            retrive_cum_len=None,
            spec_steps=self.speculative_num_steps,
            topk=self.topk,
            draft_token_num=self.server_args.speculative_num_draft_tokens,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            seq_lens_sum=forward_batch.seq_lens_sum,
            seq_lens_cpu=forward_batch.seq_lens_cpu,
        )

    def draft_forward(self, forward_batch: ForwardBatch):
        # Parse args
        spec_info = forward_batch.spec_info
        assert isinstance(spec_info, EagleDraftInput)
        out_cache_loc = forward_batch.out_cache_loc
        topk_p, topk_index, hidden_states = (
            spec_info.topk_p,
            spec_info.topk_index,
            spec_info.hidden_states,
        )

        maybe_detect_nan(topk_p, "draft_forward: NaN in initial topk_p from spec_info")

        if self.hot_token_id is not None:
            topk_index = self.hot_token_id[topk_index]
        # TODO: We only need self.speculative_num_steps - 1 cache loc
        out_cache_loc = out_cache_loc.reshape(
            forward_batch.batch_size, self.topk, self.speculative_num_steps
        )
        out_cache_loc = out_cache_loc.permute((2, 0, 1)).reshape(
            self.speculative_num_steps, -1
        )

        # Return values
        score_list: List[torch.Tensor] = []
        token_list: List[torch.Tensor] = []
        parents_list: List[torch.Tensor] = []

        # Forward multiple steps
        scores = None
        for i in range(self.speculative_num_steps):
            input_ids, hidden_states, scores, tree_info = select_top_k_tokens(
                i, topk_p, topk_index, hidden_states, scores, self.topk
            )
            score_list.append(tree_info[0])
            token_list.append(tree_info[1])
            parents_list.append(tree_info[2])

            # We don't need to run the last forward. we get 1 token from draft prefill and (#spec steps - 1) tokens here
            if i == self.speculative_num_steps - 1:
                break

            # Set inputs
            forward_batch.input_ids = input_ids
            # This is a temporary fix for the case that the user is using standalone
            # speculative decoding and the draft model architecture is gpt-oss. gpt-oss
            # rope kernel needs cache_loc to be contiguous.
            if (
                self.server_args.speculative_algorithm == "STANDALONE"
                and self.model_config.hf_config.architectures[0] == "GptOssForCausalLM"
            ):
                out_cache_loc = out_cache_loc.contiguous()
            forward_batch.out_cache_loc = out_cache_loc[i]
            forward_batch.positions.add_(1)
            forward_batch.attn_backend = self.draft_attn_backend.attn_backends[i]
            spec_info.hidden_states = hidden_states

            # Run forward
            logits_output = self.draft_model_runner.forward(
                forward_batch, skip_attn_backend_init=True
            ).logits_output
            maybe_detect_nan(logits_output.next_token_logits, f"draft_forward step {i}")
            probs = torch.softmax(logits_output.next_token_logits, dim=-1)
            topk_p, topk_index = fast_topk(probs, self.topk, dim=-1)
            maybe_detect_oob(
                topk_index,
                0,
                logits_output.next_token_logits.shape[-1],
                f"draft_forward step {i}: topk_index OOB vs vocab_size={logits_output.next_token_logits.shape[-1]}",
            )
            if self.hot_token_id is not None:
                topk_index = self.hot_token_id[topk_index]
            hidden_states = logits_output.hidden_states

        parent_list, top_scores_index, draft_tokens = organize_draft_results(
            score_list, token_list, parents_list, self.speculative_num_draft_tokens
        )

        return parent_list, top_scores_index, draft_tokens

    def clear_cache_pool(self):
        # allocator and kv cache pool are shared with target worker
        pass

    # --- MVSS: adaptive-shape swap primitive ---------------------------
    # Rebuilds the draft-side and target-side attention backends for a new
    # (speculative_num_steps, speculative_num_draft_tokens) shape, and
    # atomically swaps a live worker onto a previously-built shape. No CUDA
    # graph runner fields exist here because every launch script in this
    # repo passes --disable-cuda-graph -- init_cuda_graphs() already early-
    # returns under that flag, so this port never captures or replays a
    # graph. Confirmed via direct read of this file: init_attention_backend
    # passes self.speculative_num_steps/self.topk (the worker's own live
    # attributes) into DraftBackendFactory, and draft()'s own EagleVerifyInput
    # construction reads draft_token_num off self.server_args.speculative_
    # num_draft_tokens specifically (not self.speculative_num_draft_tokens)
    # -- so the shape swap must mutate BOTH the instance attrs and
    # server_args to stay consistent, exactly as build_tree_kernel_efficient/
    # _draft_preprocess_decode read self.speculative_num_steps/self.topk
    # (the instance attrs) for KV-slot allocation sizing.
    def _mvss_build_shape_state(
        self, speculative_num_steps: int, speculative_num_draft_tokens: int
    ) -> dict:
        tic = time.perf_counter()
        before_mem = get_available_gpu_memory(self.device, self.gpu_id)

        sa = self.server_args
        backup = (
            self.speculative_num_steps,
            self.speculative_num_draft_tokens,
            self.topk,
            self.draft_attn_backend,
            self.draft_extend_attn_backend,
            self.draft_model_runner.draft_attn_backend,
            sa.speculative_num_steps,
            sa.speculative_num_draft_tokens,
        )
        try:
            self.speculative_num_steps = speculative_num_steps
            self.speculative_num_draft_tokens = speculative_num_draft_tokens
            sa.speculative_num_steps = speculative_num_steps
            sa.speculative_num_draft_tokens = speculative_num_draft_tokens

            if speculative_num_steps > 0:
                self.init_attention_backend()
                self.init_cuda_graphs()  # no-op: --disable-cuda-graph is always set
                draft_attn_backend = self.draft_attn_backend
                draft_extend_attn_backend = self.draft_extend_attn_backend
            else:
                # steps=0 is entropy_gate's bypass shape: _build_trivial_
                # verify_input skips draft()/draft_forward() entirely, so
                # nothing ever reads a draft-side attention backend for
                # this shape. Building one anyway crashes: sglang 0.5.10's
                # TritonMultiStepDraftBackend.__init__ builds attn_backends
                # as a list of length (speculative_num_steps - 1) and then
                # unconditionally indexes attn_backends[0] to read
                # max_context_len -- at steps=0 that list is empty and the
                # index raises IndexError (confirmed live). Skip building
                # the draft-side backend for this shape; only the target-
                # side rebuild below (which the trivial verify DOES use,
                # for its 1-token attention shape) matters here.
                draft_attn_backend = None
                draft_extend_attn_backend = None

            backup_init = self.target_worker.model_runner.init_new_workspace
            try:
                target_attn_backend = (
                    self.target_worker.model_runner._get_attention_backend(
                        init_new_workspace=True
                    )
                )
            finally:
                self.target_worker.model_runner.init_new_workspace = backup_init

            state = {
                "speculative_num_steps": speculative_num_steps,
                "speculative_num_draft_tokens": speculative_num_draft_tokens,
                "draft_attn_backend": draft_attn_backend,
                "draft_extend_attn_backend": draft_extend_attn_backend,
                "target_attn_backend": target_attn_backend,
            }
        finally:
            (
                self.speculative_num_steps,
                self.speculative_num_draft_tokens,
                self.topk,
                self.draft_attn_backend,
                self.draft_extend_attn_backend,
                self.draft_model_runner.draft_attn_backend,
                sa.speculative_num_steps,
                sa.speculative_num_draft_tokens,
            ) = backup

        after_mem = get_available_gpu_memory(self.device, self.gpu_id)
        logger.info(
            f"[MVSS] Built shape state steps={speculative_num_steps}: "
            f"elapsed={time.perf_counter() - tic:.2f}s, "
            f"mem={(before_mem - after_mem):.2f}GB"
        )
        return state

    def _mvss_apply_shape_state(self, state: dict) -> None:
        if self.speculative_num_steps == state["speculative_num_steps"]:
            return

        logger.info(
            "[MVSS] Switch shape: "
            f"steps {self.speculative_num_steps} -> {state['speculative_num_steps']}, "
            f"draft_tokens {self.speculative_num_draft_tokens} -> "
            f"{state['speculative_num_draft_tokens']}"
        )

        self.speculative_num_steps = state["speculative_num_steps"]
        self.speculative_num_draft_tokens = state["speculative_num_draft_tokens"]
        self.server_args.speculative_num_steps = state["speculative_num_steps"]
        self.server_args.speculative_num_draft_tokens = state[
            "speculative_num_draft_tokens"
        ]

        # draft_attn_backend/draft_extend_attn_backend are None on the
        # steps=0 bypass shape's state (never built -- see
        # _mvss_build_shape_state's comment). Leave the worker's existing
        # draft-side backend in place in that case: entropy_gate's bypass
        # path never calls draft()/draft_forward(), so nothing reads it,
        # and leaving the last real backend attached is safer than nulling
        # a field other code might not expect to be None.
        if state["draft_attn_backend"] is not None:
            self.draft_attn_backend = state["draft_attn_backend"]
            self.draft_model_runner.draft_attn_backend = state["draft_attn_backend"]
        if state["draft_extend_attn_backend"] is not None:
            self.draft_extend_attn_backend = state["draft_extend_attn_backend"]

        self.target_worker.model_runner.attn_backend = state["target_attn_backend"]

    def _entropy_gate_ensure_shape_states(self) -> None:
        """Lazily build and cache the NORMAL (launch-time shape) and BYPASS
        (steps=0, draft_tokens=1) shape states entropy_gate's trivial-verify
        path needs."""
        if self._entropy_gate_bypass_state is not None:
            return
        with (
            self.draft_tp_context(self.draft_model_runner.tp_group),
            speculative_moe_backend_context(),
            speculative_moe_a2a_backend_context(),
        ):
            self._entropy_gate_normal_state = self._mvss_build_shape_state(
                self.speculative_num_steps, self.speculative_num_draft_tokens
            )
            self._entropy_gate_bypass_state = self._mvss_build_shape_state(0, 1)

    def _entropy_gate_v4_ensure_shrunk_state(self, shrunk_depth: int) -> None:
        """entropy_gate_v4/v5/v6: lazily build and cache the SHRUNK shape (a
        small real tree at speculative_num_steps=shrunk_depth), plus the
        NORMAL shape these modes switch back to."""
        if (
            self._entropy_gate_v4_shrunk_state is not None
            and self._entropy_gate_v4_shrunk_depth_built == shrunk_depth
        ):
            return
        draft_tokens = max(2, int(shrunk_depth) * int(self.topk))
        with (
            self.draft_tp_context(self.draft_model_runner.tp_group),
            speculative_moe_backend_context(),
            speculative_moe_a2a_backend_context(),
        ):
            if self._entropy_gate_normal_state is None:
                self._entropy_gate_normal_state = self._mvss_build_shape_state(
                    self._launch_speculative_num_steps,
                    self._launch_speculative_num_draft_tokens,
                )
            self._entropy_gate_v4_shrunk_state = self._mvss_build_shape_state(
                int(shrunk_depth), draft_tokens
            )
        self._entropy_gate_v4_shrunk_depth_built = int(shrunk_depth)

    def _build_trivial_verify_input(self, batch: ScheduleBatch) -> "EagleVerifyInput":
        """Build a 1-node EagleVerifyInput rooted at the previous bonus
        token, for entropy_gate's bypass (speculative_num_steps==0) path:
        the target-verify kernel always accepts the root and samples one
        new bonus token from target logits -- functionally a plain decode.

        Field names match 0.5.10's actual EagleVerifyInput dataclass
        (retrive_*, not the 0.5.16 patch's retrieve_* spelling)."""
        draft_input: EagleDraftInput = batch.spec_info
        bs = batch.seq_lens.shape[0]
        device = self.device

        retrive_index = torch.arange(bs, dtype=torch.long, device=device).unsqueeze(1)
        retrive_next_token = torch.full((bs, 1), -1, dtype=torch.long, device=device)
        retrive_next_sibling = torch.full((bs, 1), -1, dtype=torch.long, device=device)

        custom_mask = torch.ones(
            int(batch.seq_lens_sum) + bs, dtype=torch.bool, device=device
        )
        positions = batch.seq_lens.to(torch.int64)

        return EagleVerifyInput(
            # verified_id is int32 (see EagleDraftInput.verify_input's own
            # construction, eagle_info.py:716) but verify_tree_greedy's
            # kernel requires int64 for its "candidates" arg (confirmed:
            # RuntimeError: Expected 'candidates' to be of type long).
            draft_token=draft_input.verified_id.to(torch.int64),
            custom_mask=custom_mask,
            positions=positions,
            retrive_index=retrive_index,
            retrive_next_token=retrive_next_token,
            retrive_next_sibling=retrive_next_sibling,
            retrive_cum_len=None,
            spec_steps=0,
            topk=self.topk,
            draft_token_num=1,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            seq_lens_sum=int(batch.seq_lens_sum),
            seq_lens_cpu=batch.seq_lens_cpu,
        )
    # ---------------------------------------------------------------------

    def verify(self, batch: ScheduleBatch, spec_info: EagleVerifyInput):
        seq_lens_pre_verify = batch.seq_lens.clone()
        spec_info.prepare_for_verify(batch, self.page_size)
        spec_info.num_tokens_per_req = self.speculative_num_steps + 1
        batch.return_hidden_states = False
        batch.forward_mode = (
            ForwardMode.TARGET_VERIFY
            if not batch.forward_mode.is_idle()
            else ForwardMode.IDLE
        )
        batch.spec_info = spec_info

        model_worker_batch = batch.get_model_worker_batch(
            seq_lens_cpu_cache=spec_info.seq_lens_cpu
        )
        assert model_worker_batch.capture_hidden_mode == spec_info.capture_hidden_mode

        if batch.has_grammar:
            retrieve_next_token_cpu = spec_info.retrive_next_token.cpu()
            retrieve_next_sibling_cpu = spec_info.retrive_next_sibling.cpu()
            draft_tokens_cpu = spec_info.draft_token.view(
                spec_info.retrive_next_token.shape
            ).cpu()

        # Forward
        batch_result = self.target_worker.forward_batch_generation(
            model_worker_batch, is_verify=True
        )
        logits_output, can_run_cuda_graph = (
            batch_result.logits_output,
            batch_result.can_run_cuda_graph,
        )

        vocab_mask = None
        if batch.has_grammar:
            # Generate the logit mask for structured output.
            # Overlap the CPU operations for bitmask generation with the forward pass.
            vocab_mask = generate_token_bitmask(
                batch.reqs,
                spec_info,
                retrieve_next_token_cpu,
                retrieve_next_sibling_cpu,
                draft_tokens_cpu,
                batch.sampling_info.vocab_size,
            )

            if vocab_mask is not None:
                assert spec_info.grammar is not None
                vocab_mask = vocab_mask.to(spec_info.retrive_next_token.device)
                # NOTE (sk): otherwise, this vocab mask will be the one from the previous extend stage
                # and will be applied to produce wrong results
                batch.sampling_info.vocab_mask = None

        maybe_detect_nan(logits_output.next_token_logits, "verify: target model logits")

        spec_info.hidden_states = logits_output.hidden_states
        res: EagleVerifyOutput = spec_info.verify(
            batch,
            logits_output,
            self.token_to_kv_pool_allocator,
            self.page_size,
            vocab_mask,
        )

        # Post process based on verified outputs.
        # Pick indices that we care (accepted)
        logits_output.next_token_logits = logits_output.next_token_logits[
            res.accepted_indices
        ]
        logits_output.hidden_states = logits_output.hidden_states[res.accepted_indices]

        if (
            self.target_worker.model_runner.hybrid_gdn_config is not None
            or self.target_worker.model_runner.mamba2_config is not None
            or self.target_worker.model_runner.hybrid_lightning_config is not None
        ):
            self._mamba_verify_update(
                batch, res, logits_output, spec_info, seq_lens_pre_verify
            )

        if batch.return_logprob:
            add_output_logprobs_for_spec_v1(batch, res, logits_output)

        # Prepare the batch for the next draft forwards.
        batch.forward_mode = (
            ForwardMode.DECODE if not batch.forward_mode.is_idle() else ForwardMode.IDLE
        )
        batch.spec_info = res.draft_input

        return logits_output, res, model_worker_batch, can_run_cuda_graph

    def _mamba_verify_update(
        self,
        batch: ScheduleBatch,
        res: EagleVerifyOutput,
        logits_output: LogitsProcessorOutput,
        spec_info: EagleVerifyInput,
        seq_lens_pre_verify: torch.Tensor,
    ):
        # Under DP attention, some ranks can be IDLE during target verify and never
        # initialize mamba forward metadata for this step.
        if batch.forward_mode.is_idle():
            return

        accepted_length = (
            torch.tensor(
                res.accept_length_per_req_cpu,
                device=logits_output.hidden_states.device,
                dtype=torch.int64,
            )
            + 1
        )
        cumulative_accepted_lengths = torch.cumsum(accepted_length, dim=0)
        # prepend 0 to the cumulative_accepted_lengths
        accepted_indices_start = torch.cat(
            [
                torch.zeros(
                    1,
                    dtype=cumulative_accepted_lengths.dtype,
                    device=cumulative_accepted_lengths.device,
                ),
                cumulative_accepted_lengths[:-1],
            ]
        )
        accepted_indices_offset = torch.arange(
            0,
            len(batch.seq_lens) * batch.spec_info.draft_token_num,
            step=batch.spec_info.draft_token_num,
            dtype=accepted_indices_start.dtype,
            device=accepted_indices_start.device,
        )

        # If topk > 1, we need to use retrieve_next_token and retrieve_next_sibling to handle the eagle tree custom attention mask
        # res.accepted_indices.shape[0] > 0 skips DP attn idle batch
        if spec_info.topk > 1 and res.accepted_indices.shape[0] > 0:
            # accepted_indices=[0,2,3,4,5,7,9,10,11], accepted_length=[4, 3, 2], cumulative_accepted_lengths=[4, 7, 9]
            # first_token_indices_per_req=prepend(0, accepted_indices[cumulative_accepted_lengths[:-1]]) = [0, 5, 10]
            # last_token_indices_per_req=accepted_indices[cumulative_accepted_lengths - 1] = [4, 9, 11] (last token ID of each req)
            # max_relative_indices_per_req = [4,4,1]; those are the per-req spec-decoding step offsets that contain the correct mamba caches
            # first_token_indices_per_req = res.accepted_indices[accepted_indices_start]
            accepted_steps = (
                res.accepted_indices[cumulative_accepted_lengths - 1]
                - accepted_indices_offset
            )
        else:
            accepted_steps = accepted_length - 1

        if batch.mamba_track_indices is not None:
            # If after verify, the request's seq_lens has crossed a mamba track interval,
            # we need to update the mamba state for the request at the crossing point.
            mamba_track_interval = self.server_args.mamba_track_interval
            to_track_mask = (
                seq_lens_pre_verify // mamba_track_interval
                != batch.seq_lens // mamba_track_interval
            )
            tracking_point = (
                batch.seq_lens // mamba_track_interval * mamba_track_interval
            )
            to_track_ith = torch.clamp(tracking_point - seq_lens_pre_verify - 1, min=0)
            mamba_steps_to_track = torch.where(
                to_track_mask,
                res.accepted_indices[to_track_ith + accepted_indices_start]
                - accepted_indices_offset,
                -1,
            )
        else:
            mamba_steps_to_track = None

        self.target_worker.model_runner.attn_backend.update_mamba_state_after_mtp_verify(
            accepted_steps=accepted_steps,
            mamba_track_indices=batch.mamba_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
            model=self.target_worker.model_runner.model,
        )

    def forward_draft_extend(
        self,
        batch: ScheduleBatch,
        hidden_states: torch.Tensor,
        next_token_ids: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor],
        mm_input_embeds: Optional[torch.Tensor] = None,
    ):
        """Run draft model extend. This API modifies the states of the batch.

        Args:
            batch: The batch to run.
            hidden_states: Hidden states from the target model forward
            next_token_ids: Next token ids generated from the target forward.
        """
        batch.spec_info = EagleDraftInput(
            hidden_states=hidden_states,
            verified_id=next_token_ids,
            num_tokens_per_req=1,
            num_tokens_for_logprob_per_req=1,
        )
        batch.return_hidden_states = False
        batch.spec_info.prepare_for_extend(batch)
        batch.spec_info.capture_hidden_mode = CaptureHiddenMode.LAST
        model_worker_batch = batch.get_model_worker_batch(
            seq_lens_cpu_cache=seq_lens_cpu
        )
        forward_batch = ForwardBatch.init_new(
            model_worker_batch, self.draft_model_runner
        )
        forward_batch.return_logprob = False
        if mm_input_embeds is not None:
            forward_batch.mm_input_embeds = mm_input_embeds
        logits_output = self.draft_model_runner.forward(forward_batch).logits_output
        maybe_detect_nan(logits_output.next_token_logits, "draft_extend_for_prefill")
        assert isinstance(forward_batch.spec_info, EagleDraftInput)
        assert forward_batch.spec_info is batch.spec_info
        self.capture_for_decode(logits_output, forward_batch.spec_info)

    def forward_draft_extend_after_decode(self, batch: ScheduleBatch):
        assert isinstance(batch.spec_info, EagleDraftInput)
        # Backup fields that will be modified in-place
        seq_lens_backup = batch.seq_lens.clone()
        seq_lens_cpu_backup = batch.seq_lens_cpu.clone()
        req_pool_indices_backup = batch.req_pool_indices
        accept_length_backup = batch.spec_info.accept_length
        return_logprob_backup = batch.return_logprob

        input_is_idle = batch.forward_mode.is_idle()

        if not input_is_idle and batch.spec_info.verified_id.numel() == 0:
            batch = batch.copy()
            batch.prepare_for_idle()
            hidden_size = (
                self.model_config.hidden_size * 3
                if self.speculative_algorithm.is_eagle3()
                and self.eagle_use_aux_hidden_state
                else self.model_config.hidden_size
            )
            batch.spec_info = EagleDraftInput.create_idle_input(
                device=self.device,
                hidden_size=hidden_size,
                dtype=self.model_config.dtype,
                topk=self.topk,
                capture_hidden_mode=CaptureHiddenMode.LAST,
            )

        batch.spec_info.num_tokens_per_req = self.speculative_num_steps + 1
        batch.spec_info.num_tokens_for_logprob_per_req = 1
        batch.spec_info.prepare_extend_after_decode(
            batch,
            self.speculative_num_steps,
        )
        batch.forward_mode = (
            ForwardMode.DRAFT_EXTEND
            if not batch.forward_mode.is_idle()
            else ForwardMode.IDLE
        )

        batch.return_hidden_states = False
        model_worker_batch = batch.get_model_worker_batch()
        assert model_worker_batch.capture_hidden_mode == CaptureHiddenMode.LAST
        forward_batch = ForwardBatch.init_new(
            model_worker_batch, self.draft_model_runner
        )
        if forward_batch.seq_lens_cpu is not None:
            forward_batch.seq_lens_sum = forward_batch.seq_lens_cpu.sum().item()
        else:
            forward_batch.seq_lens_sum = batch.seq_lens.sum().item()

        # Run
        can_cuda_graph = (
            self.cuda_graph_runner_for_draft_extend
            and self.cuda_graph_runner_for_draft_extend.can_run(forward_batch)
        )
        if can_cuda_graph:
            logits_output = self.cuda_graph_runner_for_draft_extend.replay(
                forward_batch
            )
            forward_batch.spec_info.topk_p, forward_batch.spec_info.topk_index = (
                logits_output.topk_p,
                logits_output.topk_index,
            )
            forward_batch.spec_info.hidden_states = logits_output.hidden_states
        else:
            forward_batch.can_run_dp_cuda_graph = False
            if not forward_batch.forward_mode.is_idle():
                self.draft_model_runner.attn_backend.init_forward_metadata(
                    forward_batch
                )
            logits_output = self.draft_model_runner.forward(
                forward_batch, skip_attn_backend_init=True
            ).logits_output
            self.capture_for_decode(logits_output, forward_batch.spec_info)

        maybe_detect_nan(
            logits_output.next_token_logits,
            f"draft_extend_after_decode (cuda_graph={can_cuda_graph})",
        )

        # Restore backup.
        # This is because `seq_lens` can be modified in `prepare_extend_after_decode`
        batch.forward_mode = (
            ForwardMode.DECODE if not input_is_idle else ForwardMode.IDLE
        )
        batch.seq_lens = seq_lens_backup
        batch.seq_lens_cpu = seq_lens_cpu_backup
        batch.req_pool_indices = req_pool_indices_backup
        batch.spec_info.accept_length = accept_length_backup
        batch.return_logprob = return_logprob_backup

    def capture_for_decode(
        self, logits_output: LogitsProcessorOutput, draft_input: EagleDraftInput
    ):
        probs = torch.softmax(logits_output.next_token_logits, dim=-1)
        draft_input.topk_p, draft_input.topk_index = fast_topk(probs, self.topk, dim=-1)
        draft_input.hidden_states = logits_output.hidden_states

    def update_weights_from_tensor(self, recv_req: UpdateWeightsFromTensorReqInput):
        monkey_patch_torch_reductions()
        named_tensors = MultiprocessingSerializer.deserialize(
            recv_req.serialized_named_tensors[self.tp_rank]
        )
        success, message = self.model_runner.update_weights_from_tensor(
            named_tensors=named_tensors,
            load_format=recv_req.load_format,
        )
        if not success:
            return success, message

        success, message = self.target_worker.model_runner.update_weights_from_tensor(
            named_tensors=named_tensors,
            load_format=recv_req.load_format,
        )
        return success, message


@torch.compile(dynamic=True, disable=_is_npu)
def get_last_loc_large_page_size_top_k_1(
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens,
    speculative_num_steps: int,
):
    prefix_lens = seq_lens
    seq_lens = prefix_lens + speculative_num_steps
    last_loc = get_last_loc(
        req_to_token,
        req_pool_indices,
        prefix_lens,
    )
    return prefix_lens, seq_lens, last_loc
