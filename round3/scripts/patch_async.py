"""Patch the installed eagle_worker_v2.py (not a repo file) with an opt-in
no-wait entropy path for entropy_gate_v5.

Control key: "entropy_gate_v5_async": true  (default false = original code path).
When on (and step-time logging is off), the step's batch-mean entropy is
computed on the GPU as before, but instead of .item() (which blocks the CPU
until the GPU catches up) it is copied to pinned host memory with
non_blocking=True and a CUDA event is recorded. The gate decision on step t
uses the entropy computed on step t-1, which is read after waiting on that
step's event (already complete in practice). The stale value is discarded
when the batch's request set changes, so a new batch never inherits another
batch's entropy (that step simply cannot enter the shrunk state).
"""
import sys

path = sys.argv[1]
src = open(path).read()

# 1. read the flag when the control file is (re)loaded
old1 = """            _budget_gate_singleton = BudgetGate.from_dict(_cfg)
            _budget_ctrl_mtime = _m
"""
new1 = """            _budget_gate_singleton = BudgetGate.from_dict(_cfg)
            _budget_gate_singleton._v5_async = bool(_cfg.get('entropy_gate_v5_async', False))
            _budget_ctrl_mtime = _m
"""
assert src.count(old1) == 1
src = src.replace(old1, new1)

# 2. per-worker state
old2 = """        self._entropy_gate_v5_shrunk = False
        self._entropy_gate_v5_accept_window: list = []


        self._entropy_gate_v6_shrunk = False
"""
new2 = """        self._entropy_gate_v5_shrunk = False
        self._entropy_gate_v5_accept_window: list = []
        self._v5_async_bufs = None
        self._v5_async_slot = 0
        self._v5_async_pending = None


        self._entropy_gate_v6_shrunk = False
"""
assert src.count(old2) == 1
src = src.replace(old2, new2)

# 3. the entropy read
old3 = """                    _row_h_t = -(_stp * _stp.log()).sum(dim=-1)
                    _step_h_mean = float(_row_h_t.mean().item())
"""
new3 = """                    _row_h_t = -(_stp * _stp.log()).sum(dim=-1)
                    if (
                        getattr(_mvss_gate, "_v5_async", False)
                        and _mvss_gate.mode == "entropy_gate_v5"
                        and not _step_time_log_on
                    ):
                        _step_h_mean = self._v5_async_entropy(
                            _row_h_t.mean(), batch
                        )
                    else:
                        _step_h_mean = float(_row_h_t.mean().item())
"""
assert src.count(old3) == 1
src = src.replace(old3, new3)

# 4. helper method, inserted before forward_batch_generation
old4 = """    def forward_batch_generation(self, batch: ScheduleBatch, on_publish=None):"""
new4 = """    def _v5_async_entropy(self, h_dev, batch):
        # Returns the previous step's batch-mean entropy (float) or None, and
        # starts a non-blocking device->host copy of this step's value.
        if self._v5_async_bufs is None:
            self._v5_async_bufs = [
                torch.empty((), dtype=torch.float32, pin_memory=True),
                torch.empty((), dtype=torch.float32, pin_memory=True),
            ]
        key = tuple(r.rid for r in batch.reqs)
        prev = None
        pend = self._v5_async_pending
        if pend is not None:
            slot, ev, pkey = pend
            if pkey == key:
                ev.synchronize()
                prev = float(self._v5_async_bufs[slot].item())
        slot = self._v5_async_slot
        self._v5_async_slot ^= 1
        self._v5_async_bufs[slot].copy_(h_dev.float(), non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        self._v5_async_pending = (slot, ev, key)
        return prev

    def forward_batch_generation(self, batch: ScheduleBatch, on_publish=None):"""
assert src.count(old4) == 1
src = src.replace(old4, new4)

open(path, "w").write(src)
print("patched", path)
