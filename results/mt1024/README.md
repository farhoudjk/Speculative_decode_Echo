# mt=1024 results

Reruns at `max_new_tokens=1024` (ECHO-paper-scale output length), motivated
by the mt=32 sweep showing large per-pass throughput variance (CoV up to
~35% at n>=128) that flipped comparison signs across reruns. Longer
generations dilute a single transient stall's effect on a pass's aggregate
throughput (more verify rounds per request to average over), so mt=1024 was
tried as a way to get a cleaner read on real algorithmic differences vs.
serving-layer noise.

- `diag_humaneval_n128_256_3pass.log` — `scripts/diag_mt1024.py`.
  priced_scaled_full vs echo_full, humaneval only, n=128/256, 3 passes.
  Result: no sign flip (unlike mt=32), priced_scaled_full held a consistent
  +10% throughput edge both n. n=256 pass0 had heavy request failures
  (140/256 and 138/256, both arms roughly equally) -- flagged, not filtered
  out of the medians shown.
- `diag_humaneval_n32_64_160_3pass.log` — `scripts/diag_mt1024_more_n.py`.
  Same A/B, extended to n=32/64/160. No failures at any of these n. Result
  was NOT a clean win for priced_scaled_full at every n -- roughly a wash at
  n=64, echo_full ahead at n=32 and n=160. n=32's MAT gap (-5.86%) was the
  largest MAT divergence seen in any comparison this project, worth
  rechecking with more passes before trusting.
- `full_sweep_3datasets_6arms_5n_1pass.log` — `scripts/full_sweep_mt1024_1pass.py`.
  Full grid: 3 datasets x 6 arms x 5 batch sizes (32/64/128/160/256), 1 pass
  each (90 cells; 3 passes would have been ~3 days of continuous runtime).
  Zero request failures across all 90 cells. Throughput numbers are still
  too noisy at 1 pass to read edge signs from (same arm swings from -37% to
  +152% throughput edge across n within one dataset). The one MAT signal
  that looks structural rather than noise: `echo_calibrated` (Priority-1
  only, no revival) shows a consistent MAT deficit vs `echo_full` in every
  one of the 15 dataset x n cells (-4% to -9%), unlike every other arm
  which stays within roughly +-4%. Consistent with the byte-identical-mask
  finding for `priced_scaled_full` vs `echo_full` at budget_depth=4 -- the
  one arm here that ISN'T mask-identical to echo_full (echo_calibrated,
  since it skips revival) is the one arm with a real, consistent MAT gap.
