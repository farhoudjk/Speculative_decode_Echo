#!/usr/bin/env python3
"""Parse sweep output logs into one JSON summary, with outlier filtering.

Sources (later ones override earlier ones at the (dataset, n) granularity --
never mixes pass-counts within one cell):
  - b0nx791a8.output : original run -- gsm8k (all n), alpaca (all n),
    humaneval n=1 only (it hung partway through humaneval n=32). 3 passes.
  - bxvg4xzlz.output : resume run -- humaneval n=32/64/128/256, 3 passes,
    clean completion (connection-leak fix applied).
  - batk6em62.output : 7-pass rerun of n=128/256 ONLY, all 3 datasets --
    overrides the 3-pass n=128/256 data above wherever it's present. Run
    this parser only after that background task has fully completed.

Outlier handling (standing instruction): per (dataset, n, arm) cell, flag a
pass as an outlier if its throughput falls outside median*[1/3, 3] of that
cell's own per-pass throughput values. Drop flagged passes before computing
the reported median. Never drop below 2 remaining passes (falls back to
keeping everything for that cell). Edge-vs-echo_full uses only pass indices
that are non-outlier on BOTH sides of the comparison.
"""
import re, json, os, statistics

ORIG = r"C:\Users\Farhoud\AppData\Local\Temp\claude\c--Users-Farhoud-Desktop-Amr-TSE\dec1db02-9f01-4991-8167-11462043ecc4\tasks\b0nx791a8.output"
RESUME = r"C:\Users\Farhoud\AppData\Local\Temp\claude\c--Users-Farhoud-Desktop-Amr-TSE\dec1db02-9f01-4991-8167-11462043ecc4\tasks\bxvg4xzlz.output"
SEVEN_PASS = r"C:\Users\Farhoud\AppData\Local\Temp\claude\c--Users-Farhoud-Desktop-Amr-TSE\dec1db02-9f01-4991-8167-11462043ecc4\tasks\batk6em62.output"
OUT = r"C:\Users\Farhoud\AppData\Local\Temp\claude\c--Users-Farhoud-Desktop-Amr-TSE\dec1db02-9f01-4991-8167-11462043ecc4\scratchpad\sweep_results.json"

LINE_RE = re.compile(
    r"\[(?P<ds>\w+)\]\[pass(?P<p>\d+)\]\s+n=\s*(?P<n>\d+)\s+(?P<arm>\S+)\s+"
    r"MAT=(?P<mat>[\d.]+)\s+tput=\s*(?P<tput>[\d.]+)\s+ITL=\s*(?P<itl>[\d.]+)ms\s+"
    r"TTFT=(?P<ttft>[\d.]+)s\s+E2E=\s*(?P<e2e>[\d.]+)s\s+p95=\s*(?P<p95>[\d.]+)s\s+fail=(?P<fail>\d+)"
)

METRICS = ["mat", "throughput", "itl_mean_ms", "ttft_mean", "e2e_mean", "e2e_p95"]
LOWER_BETTER = {"itl_mean_ms", "ttft_mean", "e2e_mean", "e2e_p95"}
ARMS = ["uniform", "echo_calibrated", "priced_best", "priced_scaled",
        "priced_scaled_full", "echo_full"]

OUTLIER_LO, OUTLIER_HI = 1/3, 3.0
MIN_KEPT = 2


def parse_file(path, allow):
    """allow: fn(ds, n) -> bool, restricts which (dataset, n) pairs to accept."""
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = LINE_RE.search(line)
            if not m:
                continue
            ds, n = m.group("ds"), int(m.group("n"))
            if not allow(ds, n):
                continue
            key = (ds, n, m.group("arm"), int(m.group("p")))
            rows[key] = {
                "mat": float(m.group("mat")),
                "throughput": float(m.group("tput")),
                "itl_mean_ms": float(m.group("itl")),
                "ttft_mean": float(m.group("ttft")),
                "e2e_mean": float(m.group("e2e")),
                "e2e_p95": float(m.group("p95")),
                "fail": int(m.group("fail")),
            }
    return rows


def outlier_filter_indices(cell_rows_by_pass):
    """cell_rows_by_pass: {pass_idx: row}. Returns (kept_pass_idx_set, n_dropped)."""
    if len(cell_rows_by_pass) < 3:
        return set(cell_rows_by_pass), 0
    tputs = {p: r["throughput"] for p, r in cell_rows_by_pass.items()}
    med_t = statistics.median(tputs.values())
    kept = {p for p, t in tputs.items() if med_t * OUTLIER_LO <= t <= med_t * OUTLIER_HI}
    if len(kept) < MIN_KEPT:
        return set(cell_rows_by_pass), 0
    return kept, len(cell_rows_by_pass) - len(kept)


rows = {}
rows.update(parse_file(ORIG, lambda ds, n: ds in ("gsm8k", "alpaca") or (ds == "humaneval" and n == 1)))
rows.update(parse_file(RESUME, lambda ds, n: ds == "humaneval" and n != 1))

seven_pass_applied = False
if os.path.exists(SEVEN_PASS):
    new_rows = parse_file(SEVEN_PASS, lambda ds, n: n in (128, 256))
    if new_rows:
        touched = set((k[0], k[1]) for k in new_rows)
        rows = {k: v for k, v in rows.items() if (k[0], k[1]) not in touched}
        rows.update(new_rows)
        seven_pass_applied = True
        print(f"applied 7-pass override for (dataset,n) pairs: {sorted(touched)}")

datasets = sorted(set(k[0] for k in rows), key=["gsm8k", "alpaca", "humaneval"].index)
ns = sorted(set(k[1] for k in rows))

print(f"parsed {len(rows)} raw cell-pass rows across datasets={datasets} ns={ns}")
print(f"7-pass n=128/256 override applied: {seven_pass_applied}")

# per-(ds,n,arm) kept pass-index set, computed once and reused for both medians and edges
kept_idx = {}
total_dropped = 0
for ds in datasets:
    for n in ns:
        for arm in ARMS:
            cell = {p: rows[(dsx, nx, ax, p)] for (dsx, nx, ax, p) in rows if dsx == ds and nx == n and ax == arm}
            if not cell:
                continue
            kset, ndrop = outlier_filter_indices(cell)
            kept_idx[(ds, n, arm)] = kset
            total_dropped += ndrop
print(f"total outlier passes dropped across all cells: {total_dropped}")

medians = {}
for ds in datasets:
    for n in ns:
        for arm in ARMS:
            key = (ds, n, arm)
            if key not in kept_idx:
                continue
            all_cell = {p: rows[(ds, n, arm, p)] for p in range(20) if (ds, n, arm, p) in rows}
            kset = kept_idx[key]
            kept_rows = [all_cell[p] for p in sorted(kset)]
            m = {k: statistics.median([r[k] for r in kept_rows]) for k in METRICS}
            m["n_passes"] = len(all_cell)
            m["n_kept"] = len(kept_rows)
            m["n_dropped_outliers"] = len(all_cell) - len(kept_rows)
            m["fails"] = sum(r["fail"] for r in all_cell.values())
            medians[f"{ds}|{n}|{arm}"] = m

edges = {}
for ds in datasets:
    for n in ns:
        base_key = (ds, n, "echo_full")
        if base_key not in kept_idx:
            continue
        base_kept = kept_idx[base_key]
        for arm in ARMS:
            if arm == "echo_full":
                continue
            arm_key = (ds, n, arm)
            if arm_key not in kept_idx:
                continue
            common = sorted(kept_idx[arm_key] & base_kept)
            if len(common) < 2:
                continue
            per_pass = []
            for p in common:
                a = rows[(ds, n, arm, p)]
                b = rows[(ds, n, "echo_full", p)]
                e = {}
                for k in METRICS:
                    if not b[k]:
                        continue
                    d = 100 * (a[k] - b[k]) / b[k]
                    e[k] = -d if k in LOWER_BETTER else d
                per_pass.append(e)
            edges[f"{ds}|{n}|{arm}"] = {k: statistics.median([e[k] for e in per_pass if k in e])
                                         for k in METRICS}
            edges[f"{ds}|{n}|{arm}"]["n_passes_used"] = len(common)

summary = {
    "datasets": datasets,
    "ns": ns,
    "arms": ARMS,
    "metrics": METRICS,
    "medians": medians,
    "edges_vs_echo_full": edges,
    "raw_row_count": len(rows),
    "total_outlier_passes_dropped": total_dropped,
    "outlier_rule": f"pass dropped if throughput outside median*[{OUTLIER_LO:.3f}, {OUTLIER_HI}] for that cell (min {MIN_KEPT} passes retained)",
    "seven_pass_override_applied": seven_pass_applied,
}
with open(OUT, "w") as f:
    json.dump(summary, f, indent=1)
print(f"wrote {OUT}")
