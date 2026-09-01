#!/usr/bin/env python3
"""Ground-truth state-transition analysis for entropy_gate_v4/v5/v6 from
STEP_TIME_LOG.

WHY THIS EXISTS SEPARATELY from the sweep script's own counting. The sweep
counts transitions only WITHIN each measurement window and sums across
passes, which undercounts badly: it misses every transition that straddles
a window boundary, and (worse) it produced a suspiciously invariant "6" for
five consecutive groups with differing shrunk fractions -- the tell that the
number was an artifact, not a property of the gate. Verified against the raw
log: the same traffic shows 80 flag transitions / 174 cumulative counter
switches, not 6.

The worker's own `switches` field is a CUMULATIVE per-worker counter and is
the authoritative number; `shrunk` is the per-step bool, from which episode
structure (how long each degraded stretch lasts) is reconstructed. Episode
LENGTH is the most diagnostic statistic available: under v6, an episode of
exactly entropy_gate_v6_exit_window steps means the gate exited at its first
structurally legal opportunity, which is the signature of a working exit
rule rather than a latch.

Modes are told apart by which diagnostic field is non-null: v6 emits
v6_window/v6_window_avg, v5 emits v5_window, v4 emits neither but does emit
`shrunk`/`switches`.
"""
import argparse
import json
import os
import statistics

STEP_LOG_PATH = "/home/ubuntu/sglang_work/step_time_log.jsonl"


def load(path, start_line=0):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        for i, l in enumerate(f):
            if i < start_line:
                continue
            l = l.strip()
            if not l:
                continue
            try:
                rows.append(json.loads(l))
            except json.JSONDecodeError:
                continue
    return rows


def classify(r):
    if r.get("v6_window") is not None or r.get("v6_window_avg") is not None:
        return "entropy_gate_v6"
    if r.get("v5_window") is not None:
        return "entropy_gate_v5"
    if r.get("shrunk") is not None or r.get("switches") is not None:
        return "entropy_gate_v4"
    return None


def episodes(flags):
    """Lengths of consecutive-shrunk runs."""
    out, cur = [], 0
    for f in flags:
        if f:
            cur += 1
        elif cur:
            out.append(cur)
            cur = 0
    if cur:
        out.append(cur)
    return out


def analyze(rows, label):
    flags = [bool(r.get("shrunk")) for r in rows]
    if not flags:
        return None
    sw = [r["switches"] for r in rows if r.get("switches") is not None]
    eps = episodes(flags)
    wa = [r["v6_window_avg"] for r in rows if r.get("v6_window_avg") is not None]
    d = {
        "mode": label,
        "steps": len(flags),
        "shrunk_frac": sum(flags) / len(flags),
        "flag_transitions": sum(1 for a, b in zip(flags, flags[1:]) if a != b),
        "counter_transitions": (sw[-1] - sw[0]) if len(sw) >= 2 else None,
        "episodes": len(eps),
        "episode_len_mean": statistics.mean(eps) if eps else None,
        "episode_len_median": statistics.median(eps) if eps else None,
        "episode_len_min": min(eps) if eps else None,
        "episode_len_max": max(eps) if eps else None,
        "episode_lens_sample": eps[:40],
    }
    if wa:
        d.update({
            "window_avg_n": len(wa),
            "window_avg_min": min(wa),
            "window_avg_mean": statistics.mean(wa),
            "window_avg_max": max(wa),
            "window_avg_frac_below_cutoff": sum(1 for w in wa if w < 1.35) / len(wa),
        })
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-line", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = load(STEP_LOG_PATH, args.start_line)
    by_mode = {}
    for r in rows:
        m = classify(r)
        if m:
            by_mode.setdefault(m, []).append(r)

    results = {}
    print(f"total rows read: {len(rows)} (from line {args.start_line})\n")
    for mode in ("entropy_gate_v4", "entropy_gate_v5", "entropy_gate_v6"):
        if mode not in by_mode:
            continue
        d = analyze(by_mode[mode], mode)
        results[mode] = d
        print(f"=== {mode} ===")
        print(f"  steps={d['steps']}  shrunk={d['shrunk_frac']*100:.1f}%")
        print(f"  transitions: flags={d['flag_transitions']}  counter={d['counter_transitions']}")
        print(f"  shrunk episodes={d['episodes']}  len mean={d['episode_len_mean']:.1f} "
              f"median={d['episode_len_median']} min={d['episode_len_min']} max={d['episode_len_max']}")
        print(f"  episode lens: {d['episode_lens_sample']}")
        if "window_avg_n" in d:
            print(f"  v6 window_avg: min={d['window_avg_min']:.3f} mean={d['window_avg_mean']:.3f} "
                  f"max={d['window_avg_max']:.3f}  below 1.35: "
                  f"{d['window_avg_frac_below_cutoff']*100:.1f}% of {d['window_avg_n']}")
        print()

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
