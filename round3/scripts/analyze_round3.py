#!/usr/bin/env python3
"""Analyse round3_runs.py output.  No GPU needed.

  python analyze_round3.py w6 results_round3/closed.jsonl --baseline eagle3
  python analyze_round3.py w3 results_round3/closed.jsonl
  python analyze_round3.py w8 results_round3/closed.jsonl
  python analyze_round3.py w7 results_round3/steplog.jsonl
  python analyze_round3.py w4 results_round3/openloop.jsonl --slo-ttft 2.0 --slo-tpot 0.05

w6: per (model, T, dataset, n) the paired ratio HEDGE / baseline over prompt
    groups (median of passes within a group), geometric mean, 95% bootstrap CI
    (10k resamples of groups), Wilcoxon signed-rank p; plus the dataset mean
    (groups resampled jointly across datasets) with Holm across models.
"""
import argparse
import collections
import json
import math
import random
import statistics as st


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def group_medians(rows, key="throughput"):
    """(model,T,dataset,n,tag,depth,group) -> median over passes."""
    d = collections.defaultdict(list)
    for r in rows:
        if r.get(key) is not None:
            d[(r["model"], r["temperature"], r["dataset"], r["n"], r["tag"],
               r["depth"], r["group"])].append(r[key])
    return {k: st.median(v) for k, v in d.items()}


def boot_ci(logs, B=10000, seed=0):
    rng = random.Random(seed)
    m = len(logs)
    means = sorted(sum(rng.choice(logs) for _ in range(m)) / m for _ in range(B))
    return math.exp(means[int(.025 * B)]), math.exp(means[int(.975 * B)])


def wilcoxon_p(logs):
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon(logs).pvalue) if any(logs) else 1.0
    except Exception:  # noqa: BLE001
        return float("nan")


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def paired(gm, tag, base):
    """{(model,T,ds,n): [log ratios per group]} for tag vs base at same depth."""
    out = collections.defaultdict(list)
    for (m, T, ds, n, tg, dep, g), v in gm.items():
        if tg != tag:
            continue
        b = gm.get((m, T, ds, n, base, dep, g))
        if b:
            out[(m, T, ds, n)].append(math.log(v / b))
    return out


def w6(rows, a):
    gm = group_medians(rows)
    pr = paired(gm, a.tag, a.baseline)
    print(f"{a.tag} vs {a.baseline}: geo-mean ratio [95% CI], Wilcoxon p, groups")
    for k in sorted(pr):
        L = pr[k]
        lo, hi = boot_ci(L)
        print(f"  {k}: {math.exp(sum(L)/len(L)):.3f} [{lo:.3f}, {hi:.3f}]  p={wilcoxon_p(L):.3g}  g={len(L)}")
    # dataset mean per (model,T,n): resample groups jointly across datasets
    by = collections.defaultdict(dict)
    for (m, T, ds, n), L in pr.items():
        by[(m, T, n)][ds] = L
    keys, ps = sorted(by), []
    print("mean over datasets (joint group resampling):")
    res = []
    for k in keys:
        dsl = by[k]
        G = min(len(v) for v in dsl.values())
        per_group = [sum(dsl[d][g] for d in dsl) / len(dsl) for g in range(G)]
        lo, hi = boot_ci(per_group)
        p = wilcoxon_p(per_group)
        ps.append(p)
        res.append((k, math.exp(sum(per_group) / G), lo, hi, p, G, len(dsl)))
    for (k, r, lo, hi, p, G, nd), padj in zip(res, holm(ps) if ps else []):
        print(f"  {k}: {r:.3f} [{lo:.3f}, {hi:.3f}]  p={p:.3g} Holm={padj:.3g}  groups={G} datasets={nd}")


def cell_mean(rows):
    """(model,T,dataset,n,tag,depth) -> mean over groups of per-group medians."""
    gm = group_medians(rows)
    d = collections.defaultdict(list)
    for (m, T, ds, n, tg, dep, g), v in gm.items():
        d[(m, T, ds, n, tg, dep)].append(v)
    return {k: st.mean(v) for k, v in d.items()}


def w3(rows, a):
    cm = cell_mean(rows)
    static = collections.defaultdict(dict)
    hedge = collections.defaultdict(dict)
    for (m, T, ds, n, tg, dep), v in cm.items():
        if tg == "eagle3":
            static[(m, T, ds, n)][dep] = v
        elif tg.startswith("hedge") or tg == "latch":
            hedge[(m, T, ds, n)][(tg, dep)] = v
    print("best static depth per n (tok/s), and each HEDGE config relative to it")
    for k in sorted(static):
        s = static[k]
        bd = max(s, key=s.get)
        line = "  ".join(f"S={d}:{s[d]:.0f}" for d in sorted(s))
        print(f"{k}: best S={bd} ({s[bd]:.0f})   [{line}]")
        for (tg, dep), v in sorted(hedge.get(k, {}).items()):
            print(f"     {tg}@D{dep}: {v:.0f} tok/s = {v/s[bd]:.3f}x best static, "
                  f"{v/s.get(dep, float('nan')):.3f}x static at its D_full")


def w8(rows, a):
    cm = cell_mean(rows)
    print("2x2 interaction: (hedge/echo) vs (hedge_noecho/eagle3), same depth")
    keys = {(m, T, ds, n, dep) for (m, T, ds, n, tg, dep) in cm}
    for k in sorted(keys):
        m, T, ds, n, dep = k
        g = lambda t: cm.get((m, T, ds, n, t, dep))
        e3, ec, h, hn = g("eagle3"), g("echo"), g("hedge"), g("hedge_noecho")
        if None in (e3, ec, h, hn):
            continue
        print(f"{k}: EAGLE3 {e3:.0f} ECHO {ec:.0f} HEDGE {h:.0f} HEDGE-noECHO {hn:.0f} | "
              f"shape gain over ECHO {h/ec:.3f}, over plain {hn/e3:.3f}, "
              f"interaction {(h/ec)/(hn/e3):.3f}")


def w7(rows, a):
    """Fit t(D) = t0 + kappa*D per live-batch bin from logged steps."""
    bins = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 128), (129, 256)]
    pts = collections.defaultdict(lambda: collections.defaultdict(lambda: ([], [], [])))
    for r in rows:
        for s in r.get("steps") or []:
            if s.get("elapsed_s") is None or s.get("batch_size") is None:
                continue
            for lo, hi in bins:
                if lo <= s["batch_size"] <= hi:
                    t = pts[(r["model"], lo, hi)][s["spec_steps"]]
                    t[0].append(1000 * s["elapsed_s"])
                    t[1].append(1000 * (s.get("draft_elapsed_s") or 0))
                    t[2].append(1000 * (s.get("verify_elapsed_s") or 0))
    print("per batch bin: depth -> median step/draft/verify ms; affine fit t0, kappa, R^2")
    for key in sorted(pts):
        D = sorted(d for d in pts[key] if len(pts[key][d][0]) >= 20)
        if len(D) < 2:
            continue
        T = [st.median(pts[key][d][0]) for d in D]
        xm, ym = st.mean(D), st.mean(T)
        sxx = sum((x - xm) ** 2 for x in D)
        k = sum((x - xm) * (y - ym) for x, y in zip(D, T)) / sxx
        t0 = ym - k * xm
        ss_res = sum((y - (t0 + k * x)) ** 2 for x, y in zip(D, T))
        ss_tot = sum((y - ym) ** 2 for y in T) or 1e-12
        r2 = 1 - ss_res / ss_tot
        resid = " ".join(f"{y-(t0+k*x):+.1f}" for x, y in zip(D, T))
        det = " ".join(f"D{d}:{st.median(pts[key][d][0]):.1f}/{st.median(pts[key][d][1]):.1f}/"
                       f"{st.median(pts[key][d][2]):.1f}" for d in D)
        print(f"{key}: t0={t0:.1f} kappa={k:.2f} t0/kappa={t0/k if k else float('nan'):.2f} "
              f"R2={r2:.3f} resid[{resid}]\n    {det}")


def w4(rows, a):
    print("arm rate | TTFT p50 p99 (s) | TPOT p50 p99 (ms) | E2E p50 p99 (s) | goodput req/s | SLO met %")
    agg = collections.defaultdict(list)
    for r in rows:
        agg[(r["arm"], r["rate"])].append(r)
    for (arm, rate), reps in sorted(agg.items()):
        req = [q for r in reps for q in r["requests"] if q["ok"]]
        wall = sum(r["wall"] for r in reps)
        tt = sorted(q["ttft"] for q in req if q["ttft"] is not None)
        tp = sorted(q["tpot"] for q in req if q["tpot"] is not None)
        ee = sorted(q["e2e"] for q in req)
        met = [q for q in req if q["ttft"] is not None and q["ttft"] <= a.slo_ttft
               and (q["tpot"] is None or q["tpot"] <= a.slo_tpot)]
        P = lambda v, x: v[min(len(v) - 1, int(round(x * (len(v) - 1))))] if v else float("nan")
        n_all = sum(len(r["requests"]) for r in reps)
        print(f"{arm:7s} {rate:5.2f} | {P(tt,.5):.3f} {P(tt,.99):.3f} | {1000*P(tp,.5):.1f} "
              f"{1000*P(tp,.99):.1f} | {P(ee,.5):.2f} {P(ee,.99):.2f} | {len(met)/wall:.3f} | "
              f"{100*len(met)/max(1,n_all):.1f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["w3", "w4", "w6", "w7", "w8"])
    p.add_argument("path")
    p.add_argument("--tag", default="hedge")
    p.add_argument("--baseline", default="eagle3")
    p.add_argument("--slo-ttft", type=float, default=2.0)
    p.add_argument("--slo-tpot", type=float, default=0.05)
    a = p.parse_args()
    globals()[a.what](load(a.path), a)


if __name__ == "__main__":
    main()
