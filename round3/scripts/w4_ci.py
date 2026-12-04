"""95% CIs for W4 SLO attainment (same 'met' rule as analyze_round3.w4; failed requests count as not met)."""
import json, math, random, sys, collections
TT, TP = 2.0, 0.05
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
agg = collections.defaultdict(list)
for r in rows: agg[(r["arm"], r["rate"])].append(r)
def met(q): return q["ok"] and q["ttft"] is not None and q["ttft"] <= TT and (q["tpot"] is None or q["tpot"] <= TP)
def wilson(k, n, z=1.959964):
    p = k/n; d = 1+z*z/n; c = (p+z*z/(2*n))/d; h = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return 100*max(0,c-h), 100*min(1,c+h)
def block_boot(reps, B, nb=10000, seed=0):
    rng = random.Random(seed); blocks = []
    for r in reps:
        m = [met(q) for q in r["requests"]]
        blocks.append([m[i:i+B] for i in range(0, len(m), B)])
    out = []
    for _ in range(nb):
        k = n = 0
        for bl in blocks:          # resample blocks within each rep
            for _ in bl:
                b = bl[rng.randrange(len(bl))]; k += sum(b); n += len(b)
        out.append(100*k/n)
    out.sort(); return out[int(.025*nb)], out[int(.975*nb)-1]
print("arm     rate  reps  n    met%   per-rep %          Wilson 95%       block-boot 95% (B=40)  [B=20 | B=100]")
for (arm, rate), reps in sorted(agg.items()):
    allq = [q for r in reps for q in r["requests"]]; k = sum(map(met, allq)); n = len(allq)
    per = " ".join(f"{100*sum(map(met,r['requests']))/len(r['requests']):5.1f}" for r in reps)
    w = wilson(k, n); b = block_boot(reps, 40); b20 = block_boot(reps, 20); b100 = block_boot(reps, 100)
    print(f"{arm:7s} {rate:4.2f}  {len(reps)}   {n:4d} {100*k/n:5.1f}  [{per:12s}]  [{w[0]:5.1f}, {w[1]:5.1f}]   [{b[0]:5.1f}, {b[1]:5.1f}]   [{b20[0]:.1f}, {b20[1]:.1f} | {b100[0]:.1f}, {b100[1]:.1f}]")

def boot_samples(reps, B=40, nb=10000, seed=1):
    rng = random.Random(seed); blocks = []
    for r in reps:
        m = [met(q) for q in r["requests"]]; blocks.append([m[i:i+B] for i in range(0, len(m), B)])
    out = []
    for _ in range(nb):
        k = n = 0
        for bl in blocks:
            for _ in bl:
                b = bl[rng.randrange(len(bl))]; k += sum(b); n += len(b)
        out.append(100*k/n)
    return out
print("\nHEDGE minus other arm, percentage points, block bootstrap B=40 (independent resampling of the two arms)")
for other in ("eagle3", "echo"):
    for (arm, rate) in sorted(agg):
        if arm != "hedge" or (other, rate) not in agg: continue
        h = boot_samples(agg[("hedge", rate)], seed=1); o = boot_samples(agg[(other, rate)], seed=2)
        d = sorted(a-b for a, b in zip(h, o)); nb = len(d)
        p = 2*min(sum(x <= 0 for x in d), sum(x >= 0 for x in d))/nb
        print(f"hedge-{other:6s} {rate:4.2f}: {sum(d)/nb:+5.1f} pp  [{d[int(.025*nb)]:+5.1f}, {d[int(.975*nb)-1]:+5.1f}]  boot p~{min(1,p):.3f}")
