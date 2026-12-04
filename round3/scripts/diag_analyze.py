"""Diagnose HEDGE behaviour from results_diag/steplog.jsonl (Llama, D=10, n=1)."""
import collections
import json
import math
import statistics as st
import sys

H_STAR = 1.35
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
by = {(r["dataset"], r["group"], r["tag"]): r for r in rows}


def episodes(flags):
    """lengths of consecutive shrunk runs"""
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


print("PER GROUP  (E3 = EAGLE3, H = HEDGE; tok/s from this logged run)")
print("ds        g | E3 tok/s  H tok/s  ratio | E3 steps: H>H* % | H steps shrunk% entries  ep-len med/mean | "
      "acc/step E3  H-full  H-shrunk | ms/step E3  H-full H-shrunk")
summ = collections.defaultdict(list)
all_e3_h, all_h_full_acc_pre = [], []
for (ds, g, tag), r in sorted(by.items()):
    if tag != "hedge" or (ds, g, "eagle3") not in by:
        continue
    e = by[(ds, g, "eagle3")]
    es = [s for s in e["steps"] if s.get("elapsed_s") is not None]
    hs = [s for s in r["steps"] if s.get("elapsed_s") is not None]
    e_h = [s["h_mean"] for s in es if s.get("h_mean") is not None]
    all_e3_h += e_h
    flags = [bool(s.get("shrunk")) for s in hs]
    eps = episodes(flags)
    full = [s for s in hs if not s.get("shrunk")]
    shr = [s for s in hs if s.get("shrunk")]
    m = lambda v, k: st.mean(x[k] for x in v if x.get(k) is not None) if v else float("nan")
    ratio = r["throughput"] / e["throughput"]
    e3_above = 100 * sum(h > H_STAR for h in e_h) / len(e_h) if e_h else float("nan")
    line = (f"{ds:9s} {g} | {e['throughput']:7.1f} {r['throughput']:7.1f} {ratio:6.3f} | "
            f"{e3_above:5.1f} | {len(hs):4d} {100*len(shr)/max(1,len(hs)):5.1f} {len(eps):4d} "
            f"{(st.median(eps) if eps else 0):5.1f}/{(st.mean(eps) if eps else 0):5.1f} | "
            f"{m(es,'mean_accept_len'):5.2f} {m(full,'mean_accept_len'):5.2f} {m(shr,'mean_accept_len'):5.2f} | "
            f"{1000*m(es,'elapsed_s'):5.1f} {1000*m(full,'elapsed_s'):5.1f} {1000*m(shr,'elapsed_s'):5.1f}")
    print(line)
    cls = "easy(E3>150)" if e["throughput"] > 150 else ("hard(E3<110)" if e["throughput"] < 110 else "mid")
    summ[cls].append(dict(ratio=ratio, shr=len(shr) / max(1, len(hs)), entries=len(eps), steps=len(hs),
                          eps=eps, acc_e3=m(es, "mean_accept_len"), acc_shr=m(shr, "mean_accept_len"),
                          e3_above=e3_above))
    # accept length of the full step right before each entry, and of the eagle3 run overall
    for i in range(1, len(hs)):
        if hs[i].get("shrunk") and not hs[i - 1].get("shrunk"):
            if hs[i - 1].get("mean_accept_len") is not None:
                all_h_full_acc_pre.append(hs[i - 1]["mean_accept_len"])

print("\nBY DIFFICULTY CLASS")
for cls, v in sorted(summ.items()):
    eps = [x for d in v for x in d["eps"]]
    print(f"{cls:13s} groups={len(v):2d} geo-ratio={math.exp(st.mean(math.log(d['ratio']) for d in v)):.3f} "
          f"shrunk%={100*st.mean(d['shr'] for d in v):.1f} entries/100steps="
          f"{100*sum(d['entries'] for d in v)/sum(d['steps'] for d in v):.1f} "
          f"episode len med={st.median(eps) if eps else 0} mean={st.mean(eps) if eps else 0:.1f} "
          f"E3 steps with H>H*={st.mean(d['e3_above'] for d in v):.1f}% "
          f"acc/step E3={st.mean(d['acc_e3'] for d in v):.2f} H-shrunk={st.mean(d['acc_shr'] for d in v if not math.isnan(d['acc_shr'])):.2f}")

if all_e3_h:
    q = sorted(all_e3_h)
    print(f"\nEAGLE3 per-step entropy (n=1 -> single row): mean {st.mean(q):.3f} sd {st.pstdev(q):.3f} "
          f"p10 {q[len(q)//10]:.3f} p50 {q[len(q)//2]:.3f} p90 {q[9*len(q)//10]:.3f}; "
          f"steps above H*={H_STAR}: {100*sum(h>H_STAR for h in q)/len(q):.1f}%")
if all_h_full_acc_pre:
    print(f"HEDGE: accept length of the full-tree step just before each entry: mean "
          f"{st.mean(all_h_full_acc_pre):.2f}, median {st.median(all_h_full_acc_pre)}, "
          f">=6 tokens in {100*sum(a>=6 for a in all_h_full_acc_pre)/len(all_h_full_acc_pre):.0f}% of entries")
