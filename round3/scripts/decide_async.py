"""decide_async.py <closed.jsonl> <H*>  -> prints JSON {use_async, ratio_async_over_sync, ...}
Rule (fixed in advance): use the new gate iff the paired geo-mean of
hedge_async_H<h>/hedge_H<h> throughput over all groups is > 1."""
import json, math, statistics as st, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
h = sys.argv[2]
by = {(r["dataset"], r["group"], r["tag"]): r["throughput"] for r in rows}
def geo(a, b):
    lr = [math.log(v / by[(d, g, b)]) for (d, g, t), v in by.items() if t == a and (d, g, b) in by]
    return (math.exp(st.mean(lr)), len(lr)) if lr else (None, 0)
ra, n = geo(f"hedge_async_H{h}", f"hedge_H{h}")
out = dict(h=float(h), groups=n, ratio_async_over_sync=ra,
           sync_over_eagle3=geo(f"hedge_H{h}", "eagle3")[0],
           async_over_eagle3=geo(f"hedge_async_H{h}", "eagle3")[0],
           use_async=bool(ra is not None and ra > 1.0))
print(json.dumps(out))
