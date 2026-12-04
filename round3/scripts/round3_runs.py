#!/usr/bin/env python3
"""Round-3 review experiments for HEDGE (W3, W4, W6, W7, W8).

Copy this file into the root of the Speculative_decode_Echo checkout (branch
Final_v2), next to cli.py, and run it from there. It reuses hedge_cli's
server-launch and control-file code but, unlike the interactive CLI:
  * saves every pass of every group as one raw JSON line (needed for CIs),
  * lets every arm use the same draft pool (budget_depth = server depth;
    the CLI hard-codes 8 for EAGLE3/ECHO),
  * uses an unlimited HTTP connector (the CLI caps in-flight requests at 64),
  * turns the per-step logger OFF for throughput runs (it calls
    torch.cuda.synchronize) and ON only for the W7 step-time runs,
  * adds an open-loop (Poisson) client that measures TTFT / TPOT.

Subcommands
  closed   closed-loop groups of n requests (W3 sweep, W6 repeats, W8 2x2)
  steplog  same, with the step logger on, and saves the step rows (W7)
  openloop Poisson arrivals with streaming, TTFT/TPOT per request (W4)

Every run appends to <out>/<subcommand>.jsonl; analyze_round3.py reads them.
Use --dry-run first: it prints the server commands and control files only.
"""
import argparse
import asyncio
import json
import os
import random
import statistics
import sys
import time

from hedge_cli import registry, gate_config, server, measure, calibration

ARMS = ["eagle3", "echo", "hedge", "hedge_noecho", "hedge_nohyst",
        "hedge_exitent", "latch", "nospec"]


# ----------------------------------------------------------------- control
def control_for(arm, model, depth, K=None, sigma=None, echo_pool=None):
    """Gate control file for one arm. All arms use budget_depth = depth
    unless echo_pool is given (paper's ECHO/EAGLE3 arms used 8)."""
    pool = depth if echo_pool is None else echo_pool
    base = dict(registry.BASE_GATE_CONFIG)
    if arm == "eagle3":
        return {**base, "mode": "uniform", "budget_depth": pool}
    if arm == "echo":
        return {**base, "mode": "echo_full", "budget_depth": pool}
    if arm in ("hedge", "hedge_noecho", "latch"):
        cfg = gate_config.build_control_config("hedge", model, depth)
        if K is not None:
            cfg["entropy_gate_v5_exit_window"] = int(K)
        if sigma is not None:
            cfg["entropy_gate_v5_exit_saturation"] = float(sigma)
        if arm == "latch":                      # never promotes
            cfg["entropy_gate_v5_exit_saturation"] = 1.01
        if arm == "hedge_noecho":               # no ECHO row pruning
            cfg["tau"] = ""
        return cfg
    if arm == "hedge_nohyst":
        return gate_config.build_control_config("hedge_no_hyst", model, depth)
    if arm == "hedge_exitent":
        return gate_config.build_control_config("hedge_exit_ent", model, depth)
    raise ValueError(arm)


def set_steplog(on):
    s = registry.STEP_TIME_LOG_SENTINEL
    if on:
        measure.enable_step_log_sentinel()
    elif os.path.exists(s):
        os.remove(s)


# ------------------------------------------------------------------ server
def launch(model, depth, max_n, tp, nospec=False, dry=False):
    cmd, env = server.build_launch_command(model, "eagle3", depth, max_n)
    if nospec:  # drop every --speculative-* flag and its value
        out, skip = [], False
        for a in cmd:
            if skip:
                skip = False
                continue
            if a.startswith("--speculative"):
                skip = True
                continue
            out.append(a)
        cmd = out
    if tp > 1:
        cmd += ["--tp-size", str(tp)]
    print("SERVER:", " ".join(cmd), flush=True)
    if dry:
        return None
    import subprocess
    os.makedirs(registry.SGLANG_WORK_DIR, exist_ok=True)
    log = open(os.path.join(registry.SGLANG_WORK_DIR, "server_round3.log"), "w")
    p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                         preexec_fn=os.setsid)
    h = server.ServerHandle(p, None, model, "eagle3", depth, max_n,
                            log_path=log.name)
    if not server.wait_for_health(handle=h):
        print(h.log_tail(), file=sys.stderr)
        server.shutdown_server(h)
        sys.exit("server failed to start")
    return h


def write_control(cfg, dry):
    print("CONTROL:", json.dumps(cfg), flush=True)
    if not dry:
        measure.write_control_file(cfg)
        time.sleep(2.0)  # gate hot-reloads on mtime


# -------------------------------------------------------------- closed loop
def session(limit=0):
    import aiohttp
    return aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=limit, force_close=True),
        timeout=aiohttp.ClientTimeout(total=7200))


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))] if v else None


async def closed_pass(s, prompts, mnt, temp, steplog_path=None):
    await measure.flush_cache(s, registry.SERVER_URL)
    start = measure._line_count(steplog_path) if steplog_path else 0
    t0 = time.monotonic()
    res = await asyncio.gather(*[measure.one_request(s, registry.SERVER_URL, p, mnt, temp)
                                 for p in prompts], return_exceptions=True)
    wall = time.monotonic() - t0
    ok = [r for r in res if not isinstance(r, Exception)]
    e2e = [r["e2e"] if r["e2e"] is not None else r["wall"] for r in ok]
    ntok = sum(r["ntok"] for r in ok)
    ver = sum(r["verify"] for r in ok)
    out = {"wall": wall, "fail": len(res) - len(ok), "ntok": ntok,
           "throughput": ntok / wall if wall else None,
           "mat": ntok / ver if ver else None,
           "e2e_p50": pct(e2e, .5), "e2e_p95": pct(e2e, .95), "e2e_p99": pct(e2e, .99)}
    if steplog_path:
        steps = measure._read_lines_from(steplog_path, start)
        out["steps"] = [{k: st.get(k) for k in ("spec_steps", "batch_size", "h_mean",
                         "elapsed_s", "draft_elapsed_s", "verify_elapsed_s",
                         "mean_accept_len", "shrunk")} for st in steps]
    return out


async def run_cells(a, cells, out_path, steplog):
    """cells: list of (dataset, n, arm, cfg, tag). One server already up."""
    async with session() as s:
        for ds, n, arm, cfg, tag in cells:
            write_control(cfg, a.dry_run)
            if a.dry_run:
                continue
            set_steplog(steplog)
            pool = measure.load_prompts(ds, a.prompts_dir)
            groups = measure.make_groups(pool, a.groups, n, seed=a.seed)
            groups = [g for g in groups if len(g) == n]
            mnt = a.max_new_tokens or registry.default_max_new_tokens(n)
            for gi, idxs in enumerate(groups):
                prompts = [pool[i] for i in idxs]
                set_steplog(False)  # warm-up without logging
                await measure.flush_cache(s, registry.SERVER_URL)
                await asyncio.gather(*[measure.one_request(s, registry.SERVER_URL, p,
                                       min(24, mnt), a.temperature) for p in prompts],
                                     return_exceptions=True)
                set_steplog(steplog)
                for pi in range(a.passes):
                    r = await closed_pass(s, prompts, mnt, a.temperature,
                                          registry.STEP_TIME_LOG_PATH if steplog else None)
                    row = {"model": a.model, "dataset": ds, "n": n, "arm": arm,
                           "tag": tag, "depth": a.cur_depth, "temperature": a.temperature,
                           "group": gi, "pass": pi, "max_new_tokens": mnt,
                           "control": cfg, **r}
                    with open(out_path, "a") as f:
                        f.write(json.dumps(row) + "\n")
                    print(f"{ds} n={n} {tag} g{gi} p{pi}: "
                          f"{r['throughput']:.1f} tok/s MAT {r['mat'] or 0:.2f}", flush=True)
    set_steplog(False)


def expand_arms(a, depth):
    out = []
    for arm in a.arms:
        if arm == "hedge" and (a.K or a.sigma):
            for K in (a.K or [None]):
                for sg in (a.sigma or [None]):
                    cfg = control_for(arm, a.model, depth, K, sg, a.echo_pool)
                    out.append((arm, cfg, f"hedge_K{cfg['entropy_gate_v5_exit_window']}"
                                          f"_s{cfg['entropy_gate_v5_exit_saturation']}"))
        else:
            out.append((arm, control_for(arm, a.model, depth, echo_pool=a.echo_pool), arm))
    return out


def cmd_closed(a, steplog=False):
    if calibration.get_model_calibration(a.model) is None and any(x.startswith("hedge") or x == "latch" for x in a.arms):
        sys.exit(f"no calibration for {a.model}: run `python cli.py --calibrate {a.model}` first")
    os.makedirs(a.out, exist_ok=True)
    out_path = os.path.join(a.out, ("steplog" if steplog else "closed") + ".jsonl")
    for depth in a.depths:
        a.cur_depth = depth
        h = launch(a.model, depth, max(a.n), a.tp, dry=a.dry_run)
        try:
            cells = [(ds, n, arm, cfg, tag) for n in a.n for ds in a.datasets
                     for arm, cfg, tag in expand_arms(a, depth)]
            asyncio.run(run_cells(a, cells, out_path, steplog))
        finally:
            if h is not None:
                server.shutdown_server(h)
                time.sleep(10)


# ---------------------------------------------------------------- open loop
async def stream_request(s, prompt, mnt, temp, t_sched):
    payload = {"text": prompt, "stream": True,
               "sampling_params": {"temperature": temp, "max_new_tokens": mnt}}
    t_send = time.monotonic()
    t_first, last, ntok = None, None, 0
    try:
        async with s.post(f"{registry.SERVER_URL}/generate", json=payload) as r:
            async for raw in r.content:
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                obj = json.loads(body)
                if t_first is None and obj.get("text"):
                    t_first = time.monotonic()
                last = obj
        t_end = time.monotonic()
        ntok = (last or {}).get("meta_info", {}).get("completion_tokens", 0)
        ok = True
    except Exception as e:  # noqa: BLE001
        t_end, ok = time.monotonic(), False
    ttft = (t_first - t_sched) if t_first else None
    tpot = ((t_end - t_first) / (ntok - 1)) if (t_first and ntok > 1) else None
    return {"ok": ok, "ttft": ttft, "tpot": tpot, "e2e": t_end - t_sched,
            "queue_client": t_send - t_sched, "ntok": ntok}


async def openloop_run(prompts, rate, mnt, temp, seed):
    rng = random.Random(seed)
    async with session() as s:
        await measure.flush_cache(s, registry.SERVER_URL)
        t0 = time.monotonic()
        tasks, t = [], 0.0
        for p in prompts:
            t += rng.expovariate(rate)
            delay = t0 + t - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            tasks.append(asyncio.create_task(stream_request(s, p, mnt, temp, t0 + t)))
        res = await asyncio.gather(*tasks)
        wall = time.monotonic() - t0
    return res, wall


def mixed_prompts(prompts_dir, k, seed):
    pool = []
    for ds in registry.DATASET_ORDER:
        pool += measure.load_prompts(ds, prompts_dir)
    random.Random(seed).shuffle(pool)
    return pool[:k]


def cmd_openloop(a):
    os.makedirs(a.out, exist_ok=True)
    out_path = os.path.join(a.out, "openloop.jsonl")
    prompts = mixed_prompts(a.prompts_dir, a.num_requests, a.seed)
    set_steplog(False)
    groups = [("nospec", True)] if "nospec" in a.arms else []
    spec_arms = [x for x in a.arms if x != "nospec"]
    if spec_arms:
        groups.append(("spec", False))
    for kind, nospec in groups:
        h = launch(a.model, a.depths[0], 256, a.tp, nospec=nospec, dry=a.dry_run)
        try:
            arms = ["nospec"] if nospec else spec_arms
            for arm in arms:
                if not nospec:
                    write_control(control_for(arm, a.model, a.depths[0], echo_pool=a.echo_pool), a.dry_run)
                for rate in a.rates:
                    for rep in range(a.reps):
                        if a.dry_run:
                            print(f"[dry] {arm} rate={rate} rep={rep}")
                            continue
                        res, wall = asyncio.run(openloop_run(prompts, rate, a.max_new_tokens or 256,
                                                             a.temperature, a.seed + rep))
                        row = {"model": a.model, "arm": arm, "rate": rate, "rep": rep,
                               "wall": wall, "depth": a.depths[0], "requests": res}
                        with open(out_path, "a") as f:
                            f.write(json.dumps(row) + "\n")
                        tt = [r["ttft"] for r in res if r["ttft"] is not None]
                        tp = [r["tpot"] for r in res if r["tpot"] is not None]
                        print(f"{arm} rate={rate} rep={rep}: TTFT p50 {pct(tt,.5):.3f}s "
                              f"p99 {pct(tt,.99):.3f}s  TPOT p50 {1000*pct(tp,.5):.1f}ms "
                              f"p99 {1000*pct(tp,.99):.1f}ms", flush=True)
        finally:
            if h is not None:
                server.shutdown_server(h)
                time.sleep(10)


# --------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["closed", "steplog", "openloop"])
    p.add_argument("--model", required=True, choices=list(registry.MODELS))
    p.add_argument("--datasets", nargs="+", default=registry.DATASET_ORDER)
    p.add_argument("--arms", nargs="+", default=["eagle3", "hedge"], choices=ARMS)
    p.add_argument("--depths", nargs="+", type=int, required=True,
                   help="server draft depth(s); one server per depth")
    p.add_argument("--n", nargs="+", type=int, default=[1])
    p.add_argument("--groups", type=int, default=10)
    p.add_argument("--passes", type=int, default=3)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--K", nargs="+", type=int, default=None)
    p.add_argument("--sigma", nargs="+", type=float, default=None)
    p.add_argument("--echo-pool", type=int, default=None,
                   help="set 8 to reproduce the paper's EAGLE3/ECHO pool")
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--rates", nargs="+", type=float, default=[0.5, 1, 2, 4])
    p.add_argument("--num-requests", type=int, default=600)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--prompts-dir", default=os.path.join(registry.REPO_ROOT, "prompts"))
    p.add_argument("--out", default=os.path.join(registry.REPO_ROOT, "results_round3"))
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    a.cur_depth = a.depths[0]
    if a.cmd == "openloop":
        cmd_openloop(a)
    else:
        cmd_closed(a, steplog=(a.cmd == "steplog"))


if __name__ == "__main__":
    main()
