import asyncio
import json
import os
import random
import statistics
import time

from . import registry


def write_control_file(cfg, path=None):
    path = path or registry.BUDGET_CONTROL_FILE
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cfg, f)
    os.replace(tmp, path)


def make_groups(all_prompts, num_groups, group_size, seed=101):
    rng = random.Random(seed)
    pool = list(range(len(all_prompts)))
    rng.shuffle(pool)
    return [sorted(pool[i * group_size:(i + 1) * group_size]) for i in range(num_groups)]


def load_prompts(dataset_key, prompts_dir):
    fname = registry.DATASETS[dataset_key]
    with open(os.path.join(prompts_dir, fname)) as f:
        return json.load(f)


def new_connector():
    import aiohttp
    return aiohttp.TCPConnector(limit=64, force_close=True)


async def flush_cache(session, base_url):
    async with session.post(f"{base_url}/flush_cache") as r:
        await r.text()
    await asyncio.sleep(1.0)


async def one_request(session, base_url, prompt, max_new_tokens, temperature=0):
    t0 = time.monotonic()
    payload = {
        "text": prompt,
        "sampling_params": {"temperature": temperature, "max_new_tokens": max_new_tokens},
    }
    async with session.post(f"{base_url}/generate", json=payload) as r:
        obj = await r.json()
    wall = time.monotonic() - t0
    meta = obj.get("meta_info", {})
    return {
        "wall": wall,
        "e2e": meta.get("e2e_latency"),
        "ntok": meta.get("completion_tokens", 0),
        "verify": meta.get("spec_verify_ct", 0),
    }


def _line_count(path):
    if not os.path.exists(path):
        return 0
    with open(path) as f:
        return sum(1 for _ in f)


def _read_lines_from(path, start_line):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        lines = f.readlines()[start_line:]
    out = []
    for line in lines:
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


async def run_pass(session, base_url, prompts, max_new_tokens, temperature=0,
                    step_log_path=None):
    await flush_cache(session, base_url)
    start_line = _line_count(step_log_path) if step_log_path else 0

    t0 = time.monotonic()
    results = await asyncio.gather(
        *[one_request(session, base_url, p, max_new_tokens, temperature) for p in prompts],
        return_exceptions=True,
    )
    wall = time.monotonic() - t0

    steps = _read_lines_from(step_log_path, start_line) if step_log_path else []

    ok = [r for r in results if not isinstance(r, Exception)]
    fail = len(results) - len(ok)
    if not ok:
        return {"error": "all requests failed", "fail": fail}

    total_tokens = sum(r["ntok"] for r in ok)
    total_verify = sum(r["verify"] for r in ok)
    e2e_vals = [r["e2e"] for r in ok if r["e2e"] is not None]
    h_vals = [s["h_mean"] for s in steps if s.get("h_mean") is not None]

    return {
        "fail": fail,
        "throughput": total_tokens / wall if wall > 0 else None,
        "mat": (total_tokens / total_verify) if total_verify else None,
        "e2e_p50": statistics.median(e2e_vals) if e2e_vals else None,
        "h_mean_avg": statistics.mean(h_vals) if h_vals else None,
        "n_steps_logged": len(steps),
    }


async def measure_cell(session, base_url, prompts, max_new_tokens, num_passes,
                        temperature=0, step_log_path=None, warmup_tokens=24):
    await flush_cache(session, base_url)
    warmup_mt = min(warmup_tokens, max_new_tokens)
    await asyncio.gather(
        *[one_request(session, base_url, p, warmup_mt, temperature) for p in prompts],
        return_exceptions=True,
    )
    await flush_cache(session, base_url)

    passes = []
    for _ in range(num_passes):
        r = await run_pass(session, base_url, prompts, max_new_tokens, temperature, step_log_path)
        if "error" in r:
            return r
        passes.append(r)

    def med(key):
        vals = [p[key] for p in passes if p.get(key) is not None]
        return statistics.median(vals) if vals else None

    return {
        "fail": sum(p["fail"] for p in passes),
        "throughput": med("throughput"),
        "mat": med("mat"),
        "e2e_p50": med("e2e_p50"),
        "h_mean_avg": med("h_mean_avg"),
        "n_steps_logged": sum(p["n_steps_logged"] for p in passes),
    }


async def run_measurement(base_url, prompts_by_group, max_new_tokens, num_passes,
                           temperature=0, step_log_path=None, retries=3, retry_delay_s=5.0):
    import aiohttp
    connector = new_connector()
    all_results = []
    async with aiohttp.ClientSession(connector=connector,
                                      timeout=aiohttp.ClientTimeout(total=3600)) as session:
        for group_idx, prompts in enumerate(prompts_by_group):
            result = None
            for attempt in range(retries):
                try:
                    result = await measure_cell(
                        session, base_url, prompts, max_new_tokens, num_passes,
                        temperature=temperature, step_log_path=step_log_path,
                    )
                    break
                except aiohttp.ClientConnectionError:
                    await asyncio.sleep(retry_delay_s)
            if result is None:
                result = {"error": "server disconnected after retries"}
            result["group_index"] = group_idx
            all_results.append(result)
    return all_results


def enable_step_log_sentinel():
    os.makedirs(os.path.dirname(registry.STEP_TIME_LOG_SENTINEL), exist_ok=True)
    open(registry.STEP_TIME_LOG_SENTINEL, "a").close()
