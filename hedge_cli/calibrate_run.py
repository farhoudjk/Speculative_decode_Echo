import asyncio
import os
import statistics

from . import registry
from . import server
from . import measure
from . import calibration

CANDIDATE_H_CUTOFFS = [1.2, 1.3, 1.35, 1.4, 1.5, 1.6, 1.7]
CALIBRATION_DATASETS = ["humaneval", "gsm8k", "alpaca"]
CALIBRATION_BATCH_SIZE = 16
CALIBRATION_MAX_NEW_TOKENS = 64
CALIBRATION_NUM_GROUPS = 5


async def _collect_uniform_h_means(model_key, prompts_dir, dry_run=False):
    measure.enable_step_log_sentinel()
    if os.path.exists(registry.STEP_TIME_LOG_PATH):
        start_line = measure._line_count(registry.STEP_TIME_LOG_PATH)
    else:
        start_line = 0

    control = dict(registry.BASE_GATE_CONFIG)
    control.update({"mode": "uniform", "budget_depth": 8})
    measure.write_control_file(control)

    if dry_run:
        return [1.372, 1.4, 1.35, 1.38]

    all_prompts_by_dataset = {
        d: measure.load_prompts(d, prompts_dir) for d in CALIBRATION_DATASETS
    }
    groups_by_dataset = {
        d: measure.make_groups(prompts, CALIBRATION_NUM_GROUPS, CALIBRATION_BATCH_SIZE)
        for d, prompts in all_prompts_by_dataset.items()
    }

    connector = measure.new_connector()
    import aiohttp
    async with aiohttp.ClientSession(connector=connector,
                                      timeout=aiohttp.ClientTimeout(total=3600)) as session:
        for dataset, groups in groups_by_dataset.items():
            prompts_all = all_prompts_by_dataset[dataset]
            for idxs in groups:
                prompts = [prompts_all[i] for i in idxs]
                await measure.run_pass(
                    session, registry.SERVER_URL, prompts,
                    CALIBRATION_MAX_NEW_TOKENS, temperature=0,
                    step_log_path=registry.STEP_TIME_LOG_PATH,
                )

    steps = measure._read_lines_from(registry.STEP_TIME_LOG_PATH, start_line)
    h_values = [s["h_mean"] for s in steps if s.get("h_mean") is not None]
    return h_values


async def _throughput_for_cutoff(model_key, h_cutoff, prompts_dir, dry_run=False):
    control = dict(registry.BASE_GATE_CONFIG)
    control.update({
        "mode": "entropy_gate",
        "budget_depth": 8,
        "entropy_gate_h_cutoff": h_cutoff,
        "entropy_gate_bypass_enabled": True,
    })
    measure.write_control_file(control)

    if dry_run:
        return 100.0 + (1.35 - abs(h_cutoff - 1.35)) * 10

    prompts_all = measure.load_prompts("gsm8k", prompts_dir)
    groups = measure.make_groups(prompts_all, 3, CALIBRATION_BATCH_SIZE)

    import aiohttp
    connector = measure.new_connector()
    throughputs = []
    async with aiohttp.ClientSession(connector=connector,
                                      timeout=aiohttp.ClientTimeout(total=3600)) as session:
        for idxs in groups:
            prompts = [prompts_all[i] for i in idxs]
            r = await measure.run_pass(session, registry.SERVER_URL, prompts,
                                        CALIBRATION_MAX_NEW_TOKENS, temperature=0)
            if r.get("throughput") is not None:
                throughputs.append(r["throughput"])
    return statistics.median(throughputs) if throughputs else None


async def run_calibration(model_key, prompts_dir, dry_run=False, progress=print):
    model = registry.MODELS[model_key]
    progress(f"launching {model.display_name} in uniform (no-gate) mode for calibration")

    handle = None
    if not dry_run:
        handle, cmd, env = server.launch_server(model_key, "eagle3", budget_depth=8,
                                                  batch_size=CALIBRATION_BATCH_SIZE)
        healthy = server.wait_for_health()
        if not healthy:
            server.shutdown_server(handle)
            raise RuntimeError("server did not become healthy in time")
    else:
        cmd, env = server.build_launch_command(model_key, "eagle3", 8, CALIBRATION_BATCH_SIZE)[1:]

    try:
        progress("collecting h_mean distribution from uniform-mode traffic")
        h_values = await _collect_uniform_h_means(model_key, prompts_dir, dry_run=dry_run)
        h_ref = calibration.median_h_ref(h_values)
        if h_ref is None:
            h_ref = registry.V6_BY_MODEL_DEFAULT.get("qwen", {}).get("entropy_v6_h_ref", 1.372)

        progress(f"h_ref (median h_mean, n={len(h_values)}): {h_ref:.4f}")

        progress("sweeping entropy_gate_h_cutoff for spec-vs-no-spec throughput break-even")
        throughput_by_cutoff = {}
        for cutoff in CANDIDATE_H_CUTOFFS:
            t = await _throughput_for_cutoff(model_key, cutoff, prompts_dir, dry_run=dry_run)
            throughput_by_cutoff[cutoff] = t
            progress(f"  h_cutoff={cutoff:.2f}  throughput_median={t}")

        best_cutoff = calibration.break_even_h_cutoff(CANDIDATE_H_CUTOFFS, throughput_by_cutoff)
        if best_cutoff is None:
            best_cutoff = 1.35

        calibration.record_calibration(
            model_key,
            entropy_gate_h_cutoff=best_cutoff,
            entropy_v6_h_ref=h_ref,
            n_samples=len(h_values),
            notes="produced by the calibration flow; hardware-dependent, recalibrate after a GPU change",
        )
        progress(f"saved calibration: entropy_gate_h_cutoff={best_cutoff}, entropy_v6_h_ref={h_ref:.4f}")
        return {"entropy_gate_h_cutoff": best_cutoff, "entropy_v6_h_ref": h_ref}
    finally:
        if handle is not None:
            server.shutdown_server(handle)


def run_calibration_sync(model_key, prompts_dir, dry_run=False, progress=print):
    return asyncio.run(run_calibration(model_key, prompts_dir, dry_run=dry_run, progress=progress))
