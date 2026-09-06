import asyncio
import csv
import os
import time
from dataclasses import dataclass, field

from . import registry
from . import gate_config
from . import server
from . import measure


@dataclass
class RunCell:
    model_key: str
    dataset_key: str
    method: str
    budget_depth: int
    batch_size: int
    num_groups: int
    num_passes: int
    max_new_tokens: int


@dataclass
class RunResult:
    cell: RunCell
    group_results: list = field(default_factory=list)
    error: str = None


def build_run_matrix(models, datasets, methods, budget_depth, batch_sizes, groups_passes_override=None):
    cells = []
    for model_key in models:
        for method in methods:
            for batch_size in batch_sizes:
                if groups_passes_override is not None:
                    num_groups, num_passes = groups_passes_override
                else:
                    num_groups, num_passes = registry.default_groups_passes(batch_size)
                max_new_tokens = registry.default_max_new_tokens(batch_size)
                for dataset_key in datasets:
                    cells.append(RunCell(
                        model_key=model_key,
                        dataset_key=dataset_key,
                        method=method,
                        budget_depth=budget_depth,
                        batch_size=batch_size,
                        num_groups=num_groups,
                        num_passes=num_passes,
                        max_new_tokens=max_new_tokens,
                    ))
    return cells


def order_cells_for_server_reuse(cells):
    def key(cell):
        group_key = gate_config.server_group_key(cell.method, cell.budget_depth, cell.model_key, cell.batch_size)
        return group_key

    return sorted(cells, key=lambda c: (key(c), c.dataset_key))


def run_all(cells, prompts_dir, dry_run=False, progress=print):
    cells = order_cells_for_server_reuse(cells)
    results = []
    current_handle = None
    current_baseline_mem = None

    try:
        for cell in cells:
            control_cfg = gate_config.build_control_config(cell.method, cell.model_key, cell.budget_depth)

            needed = server.is_compatible(current_handle, cell.method, cell.budget_depth,
                                           cell.model_key, cell.batch_size)
            if not needed:
                if current_handle is not None:
                    progress(f"tearing down server for relaunch (model change or topk switch)")
                    if not dry_run:
                        server.shutdown_server(current_handle)
                        server.wait_for_gpu_memory_freed(current_baseline_mem or [])
                if not dry_run:
                    measure.write_control_file(control_cfg)
                    measure.enable_step_log_sentinel()
                progress(f"launching server: model={cell.model_key} method={cell.method} "
                         f"budget_depth={cell.budget_depth} batch_size={cell.batch_size}")
                current_baseline_mem = server.gpu_memory_used_mb() if not dry_run else []
                current_handle, cmd, env = server.launch_server(
                    cell.model_key, cell.method, cell.budget_depth, cell.batch_size, dry_run=dry_run,
                )
                progress("  " + " ".join(cmd))
                if not dry_run:
                    healthy = server.wait_for_health(handle=current_handle)
                    if not healthy:
                        tail = current_handle.log_tail()
                        progress(f"  server failed to start; log tail:\n{tail}")
                        results.append(RunResult(cell, error="server failed health check"))
                        current_handle = None
                        continue

            progress(f"  control: {control_cfg}")
            if not dry_run:
                measure.write_control_file(control_cfg)
                measure.enable_step_log_sentinel()

            if dry_run:
                results.append(RunResult(cell, group_results=[{"dry_run": True}]))
                continue

            prompts_all = measure.load_prompts(cell.dataset_key, prompts_dir)
            groups = measure.make_groups(prompts_all, cell.num_groups, cell.batch_size)
            prompts_by_group = [[prompts_all[i] for i in idxs] for idxs in groups]

            group_results = asyncio.run(measure.run_measurement(
                registry.SERVER_URL, prompts_by_group, cell.max_new_tokens, cell.num_passes,
                temperature=0, step_log_path=registry.STEP_TIME_LOG_PATH,
            ))
            results.append(RunResult(cell, group_results=group_results))
            progress(f"  done: {cell.model_key}/{cell.dataset_key}/{cell.method} "
                     f"n={cell.batch_size} -> {len(group_results)} groups")
    finally:
        if current_handle is not None and not dry_run:
            server.shutdown_server(current_handle)

    return results


def summarize_results(results):
    rows = []
    for r in results:
        if r.error:
            rows.append({
                "model": r.cell.model_key, "dataset": r.cell.dataset_key,
                "method": registry.METHOD_DISPLAY.get(r.cell.method, r.cell.method),
                "batch_size": r.cell.batch_size, "throughput": None, "mat": None,
                "e2e_p50_ms": None, "error": r.error,
            })
            continue
        throughputs = [g["throughput"] for g in r.group_results if g.get("throughput") is not None]
        mats = [g["mat"] for g in r.group_results if g.get("mat") is not None]
        e2e = [g["e2e_p50"] for g in r.group_results if g.get("e2e_p50") is not None]
        rows.append({
            "model": r.cell.model_key,
            "dataset": r.cell.dataset_key,
            "method": registry.METHOD_DISPLAY.get(r.cell.method, r.cell.method),
            "batch_size": r.cell.batch_size,
            "throughput": sum(throughputs) / len(throughputs) if throughputs else None,
            "mat": sum(mats) / len(mats) if mats else None,
            "e2e_p50_ms": (sum(e2e) / len(e2e) * 1000) if e2e else None,
            "error": None,
        })
    return rows


def save_results_csv(rows, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fieldnames = ["model", "dataset", "method", "batch_size", "throughput", "mat", "e2e_p50_ms", "error"]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def print_results_table(rows):
    header = f"{'model':<12} {'dataset':<14} {'method':<16} {'N':>5} {'tput':>10} {'MAT':>8} {'e2e_p50(ms)':>12}"
    print(header)
    print("-" * len(header))
    for row in rows:
        if row["error"]:
            print(f"{row['model']:<12} {row['dataset']:<14} {row['method']:<16} "
                  f"{row['batch_size']:>5} ERROR: {row['error']}")
            continue
        tput = f"{row['throughput']:.2f}" if row["throughput"] is not None else "n/a"
        mat = f"{row['mat']:.3f}" if row["mat"] is not None else "n/a"
        e2e = f"{row['e2e_p50_ms']:.1f}" if row["e2e_p50_ms"] is not None else "n/a"
        print(f"{row['model']:<12} {row['dataset']:<14} {row['method']:<16} "
              f"{row['batch_size']:>5} {tput:>10} {mat:>8} {e2e:>12}")
