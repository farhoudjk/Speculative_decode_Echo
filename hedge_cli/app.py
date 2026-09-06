import argparse
import importlib.util
import os
import sys
import time

from . import registry
from . import prompts
from . import calibration
from . import calibrate_run
from . import runner

PROMPTS_DIR = os.path.join(registry.REPO_ROOT, "prompts")


def check_sglang_available():
    if importlib.util.find_spec("sglang") is not None:
        return True
    print(f"sglang is not installed for this Python interpreter:\n  {sys.executable}\n"
          f"Install it with 'pip install -r requirements.txt' using this same interpreter, "
          f"or re-run this CLI with the interpreter that has sglang installed.")
    return False


def find_uncalibrated_models(models, methods):
    if not (set(methods) & registry.REQUIRES_CALIBRATION):
        return []
    missing = []
    for m in models:
        if not calibration.has_calibration(m):
            missing.append(m)
    return missing


def handle_calibration_gate(missing_models, dry_run=False):
    if not missing_models:
        return True
    print("\nThe following models have no entropy calibration on record:")
    for m in missing_models:
        print(f"  - {registry.MODELS[m].display_name}")
    print(
        "\nHEDGE and its ablations key their behavior off entropy_gate_h_cutoff and "
        "entropy_v6_h_ref, which are throughput/entropy break-even points measured on "
        "the actual GPU running the model -- not universal constants. Running these "
        "methods on an uncalibrated model uses a fabricated default, which is refused."
    )
    if not prompts.confirm("Run calibration now for these models?"):
        return False
    for m in missing_models:
        print(f"\nCalibrating {registry.MODELS[m].display_name} ...")
        calibrate_run.run_calibration_sync(m, PROMPTS_DIR, dry_run=dry_run, progress=print)
    return True


def print_confirmation_summary(models, datasets, methods, budget_depth, batch_sizes, groups_passes):
    n_runs = len(models) * len(datasets) * len(methods) * len(batch_sizes)
    print("\n" + "=" * 60)
    print("Run summary")
    print("=" * 60)
    print(f"Models:      {', '.join(registry.MODELS[m].display_name for m in models)}")
    print(f"Datasets:    {', '.join(registry.DATASET_DISPLAY[d] for d in datasets)}")
    print(f"Methods:     {', '.join(registry.METHOD_DISPLAY[m] for m in methods)}")
    print(f"Budget depth: {budget_depth}")
    print(f"Batch sizes: {', '.join(str(b) for b in batch_sizes)}")
    if groups_passes:
        print(f"Groups x passes: {groups_passes[0]} x {groups_passes[1]} (override)")
    else:
        print("Groups x passes: project defaults per batch size")
    if "adaedl" in methods:
        print("\nNote: AdaEDL always runs with speculative-num-steps=8 regardless of the "
              "budget depth chosen above, and requires its own server launch "
              "(speculative-eagle-topk=1), separate from the other methods.")
    print(f"\nTotal (model x dataset x method x batch_size) cells: {n_runs}")
    print("=" * 60)


def run_interactive(dry_run=False):
    models = prompts.select_models()
    datasets = prompts.select_datasets()
    methods = prompts.select_methods()
    budget_depth = prompts.select_budget_depth()
    batch_sizes = prompts.select_batch_sizes()
    groups_passes = prompts.select_groups_passes(batch_sizes)

    missing = find_uncalibrated_models(models, methods)
    if missing:
        ok = handle_calibration_gate(missing, dry_run=dry_run)
        if not ok:
            print("Aborting: calibration is required before running these methods on these models.")
            return

    print_confirmation_summary(models, datasets, methods, budget_depth, batch_sizes, groups_passes)
    if not prompts.confirm("Proceed?"):
        print("Aborted.")
        return

    cells = runner.build_run_matrix(models, datasets, methods, budget_depth, batch_sizes,
                                     groups_passes_override=groups_passes)
    results = runner.run_all(cells, PROMPTS_DIR, dry_run=dry_run)
    rows = runner.summarize_results(results)
    runner.print_results_table(rows)

    out_dir = registry.RESULTS_DIR
    out_path = os.path.join(out_dir, f"run_{int(time.time())}.csv")
    if not dry_run:
        runner.save_results_csv(rows, out_path)
        print(f"\nSaved results to {out_path}")


def main():
    parser = argparse.ArgumentParser(
        prog="hedge-cli",
        description="Interactive CLI for running HEDGE and baseline speculative-decoding "
                     "methods (EAGLE3, Echo, AdaEDL, and HEDGE ablations) across models, "
                     "datasets, and batch sizes.",
    )
    parser.add_argument("--dry-run", action="store_true",
                         help="build configs and print commands without launching a server "
                              "or making network calls")
    parser.add_argument("--calibrate", metavar="MODEL",
                         help="run the calibration flow for a single model key and exit "
                              f"(choices: {', '.join(registry.MODEL_ORDER)})")
    args = parser.parse_args()

    if not args.dry_run and not check_sglang_available():
        sys.exit(1)

    if args.calibrate:
        if args.calibrate not in registry.MODELS:
            parser.error(f"unknown model key {args.calibrate!r}, choose from {list(registry.MODELS)}")
        calibrate_run.run_calibration_sync(args.calibrate, PROMPTS_DIR, dry_run=args.dry_run, progress=print)
        return

    run_interactive(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
