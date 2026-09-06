from . import registry


def _prompt_line(msg):
    return input(msg).strip()


def select_multi(label, options_ordered, display_map=None, allow_all=True):
    display_map = display_map or {k: k for k in options_ordered}
    print(f"\n{label}")
    for i, key in enumerate(options_ordered, 1):
        print(f"  {i}. {display_map[key]}")
    if allow_all:
        print(f"  a. all")
    raw = _prompt_line("Select (comma-separated numbers" + (", or 'a' for all): " if allow_all else "): "))
    if allow_all and raw.lower() in ("a", "all"):
        return list(options_ordered)
    chosen = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        idx = int(tok) - 1
        if 0 <= idx < len(options_ordered):
            chosen.append(options_ordered[idx])
    return chosen or list(options_ordered)


def select_models():
    return select_multi("Select model(s):", registry.MODEL_ORDER,
                         {k: registry.MODELS[k].display_name for k in registry.MODEL_ORDER})


def select_datasets():
    return select_multi("Select dataset(s):", registry.DATASET_ORDER, registry.DATASET_DISPLAY)


def select_methods():
    return select_multi("Select method(s):", registry.METHOD_ORDER, registry.METHOD_DISPLAY)


def select_budget_depth():
    while True:
        raw = _prompt_line("\nBudget depth (speculative-num-steps), 3-10 [default 8]: ") or "8"
        try:
            val = int(raw)
        except ValueError:
            print("enter an integer between 3 and 10")
            continue
        if 3 <= val <= 10:
            return val
        print("enter an integer between 3 and 10")


def select_batch_sizes():
    display = {b: str(b) for b in registry.BATCH_SIZES}
    return select_multi("Select batch size(s):", registry.BATCH_SIZES, display)


def select_groups_passes(batch_sizes):
    default_groups, default_passes = registry.default_groups_passes(batch_sizes[0]) if batch_sizes else (5, 3)
    raw_groups = _prompt_line(f"\nNumber of prompt groups [default {default_groups}]: ")
    raw_passes = _prompt_line(f"Number of passes per group [default {default_passes}]: ")
    groups = int(raw_groups) if raw_groups else None
    passes = int(raw_passes) if raw_passes else None
    if groups is None and passes is None:
        return None
    return (groups or default_groups, passes or default_passes)


def confirm(msg):
    raw = _prompt_line(f"{msg} [y/N]: ")
    return raw.lower() in ("y", "yes")
