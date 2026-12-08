"""Validate a batch selection without preparing datasets."""

VARIANTS = ("no", "sure", "huge")


def select_jobs(config, datasets, variants):
    names = {name: kind for kind, group in config.items() for name in group}
    if not datasets or not variants:
        raise ValueError("Select at least one dataset and variant")
    if "all" in datasets:
        if len(datasets) != 1:
            raise ValueError("all cannot be combined with other datasets")
        datasets = list(names)
    if "all" in variants:
        if len(variants) != 1:
            raise ValueError("all cannot be combined with other variants")
        variants = VARIANTS
    unknown = [x for x in datasets if x not in names]
    bad_variants = [x for x in variants if x not in VARIANTS]
    if unknown or bad_variants:
        raise ValueError(f"Unknown datasets {unknown} or variants {bad_variants}")
    return [
        (names[name], name, variant)
        for name in dict.fromkeys(datasets)
        for variant in dict.fromkeys(variants)
    ]
