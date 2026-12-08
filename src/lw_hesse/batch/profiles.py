"""Optional dimension profiles derived from observed records."""

import json
from pathlib import Path


def observed_profiles():
    path = Path(__file__).with_name("observed_profiles.json")
    if not path.exists():
        raise FileNotFoundError(f"Observed profiles are not installed: {path}")
    with path.open(encoding="utf-8") as stream:
        profiles = json.load(stream)
    for name, variants in profiles.items():
        for variant, dimensions in variants.items():
            if (
                variant not in ("no", "sure", "huge")
                or len(dimensions) < 2
                or any(
                    not isinstance(d, int) or isinstance(d, bool) or d < 1
                    for d in dimensions
                )
            ):
                raise ValueError(f"Invalid observed profile: {name} / {variant}")
    return profiles
