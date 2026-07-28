from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    validate_config(data)
    return data


def save_config(data: dict[str, Any], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False, allow_unicode=True)


def validate_config(data: dict[str, Any]) -> None:
    required = ["base_stations", "clients", "mobility_patterns", "settings", "slices"]
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"Missing required config sections: {missing}")
    slice_keys = set(data["slices"].keys())
    if not slice_keys:
        raise ValueError("At least one slice is required")
    for idx, bs in enumerate(data["base_stations"]):
        ratios = bs.get("ratios", {})
        if set(ratios.keys()) != slice_keys:
            raise ValueError(f"Base station {idx} ratios must match slice keys")
        total = sum(float(v) for v in ratios.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Base station {idx} ratios must sum to 1.0, got {total}")
    weights = [float(info.get("client_weight", 0)) for info in data["slices"].values()]
    if sum(weights) <= 0:
        raise ValueError("Slice client weights must have a positive sum")
