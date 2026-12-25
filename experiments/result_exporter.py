"""Structured artifacts shared by training scripts, comparisons and the web UI."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Dict, Iterable, Optional


def _json_safe(value):
    """Convert scientific-Python values and non-finite metrics to strict JSON."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (ValueError, TypeError):
            pass
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class ExperimentArtifacts:
    def __init__(self, run_dir: str, resolved_config: Optional[Dict] = None):
        self.run_dir = Path(run_dir).resolve()
        self.checkpoints_dir = self.run_dir / "checkpoints"
        self.predictions_dir = self.run_dir / "predictions"
        self.figures_dir = self.run_dir / "figures"
        for directory in (self.run_dir, self.checkpoints_dir, self.predictions_dir, self.figures_dir):
            directory.mkdir(parents=True, exist_ok=True)
        if resolved_config is not None:
            self.write_json("resolved_config.json", resolved_config)

    def write_json(self, name: str, value) -> Path:
        path = self.run_dir / name
        with path.open("w", encoding="utf-8") as file:
            json.dump(_json_safe(value), file, indent=2, ensure_ascii=False, allow_nan=False)
        return path

    def append_history(self, row: Dict) -> Path:
        path = self.run_dir / "history.jsonl"
        with path.open("a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(_json_safe(row), ensure_ascii=False, allow_nan=False) + "\n")
        return path

    def write_per_case_csv(self, rows: Iterable[Dict], name: str = "per_case_metrics.csv") -> Path:
        rows = list(rows)
        path = self.run_dir / name
        keys = []
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        with path.open("w", encoding="utf-8-sig", newline="") as file:
            if keys:
                writer = csv.DictWriter(file, fieldnames=keys)
                writer.writeheader()
                writer.writerows(rows)
        return path
