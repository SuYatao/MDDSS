"""Read-only registry used by the CLI runner and the future web UI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from experiments.config_resolver import PROJECT_ROOT


class ExperimentRegistry:
    def __init__(self, config_dir: Optional[str] = None):
        self.config_dir = Path(config_dir) if config_dir else PROJECT_ROOT / "configs" / "experiments"

    def list_studies(self) -> List[Dict]:
        studies = []
        if not self.config_dir.is_dir():
            return studies
        for path in sorted(self.config_dir.glob("*.json")):
            with path.open("r", encoding="utf-8") as file:
                plan = json.load(file)
            studies.append(
                {
                    "study_name": plan.get("study_name", path.stem),
                    "title": plan.get("title", path.stem),
                    "stage": plan.get("stage", "unknown"),
                    "path": str(path.resolve()),
                    "seeds": plan.get("seeds", []),
                    "number_of_runs": len(plan.get("runs", [])),
                    "runs": [
                        {
                            "id": run.get("id"),
                            "name": run.get("name", run.get("id")),
                            "implementation": run.get("implementation", ""),
                            "available": run.get("available", True),
                            "reason_unavailable": run.get("reason_unavailable", ""),
                        }
                        for run in plan.get("runs", [])
                    ],
                }
            )
        return studies

    def get_study(self, study_name: str) -> Dict:
        for study in self.list_studies():
            if study["study_name"] == study_name:
                with open(study["path"], "r", encoding="utf-8") as file:
                    return json.load(file)
        raise KeyError(f"Unknown experiment study: {study_name}")
