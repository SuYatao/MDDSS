"""Resolve base/data/experiment JSON files into immutable per-run snapshots."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

from project_paths import resolve_project_path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _resolve_runtime_paths(config: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve portable config paths in memory while keeping JSON files portable."""
    path_sections = {
        "data": (
            "data_path",
            "mask_path",
            "gestational_age_path",
            "atlas_path",
            "atlas_dir",
            "prob_atlas_path",
        ),
        "segmentation": ("pretrained_mdm",),
    }
    for section, keys in path_sections.items():
        values = config.get(section)
        if not isinstance(values, dict):
            continue
        for key in keys:
            value = values.get(key)
            if isinstance(value, str) and value.strip():
                values[key] = str(resolve_project_path(value))
    data = config.get("data", {})
    if isinstance(data, dict):
        atlas_paths = data.get("tissue_atlas_paths")
        if isinstance(atlas_paths, list):
            data["tissue_atlas_paths"] = [
                str(resolve_project_path(value)) for value in atlas_paths if str(value).strip()
            ]
        split = data.get("split")
        if isinstance(split, dict) and isinstance(split.get("path"), str):
            split["path"] = str(resolve_project_path(split["path"]))
    return config


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"Top-level JSON value must be an object: {path}")
    return value


def deep_merge(base: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in update.items():
        if key == "_include":
            continue
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _resolve_path(path: str, relative_to: Optional[Path] = None) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    if relative_to is not None:
        local = (relative_to / candidate).resolve()
        if local.exists():
            return local
    return (PROJECT_ROOT / candidate).resolve()


def load_resolved_config(path: str) -> Dict[str, Any]:
    """Load JSON and recursively merge its ``_include`` files in order."""
    config_path = _resolve_path(path)
    raw = _read_json(config_path)
    resolved: Dict[str, Any] = {}
    includes = raw.get("_include", [])
    if isinstance(includes, str):
        includes = [includes]
    for include in includes:
        include_path = _resolve_path(str(include), config_path.parent)
        included = load_resolved_config(str(include_path))
        resolved = deep_merge(resolved, included)
    resolved = deep_merge(resolved, raw)
    resolved.setdefault("provenance", {})["source_config"] = str(config_path)
    return _resolve_runtime_paths(resolved)


def set_dotted(config: Dict[str, Any], dotted_key: str, value: Any) -> None:
    keys = dotted_key.split(".")
    target = config
    for key in keys[:-1]:
        child = target.get(key)
        if child is None:
            child = {}
            target[key] = child
        if not isinstance(child, dict):
            raise ValueError(f"Cannot set {dotted_key}: {key} is not an object")
        target = child
    target[keys[-1]] = copy.deepcopy(value)


def apply_overrides(config: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    resolved = copy.deepcopy(config)
    for key, value in overrides.items():
        if "." in key:
            set_dotted(resolved, key, value)
        elif isinstance(value, dict) and isinstance(resolved.get(key), dict):
            resolved[key] = deep_merge(resolved[key], value)
        else:
            resolved[key] = copy.deepcopy(value)
    return resolved


def materialize_plan_run(
    plan_path: str,
    run_id: str,
    seed: int,
    output_root: str = "outputs/reproduction",
) -> Tuple[Dict[str, Any], Path]:
    """Resolve one named run from an experiment plan and save its full snapshot."""
    plan_file = _resolve_path(plan_path)
    plan = _read_json(plan_file)
    runs = {str(item["id"]): item for item in plan.get("runs", [])}
    if run_id not in runs:
        raise KeyError(f"Run '{run_id}' not found in {plan_file}; choices={sorted(runs)}")
    base_path = _resolve_path(plan["base_config"], plan_file.parent)
    config = load_resolved_config(str(base_path))
    run = runs[run_id]
    if not run.get("execute", True):
        raise ValueError(f"{run_id} is a reference to {run['reference_run_dir']}")
    if run.get("available", True) is False:
        raise RuntimeError(
            f"Run '{run_id}' is registered but unavailable: "
            f"{run.get('reason_unavailable', 'external dependency is not configured')}"
        )
    config = apply_overrides(config, plan.get("shared_overrides", {}))
    config = apply_overrides(config, run.get("overrides", {}))
    # Overrides may introduce a project-relative checkpoint. Resolve paths only
    # after the final per-run configuration has been assembled so one JSON file
    # works unchanged on Windows and Linux.
    config = _resolve_runtime_paths(config)
    config.setdefault("misc", {})["seed"] = int(seed)
    study_name = str(plan.get("study_name", plan_file.stem))
    run_name = f"{run_id}_seed{int(seed)}"
    run_dir = _resolve_path(output_root) / study_name / run_name
    if (PROJECT_ROOT / "outputs/formal").resolve() in run_dir.resolve().parents:
        raise ValueError("Historical results are read-only. Use outputs/reproduction.")
    run_dir.mkdir(parents=True, exist_ok=True)
    config.setdefault("experiment_run", {}).update(
        {
            "study_name": study_name,
            "run_id": run_id,
            "run_name": run_name,
            "display_name": run.get("name", run_id),
            "stage": plan.get("stage", "segmentation"),
            "evaluation_mode": plan.get("evaluation_mode", "train_and_test"),
            "seed": int(seed),
            "plan_path": str(plan_file),
            "run_dir": str(run_dir),
            "skip_pretraining": bool(run.get("skip_pretraining", False)),
            "available": bool(run.get("available", True)),
            "report_group": str(run.get("report_group", run_id)),
            "reference_run_dir": str(run.get("reference_run_dir", "")),
        }
    )
    reuse_checkpoint = str(run.get("reuse_pretraining_checkpoint", "")).strip()
    if reuse_checkpoint:
        config["experiment_run"]["reuse_pretraining_checkpoint"] = str(
            _resolve_path(output_root) / Path(reuse_checkpoint).relative_to("outputs/reproduction")
        )
    config.setdefault("output", {})["run_dir"] = str(run_dir)
    snapshot = run_dir / "resolved_config.json"
    with snapshot.open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=2, ensure_ascii=False)
    return config, snapshot


def list_plan_runs(plan_path: str) -> Iterable[Dict[str, Any]]:
    plan = _read_json(_resolve_path(plan_path))
    return copy.deepcopy(plan.get("runs", []))
