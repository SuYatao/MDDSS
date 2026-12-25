"""Safe CLI runner for registered ablations, comparisons and joint experiments."""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

from experiments.config_resolver import (
    PROJECT_ROOT,
    load_resolved_config,
    materialize_plan_run,
)
from experiments.experiment_registry import ExperimentRegistry
from experiments.result_exporter import ExperimentArtifacts


def _write_config(path: Path, config: Dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=2, ensure_ascii=False)
    return path


def _paired_configs(resolved: Dict, run_dir: Path) -> Tuple[Dict, Dict]:
    """Build controlled pretraining and segmentation configs for a two-stage run."""
    if "training" in resolved:
        pretrain = copy.deepcopy(resolved)
    else:
        pretrain = load_resolved_config("configs/base/pretrain_mdm_base.json")
    segmentation = load_resolved_config("configs/base/fetal_segmentation_base.json")
    experiment = copy.deepcopy(resolved.get("experiment", {}))
    active = str(experiment.get("active", experiment.get("name", "innovation1")))
    pretrain_experiment = copy.deepcopy(experiment)
    segmentation_experiment = copy.deepcopy(experiment)
    pretrain_experiment["active"] = (
        "innovation1" if active == "innovation1" else "baseline"
    )
    # Preserve innovation-1 at the downstream stage because its fourth
    # component is a supervised-training augmentation driven by the frozen MDM.
    segmentation_experiment["active"] = active
    seed = int(resolved.get("misc", {}).get("seed", 42))
    pretrain["experiment"] = pretrain_experiment
    segmentation["experiment"] = segmentation_experiment
    # Keep both stages on exactly the same subject fold.  This is essential
    # for K-fold/leave-one-out runs materialized from an experiment plan.
    resolved_split = resolved.get("data", {}).get("split")
    if isinstance(resolved_split, dict):
        pretrain.setdefault("data", {})["split"] = copy.deepcopy(resolved_split)
        segmentation.setdefault("data", {})["split"] = copy.deepcopy(resolved_split)
    # Keep both training stages at the requested spatial resolution.
    if "input_size" in resolved.get("model", {}):
        segmentation.setdefault("model", {})["input_size"] = int(
            resolved["model"]["input_size"]
        )
    pretrain.setdefault("misc", {})["seed"] = seed
    segmentation.setdefault("misc", {})["seed"] = seed
    if "pretraining" in resolved:
        pretrain["pretraining"] = copy.deepcopy(resolved["pretraining"])
    if "segmentation" in resolved and resolved["segmentation"].get("model_name"):
        segmentation.setdefault("segmentation", {})["model_name"] = resolved["segmentation"][
            "model_name"
        ]
    for section in ("innovation1", "runtime", "segmentation_training", "data_augmentation"):
        if section in resolved:
            segmentation[section] = copy.deepcopy(resolved[section])
    pretrain.setdefault("output", {})["run_dir"] = str(run_dir / "pretraining")
    segmentation.setdefault("output", {})["run_dir"] = str(run_dir / "segmentation")
    segmentation.setdefault("segmentation", {})["pretrained_mdm"] = str(
        run_dir / "pretraining" / "checkpoints" / "best.pth"
    )
    metadata = copy.deepcopy(resolved.get("experiment_run", {}))
    pretrain["experiment_run"] = {**metadata, "stage_component": "pretraining"}
    segmentation["experiment_run"] = {**metadata, "stage_component": "segmentation"}
    if pretrain.get("pretraining", {}).get("method", "mdm") == "mdm":
        segmentation["segmentation"].update(pretrained_min_loaded=67, require_mdm_flow_head=True)
    else:
        # Non-MDM checkpoints have no deformation head. MoCo transfers only the encoder.
        count = 36 if pretrain["pretraining"]["method"] == "moco3d" else 65
        segmentation["segmentation"].update(pretrained_min_loaded=count, require_mdm_flow_head=False)
    return pretrain, segmentation


def _segmentation_commands(config: Dict, config_path: Path, run_dir: Path) -> List[Tuple[str, List[str]]]:
    python = sys.executable
    checkpoint = run_dir / "checkpoints" / "best.pth"
    commands = [
        ("segmentation", [python, "train_fetal_brain_segmentation.py", "--config", str(config_path)]),
        (
            "feta_internal_test",
            [
                python,
                "train_fetal_brain_segmentation.py",
                "--config",
                str(config_path),
                "--test-checkpoint",
                str(checkpoint),
            ],
        ),
    ]
    evaluation_mode = str(
        config.get("experiment_run", {}).get("evaluation_mode", "train_and_test")
    )
    if evaluation_mode == "validation_only":
        return commands[:1]
    if evaluation_mode != "train_and_test":
        raise ValueError(
            "experiment_run.evaluation_mode must be 'validation_only' or 'train_and_test'"
        )
    return commands


def build_commands(resolved: Dict, snapshot: Path) -> List[Tuple[str, List[str]]]:
    run_dir = Path(resolved["experiment_run"]["run_dir"])
    stage = str(resolved["experiment_run"].get("stage", "segmentation"))
    python = sys.executable
    if stage == "pretrain":
        return [("pretraining", [python, "pretrain_mdm.py", "--config", str(snapshot)])]
    if stage == "segmentation":
        return _segmentation_commands(resolved, snapshot, run_dir)
    if stage != "pretrain_then_segmentation":
        raise ValueError(f"Unsupported experiment stage: {stage}")

    pretrain, segmentation = _paired_configs(resolved, run_dir)
    skip_pretraining = bool(resolved["experiment_run"].get("skip_pretraining", False))
    commands: List[Tuple[str, List[str]]] = []
    if not skip_pretraining:
        pretrain_path = _write_config(run_dir / "pretraining_config.json", pretrain)
        commands.append(("pretraining", [python, "pretrain_mdm.py", "--config", str(pretrain_path)]))
    else:
        reuse_checkpoint = str(
            resolved.get("experiment_run", {}).get("reuse_pretraining_checkpoint", "")
        ).strip()
        if reuse_checkpoint:
            checkpoint_path = Path(reuse_checkpoint)
            if not checkpoint_path.is_file():
                raise FileNotFoundError(
                    "Requested reusable pretraining checkpoint was not found: "
                    f"{checkpoint_path}"
                )
            segmentation.setdefault("segmentation", {})["pretrained_mdm"] = str(
                checkpoint_path
            )
            segmentation.setdefault("experiment_run", {})[
                "reuse_pretraining_checkpoint"
            ] = str(checkpoint_path)
        else:
            segmentation.setdefault("segmentation", {})["pretrained_mdm"] = ""
            segmentation.setdefault("innovation1", {}).setdefault(
                "trusted_deformation_augmentation", {}
            )["enabled"] = False
    segmentation_path = _write_config(run_dir / "segmentation_config.json", segmentation)
    commands.extend(_segmentation_commands(segmentation, segmentation_path, run_dir / "segmentation"))
    return commands


def _run_and_log(name: str, command: List[str], log_path: Path) -> None:
    with log_path.open("w", encoding="utf-8", newline="\n") as log:
        process = subprocess.Popen(
            command,
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log.write(line)
            log.flush()
        code = process.wait()
    if code != 0:
        raise RuntimeError(f"{name} failed with exit code {code}; see {log_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Registered fetal-brain experiment runner")
    parser.add_argument("--list", action="store_true", help="List registered studies and runs")
    parser.add_argument("--plan", default="", help="Experiment-plan JSON path")
    parser.add_argument("--run-id", default="", help="Registered run id in the plan")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-root", default="outputs/reproduction")
    parser.add_argument(
        "--data-loader-workers",
        type=int,
        default=None,
        help="Override runtime.parallel.data_loader_workers for this run",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=None,
        help="Override runtime.parallel.cpu_threads for this run",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually train; without this flag only materialize and display commands",
    )
    parser.add_argument(
        "--reuse-existing-pretraining",
        action="store_true",
        help=(
            "For a pretrain_then_segmentation run, reuse the existing "
            "pretraining/checkpoints/best.pth in its run directory and execute "
            "only segmentation/evaluation"
        ),
    )
    args = parser.parse_args()
    registry = ExperimentRegistry()
    if args.list:
        print(json.dumps(registry.list_studies(), indent=2, ensure_ascii=False))
        return
    if not args.plan or not args.run_id:
        parser.error("--plan and --run-id are required unless --list is used")

    resolved, snapshot = materialize_plan_run(
        args.plan, args.run_id, args.seed, output_root=args.output_root
    )
    if args.reuse_existing_pretraining:
        stage = str(resolved.get("experiment_run", {}).get("stage", ""))
        if stage != "pretrain_then_segmentation":
            raise ValueError(
                "--reuse-existing-pretraining requires a pretrain_then_segmentation run"
            )
        run_dir = Path(resolved["experiment_run"]["run_dir"])
        checkpoint = run_dir / "pretraining" / "checkpoints" / "best.pth"
        if not checkpoint.is_file():
            raise FileNotFoundError(
                "Existing pretraining checkpoint was not found: " f"{checkpoint}"
            )
        resolved["experiment_run"]["skip_pretraining"] = True
        resolved["experiment_run"]["reuse_pretraining_checkpoint"] = str(checkpoint)
        _write_config(snapshot, resolved)
    if args.data_loader_workers is not None or args.cpu_threads is not None:
        parallel_cfg = resolved.setdefault("runtime", {}).setdefault("parallel", {})
        parallel_cfg["enabled"] = True
        if args.data_loader_workers is not None:
            if args.data_loader_workers < 0:
                raise ValueError("--data-loader-workers must be >= 0")
            parallel_cfg["data_loader_workers"] = args.data_loader_workers
        if args.cpu_threads is not None:
            if args.cpu_threads < 0:
                raise ValueError("--cpu-threads must be >= 0")
            parallel_cfg["cpu_threads"] = args.cpu_threads
        _write_config(snapshot, resolved)
    artifacts = ExperimentArtifacts(resolved["experiment_run"]["run_dir"], resolved)
    commands = build_commands(resolved, snapshot)
    manifest = [
        {"component": name, "command": command, "working_directory": str(PROJECT_ROOT)}
        for name, command in commands
    ]
    artifacts.write_json("commands.json", manifest)
    if not args.execute:
        artifacts.write_json("status.json", {"status": "dry_run", "commands": manifest})
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        print(f"Dry run only. Add --execute to start training. Run directory: {artifacts.run_dir}")
        return

    artifacts.write_json("status.json", {"status": "running", "component": commands[0][0]})
    try:
        for name, command in commands:
            artifacts.write_json("status.json", {"status": "running", "component": name})
            _run_and_log(name, command, artifacts.run_dir / f"{name}.log")
    except Exception as error:
        artifacts.write_json("status.json", {"status": "failed", "error": str(error)})
        raise
    artifacts.write_json("status.json", {"status": "completed"})
    print(f"Experiment completed: {artifacts.run_dir}")


if __name__ == "__main__":
    main()
