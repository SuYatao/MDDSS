"""JSON-driven parallel launcher for registered experiments.

This module parallelizes independent experiment processes.  It deliberately
does not implement single-model multi-GPU training; each child process owns one
GPU unless ``allow_gpu_sharing`` is explicitly enabled.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from experiments.config_resolver import PROJECT_ROOT, list_plan_runs


def _resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()


def _expand_jobs(config: Dict) -> List[Dict]:
    jobs = []
    for group in config.get("jobs", []):
        plan = _resolve(str(group["plan"]))
        requested = group.get("run_ids", "*")
        if requested == "*":
            run_ids = [
                str(item["id"])
                for item in list_plan_runs(str(plan))
                if item.get("available", True) and item.get("execute", True)
            ]
        else:
            run_ids = [str(item) for item in requested]
        seeds = [int(seed) for seed in group.get("seeds", [42])]
        for run_id in run_ids:
            for seed in seeds:
                jobs.append({"plan": str(plan), "run_id": run_id, "seed": seed})
    if not jobs:
        raise ValueError("No runnable jobs were found in the parallel execution config")
    return jobs


def _run_job(
    job: Dict,
    gpu_id: int,
    output_root: str,
    log_dir: Path,
    data_loader_workers: int,
    cpu_threads: int,
) -> Tuple[str, int, str]:
    label = f"{Path(job['plan']).stem}__{job['run_id']}__seed{job['seed']}"
    log_path = log_dir / f"{label}.log"
    command = [
        sys.executable,
        "-m",
        "experiments.experiment_runner",
        "--plan",
        job["plan"],
        "--run-id",
        job["run_id"],
        "--seed",
        str(job["seed"]),
        "--output-root",
        output_root,
        "--execute",
    ]
    if data_loader_workers >= 0:
        command.extend(["--data-loader-workers", str(data_loader_workers)])
    if cpu_threads >= 0:
        command.extend(["--cpu-threads", str(cpu_threads)])
    environment = os.environ.copy()
    if gpu_id >= 0:
        environment["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    with log_path.open("w", encoding="utf-8", newline="\n") as log:
        process = subprocess.run(
            command,
            cwd=str(PROJECT_ROOT),
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    return label, int(process.returncode), str(log_path)


def _job_run_directory(job: Dict, output_root: str) -> Path:
    plan = json.loads(Path(job["plan"]).read_text(encoding="utf-8"))
    study = str(plan.get("study_name", Path(job["plan"]).stem))
    run_name = f"{job['run_id']}_seed{job['seed']}"
    return _resolve(output_root) / study / run_name


def _job_is_completed(job: Dict, output_root: str) -> bool:
    status_path = _job_run_directory(job, output_root) / "status.json"
    if not status_path.is_file():
        return False
    try:
        status = json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return status.get("status") == "completed"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run registered experiments in controlled parallel")
    parser.add_argument("--config", default="configs/runtime/parallel_innovation1_final_cv.json")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config_path = _resolve(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    execution = config.get("execution", {})
    maximum = int(execution.get("max_parallel_experiments", 1))
    if maximum < 1:
        raise ValueError("execution.max_parallel_experiments must be >= 1")
    gpu_ids = [int(value) for value in execution.get("gpu_ids", [0])]
    allow_sharing = bool(execution.get("allow_gpu_sharing", False))
    data_loader_workers = int(execution.get("data_loader_workers_per_experiment", -1))
    cpu_threads = int(execution.get("cpu_threads_per_experiment", -1))
    if gpu_ids and maximum > len(gpu_ids) and not allow_sharing:
        raise ValueError(
            "max_parallel_experiments exceeds the number of configured GPUs. "
            "Reduce it or explicitly set allow_gpu_sharing=true (may cause CUDA OOM)."
        )

    all_jobs = _expand_jobs(config)
    output_root = str(config.get("output_root", "outputs/reproduction"))
    skip_completed = bool(execution.get("skip_completed", False))
    if skip_completed:
        jobs = [job for job in all_jobs if not _job_is_completed(job, output_root)]
        skipped = len(all_jobs) - len(jobs)
        if skipped:
            print(f"[Resume] skipped_completed={skipped}")
    else:
        jobs = all_jobs
    timestamp = time.strftime("%y%m%d_%H%M%S")
    log_dir = _resolve(str(config.get("scheduler_log_dir", "outputs/parallel"))) / timestamp
    if not jobs:
        print("All selected experiments are already completed.")
        return
    assignments = [
        (job, gpu_ids[index % len(gpu_ids)] if gpu_ids else -1)
        for index, job in enumerate(jobs)
    ]
    print(
        f"[Parallel runner] jobs={len(jobs)} max_parallel={maximum} "
        f"gpu_ids={gpu_ids or ['CPU/default']} data_workers={data_loader_workers}"
    )
    for job, gpu_id in assignments:
        print(f"  {job['run_id']} seed={job['seed']} gpu={gpu_id}")
    if args.dry_run:
        return

    log_dir.mkdir(parents=True, exist_ok=True)
    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=maximum) as pool:
        futures = [
            pool.submit(
                _run_job,
                job,
                gpu_id,
                output_root,
                log_dir,
                data_loader_workers,
                cpu_threads,
            )
            for job, gpu_id in assignments
        ]
        for future in concurrent.futures.as_completed(futures):
            label, code, log_path = future.result()
            print(f"[{'OK' if code == 0 else 'FAILED'}] {label} | log={log_path}")
            if code != 0:
                failures.append((label, code, log_path))

    if failures:
        details = "; ".join(f"{name}: exit={code}, log={log}" for name, code, log in failures)
        raise RuntimeError(f"{len(failures)} parallel experiment(s) failed: {details}")

    print("All parallel experiments completed successfully.")


if __name__ == "__main__":
    main()
