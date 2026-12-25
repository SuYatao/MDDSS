"""Runtime and DataLoader parallelism controlled by JSON configuration."""

from __future__ import annotations

from typing import Dict

import torch


def _resolve_parallelism(config: Dict) -> Dict[str, object]:
    data_cfg = config.get("data", {})
    parallel_cfg = config.get("runtime", {}).get("parallel", {})
    enabled = bool(parallel_cfg.get("enabled", False))
    workers = int(
        parallel_cfg.get("data_loader_workers", data_cfg.get("num_workers", 0))
        if enabled
        else data_cfg.get("num_workers", 0)
    )
    if workers < 0:
        raise ValueError("runtime.parallel.data_loader_workers must be >= 0")

    return {
        "enabled": enabled,
        "data_loader_workers": workers,
        "requested_cpu_threads": int(parallel_cfg.get("cpu_threads", 0)) if enabled else 0,
        "requested_interop_threads": int(parallel_cfg.get("interop_threads", 0)) if enabled else 0,
        "persistent_workers": bool(parallel_cfg.get("persistent_workers", True)) and workers > 0,
        "prefetch_factor": int(parallel_cfg.get("prefetch_factor", 2)) if workers > 0 else None,
        "pin_memory": bool(parallel_cfg.get("pin_memory", torch.cuda.is_available())),
    }


def configure_runtime_parallelism(config: Dict) -> Dict[str, object]:
    """Apply safe CPU thread settings and return the resolved runtime summary."""
    summary = _resolve_parallelism(config)
    cpu_threads = int(summary.pop("requested_cpu_threads"))
    interop_threads = int(summary.pop("requested_interop_threads"))
    if cpu_threads > 0:
        torch.set_num_threads(cpu_threads)
    if interop_threads > 0:
        try:
            torch.set_num_interop_threads(interop_threads)
        except RuntimeError:
            # PyTorch only permits this setting before parallel work starts.
            pass

    summary["cpu_threads"] = torch.get_num_threads()
    summary["interop_threads"] = torch.get_num_interop_threads()
    print(
        "[Parallel] "
        f"enabled={summary['enabled']} "
        f"data_workers={summary['data_loader_workers']} "
        f"cpu_threads={summary['cpu_threads']} "
        f"persistent_workers={summary['persistent_workers']}"
    )
    return summary


def data_loader_kwargs(config: Dict, batch_size: int, drop_last: bool = False) -> Dict:
    """Create DataLoader kwargs without invalid zero-worker options."""
    summary = _resolve_parallelism(config)
    kwargs = {
        "batch_size": int(batch_size),
        "num_workers": int(summary["data_loader_workers"]),
        "pin_memory": bool(summary["pin_memory"]),
        "drop_last": bool(drop_last),
    }
    if kwargs["num_workers"] > 0:
        kwargs["persistent_workers"] = bool(summary["persistent_workers"])
        kwargs["prefetch_factor"] = int(summary["prefetch_factor"])
    return kwargs


__all__ = ["configure_runtime_parallelism", "data_loader_kwargs"]
