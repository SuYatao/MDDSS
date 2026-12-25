import json
import math
import os
from typing import Dict, List, Optional


def infer_experiment_name(config: dict) -> str:
    output_cfg = config.get("output", {})
    explicit_name = output_cfg.get("experiment_name", "").strip()
    if explicit_name:
        return explicit_name

    return "mdm_baseline"


def ensure_experiment_dirs(config: dict) -> Dict[str, str]:
    output_cfg = config.setdefault("output", {})
    run_dir = str(output_cfg.get("run_dir", "")).strip()
    base_output_dir = output_cfg.get("output_dir", "./outputs")
    base_log_dir = output_cfg.get("log_dir", "./logs")
    auto_subdir = output_cfg.get("auto_subdir", True)
    exp_name = infer_experiment_name(config)

    if run_dir:
        output_dir = os.path.abspath(run_dir)
        log_dir = os.path.join(output_dir, "logs")
    elif auto_subdir:
        output_dir = os.path.join(base_output_dir, exp_name)
        log_dir = os.path.join(base_log_dir, exp_name)
    else:
        output_dir = base_output_dir
        log_dir = base_log_dir

    figures_dir = os.path.join(output_dir, "figures")
    checkpoints_dir = os.path.join(output_dir, "checkpoints") if run_dir else output_dir
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(checkpoints_dir, exist_ok=True)

    output_cfg["resolved_output_dir"] = output_dir
    output_cfg["resolved_log_dir"] = log_dir
    output_cfg["resolved_figures_dir"] = figures_dir
    output_cfg["resolved_checkpoints_dir"] = checkpoints_dir
    output_cfg["resolved_experiment_name"] = exp_name

    return {
        "experiment_name": exp_name,
        "output_dir": output_dir,
        "log_dir": log_dir,
        "figures_dir": figures_dir,
        "checkpoints_dir": checkpoints_dir,
    }


class TrainingHistory:
    def __init__(self):
        self.rows: List[Dict[str, float]] = []

    def append(self, **kwargs):
        row = {}
        for key, value in kwargs.items():
            if value is None:
                continue
            row[key] = float(value) if isinstance(value, (int, float)) else value
        self.rows.append(row)

    def save_json(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.rows, f, indent=2, ensure_ascii=False)

    def save_csv(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if not self.rows:
            with open(path, "w", encoding="utf-8") as f:
                f.write("")
            return

        keys = []
        for row in self.rows:
            for key in row.keys():
                if key not in keys:
                    keys.append(key)
        with open(path, "w", encoding="utf-8") as f:
            f.write(",".join(keys) + "\n")
            for row in self.rows:
                vals = [str(row.get(k, "")) for k in keys]
                f.write(",".join(vals) + "\n")


def _try_import_matplotlib():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from utils.matplotlib_style import configure_matplotlib_fonts

        configure_matplotlib_fonts()
        return plt
    except ImportError:
        return None


def _metric_points(history_rows: List[Dict[str, float]], key: str):
    points = []
    for row in history_rows:
        value = row.get(key)
        if isinstance(value, (int, float)) and math.isfinite(value):
            points.append((row["epoch"], value))
    return points


def _set_adaptive_ylim(ax, values: List[float]):
    if not values:
        return

    ymin = min(values)
    ymax = max(values)
    span = ymax - ymin
    if span <= 0:
        base = abs(ymax) if ymax != 0 else 1.0
        margin = base * 0.05
    else:
        margin = span * 0.12
    ax.set_ylim(ymin - margin, ymax + margin)


def _save_single_metric_curve(
    plt,
    history_rows: List[Dict[str, float]],
    figures_dir: str,
    title_prefix: str,
    key: str,
    title: str,
    filename: str,
    ylabel: Optional[str] = None,
) -> bool:
    points = _metric_points(history_rows, key)
    if not points:
        return False

    metric_epochs = [epoch for epoch, _ in points]
    metric_values = [value for _, value in points]

    fig = plt.figure(figsize=(8, 5))
    ax = fig.add_subplot(1, 1, 1)
    ax.plot(metric_epochs, metric_values, label=title, linewidth=2, marker="o", markersize=3)
    ax.set_title(f"{title_prefix} {title}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel or title)
    _set_adaptive_ylim(ax, metric_values)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, filename), dpi=180)
    plt.close(fig)
    return True


def save_training_curves(history_rows: List[Dict[str, float]], figures_dir: str, title_prefix: str):
    plt = _try_import_matplotlib()
    if plt is None or not history_rows:
        return False
    os.makedirs(figures_dir, exist_ok=True)

    epochs = [row["epoch"] for row in history_rows]
    losses = [row.get("loss") for row in history_rows]
    recon_losses = [row.get("recon_loss") for row in history_rows]
    warp_losses = [row.get("warp_loss") for row in history_rows]
    smooth_losses = [row.get("smooth_loss") for row in history_rows]
    best_losses = [row.get("best_loss") for row in history_rows]
    lrs = [row.get("lr") for row in history_rows]
    epoch_times = [row.get("epoch_time_sec") for row in history_rows]

    fig = plt.figure(figsize=(12, 5))
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.plot(epochs, losses, label="total_loss", linewidth=2)
    ax1.plot(epochs, recon_losses, label="recon_loss")
    ax1.plot(epochs, warp_losses, label="warp_loss")
    ax1.plot(epochs, smooth_losses, label="smooth_loss")
    ax1.set_title(f"{title_prefix} Loss Curves")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.plot(epochs, best_losses, label="best_loss", linewidth=2)
    ax2.plot(epochs, lrs, label="lr")
    ax2.plot(epochs, epoch_times, label="epoch_time_sec")
    ax2.set_title(f"{title_prefix} Metrics")
    ax2.set_xlabel("Epoch")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "training_curves.png"), dpi=180)
    plt.close(fig)

    fig = plt.figure(figsize=(8, 5))
    ax = fig.add_subplot(1, 1, 1)
    ax.plot(epochs, losses, label="total_loss", linewidth=2)
    ax.plot(epochs, recon_losses, label="recon_loss")
    ax.plot(epochs, warp_losses, label="warp_loss")
    ax.plot(epochs, smooth_losses, label="smooth_loss")
    ax.set_title(f"{title_prefix} Loss Detail")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "loss_curves.png"), dpi=180)
    plt.close(fig)

    fig = plt.figure(figsize=(8, 5))
    ax = fig.add_subplot(1, 1, 1)
    ax.plot(epochs, best_losses, label="best_loss", linewidth=2)
    ax.plot(epochs, lrs, label="lr")
    ax.plot(epochs, epoch_times, label="epoch_time_sec")
    ax.set_title(f"{title_prefix} Metric Curves")
    ax.set_xlabel("Epoch")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "metric_curves.png"), dpi=180)
    plt.close(fig)

    single_metrics = [
        ("loss", "Total Loss", "loss_curve.png", "Loss"),
        ("best_loss", "Best Loss", "best_loss_curve.png", "Loss"),
        ("recon_loss", "Reconstruction Loss", "recon_loss_curve.png", "Loss"),
        ("warp_loss", "Warp Loss", "warp_loss_curve.png", "Loss"),
        ("smooth_loss", "Smooth Loss", "smooth_loss_curve.png", "Loss"),
        ("mask_ratio", "Mask Ratio", "mask_ratio_curve.png", "Ratio"),
        ("recon_scale", "Reconstruction Branch Scale", "recon_scale_curve.png", "Scale"),
        ("deform_scale", "Deformation Branch Scale", "deform_scale_curve.png", "Scale"),
        ("lr", "Learning Rate", "lr_curve.png", "Learning Rate"),
        ("epoch_time_sec", "Epoch Time", "epoch_time_curve.png", "Seconds"),
        ("eval_dice", "Dice", "eval_dice_curve.png", "Dice"),
        ("eval_iou", "IoU", "eval_iou_curve.png", "IoU"),
        ("eval_hausdorff", "Hausdorff Distance", "eval_hausdorff_curve.png", "Distance"),
        ("eval_mse", "Mean Squared Error", "eval_mse_curve.png", "MSE"),
        ("eval_mae", "Mean Absolute Error", "eval_mae_curve.png", "MAE"),
    ]
    for key, title, filename, ylabel in single_metrics:
        _save_single_metric_curve(
            plt=plt,
            history_rows=history_rows,
            figures_dir=figures_dir,
            title_prefix=title_prefix,
            key=key,
            title=title,
            filename=filename,
            ylabel=ylabel,
        )
    return True
