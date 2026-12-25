"""Reproducible qualitative panels and innovation-module diagnostics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from utils.matplotlib_style import configure_matplotlib_fonts


def save_segmentation_panel(
    image: np.ndarray,
    target: np.ndarray,
    prediction: np.ndarray,
    output_path: Path,
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    configure_matplotlib_fonts()

    foreground = target > 0
    areas = foreground.sum(axis=(1, 2))
    slice_index = int(areas.argmax()) if areas.any() else target.shape[0] // 2
    t2 = image[slice_index]
    truth = target[slice_index]
    pred = prediction[slice_index]
    error = np.zeros((*truth.shape, 3), dtype=np.float32)
    correct = (truth == pred) & (truth > 0)
    false_positive = (pred > 0) & (pred != truth)
    false_negative = (truth > 0) & (pred != truth)
    error[correct, 1] = 1.0
    error[false_positive, 0] = 1.0
    error[false_negative, 2] = 1.0

    figure, axes = plt.subplots(1, 4, figsize=(14, 4))
    axes[0].imshow(t2, cmap="gray")
    axes[0].set_title("T2")
    axes[1].imshow(truth, cmap="tab20", vmin=0)
    axes[1].set_title("Ground truth")
    axes[2].imshow(pred, cmap="tab20", vmin=0)
    axes[2].set_title("Prediction")
    axes[3].imshow(t2, cmap="gray")
    axes[3].imshow(error, alpha=0.65)
    axes[3].set_title("Error: TP/FP/FN")
    for axis in axes:
        axis.axis("off")
    figure.suptitle(f"{title} | slice={slice_index}")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_deformation_diagnostics(
    output: Dict,
    sample_index: int,
    output_path: Path,
) -> None:
    arrays = {}
    for key in ("deformation", "tissue_flows", "tissue_probability"):
        value = output.get(key)
        if torch.is_tensor(value) and sample_index < value.size(0):
            arrays[key] = value[sample_index].detach().cpu().numpy().astype(np.float16)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if arrays:
        np.savez_compressed(output_path, **arrays)
