"""Subject-level overlap and surface metrics for 3-D label maps."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import nibabel as nib
import numpy as np


def effective_spacing_mm(label_path: str, evaluated_shape: Sequence[int]) -> Tuple[float, float, float]:
    image = nib.load(label_path)
    source_shape = np.asarray(image.shape[:3], dtype=np.float64)
    source_spacing = np.asarray(image.header.get_zooms()[:3], dtype=np.float64)
    target_shape = np.asarray(evaluated_shape, dtype=np.float64)
    spacing = source_shape * source_spacing / np.maximum(target_shape, 1.0)
    return tuple(float(value) for value in spacing)


def _surface(mask: np.ndarray) -> np.ndarray:
    from scipy import ndimage

    mask = mask.astype(bool)
    if not mask.any():
        return mask
    structure = ndimage.generate_binary_structure(3, 1)
    return mask ^ ndimage.binary_erosion(mask, structure=structure, border_value=0)


def binary_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    spacing_mm: Sequence[float],
    boundary_tolerance_mm: float = 1.0,
) -> Dict[str, float]:
    from scipy import ndimage

    prediction = prediction.astype(bool)
    target = target.astype(bool)
    pred_count = int(prediction.sum())
    target_count = int(target.sum())
    if pred_count == 0 and target_count == 0:
        return {"dice": 1.0, "hd95_mm": 0.0, "assd_mm": 0.0, "boundary_dice": 1.0}
    intersection = int(np.logical_and(prediction, target).sum())
    dice = 2.0 * intersection / max(pred_count + target_count, 1)
    if pred_count == 0 or target_count == 0:
        return {
            "dice": float(dice),
            "hd95_mm": float("nan"),
            "assd_mm": float("nan"),
            "boundary_dice": 0.0,
        }
    pred_surface = _surface(prediction)
    target_surface = _surface(target)
    target_distance = ndimage.distance_transform_edt(~target_surface, sampling=spacing_mm)
    pred_distance = ndimage.distance_transform_edt(~pred_surface, sampling=spacing_mm)
    pred_to_target = target_distance[pred_surface]
    target_to_pred = pred_distance[target_surface]
    distances = np.concatenate([pred_to_target, target_to_pred])
    boundary_hits = int((pred_to_target <= boundary_tolerance_mm).sum()) + int(
        (target_to_pred <= boundary_tolerance_mm).sum()
    )
    boundary_denominator = int(pred_surface.sum() + target_surface.sum())
    return {
        "dice": float(dice),
        "hd95_mm": float(np.percentile(distances, 95)),
        "assd_mm": float(distances.mean()),
        "boundary_dice": float(boundary_hits / max(boundary_denominator, 1)),
    }


def multiclass_case_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    class_names: Sequence[str],
    spacing_mm: Sequence[float],
    boundary_tolerance_mm: float = 1.0,
    first_class: int = 1,
) -> Dict[str, float]:
    row: Dict[str, float] = {}
    class_values: Dict[str, List[float]] = {
        "dice": [], "hd95_mm": [], "assd_mm": [], "boundary_dice": []
    }
    for class_index in range(first_class, len(class_names)):
        name = class_names[class_index]
        metrics = binary_metrics(
            prediction == class_index,
            target == class_index,
            spacing_mm=spacing_mm,
            boundary_tolerance_mm=boundary_tolerance_mm,
        )
        for metric_name, value in metrics.items():
            row[f"{metric_name}_{name}"] = value
            class_values[metric_name].append(value)
    for metric_name, values in class_values.items():
        finite = [value for value in values if math.isfinite(value)]
        row[f"mean_{metric_name}"] = float(np.mean(finite)) if finite else float("nan")
    return row


def aggregate_rows(rows: Iterable[Dict]) -> Dict:
    rows = list(rows)
    numeric_keys = []
    for row in rows:
        for key, value in row.items():
            if isinstance(value, (int, float)) and key not in numeric_keys:
                numeric_keys.append(key)
    result = {"number_of_cases": len(rows), "mean": {}, "std": {}, "missing": {}}
    for key in numeric_keys:
        values = np.asarray([row.get(key, np.nan) for row in rows], dtype=np.float64)
        finite = np.isfinite(values)
        result["missing"][key] = int((~finite).sum())
        result["mean"][key] = float(values[finite].mean()) if finite.any() else None
        result["std"][key] = float(values[finite].std(ddof=1)) if finite.sum() > 1 else 0.0
    return result


def restore_and_save_prediction(prediction: np.ndarray, label_path: str, output_path: Path) -> None:
    import torch
    import torch.nn.functional as F

    reference = nib.load(label_path)
    tensor = torch.from_numpy(prediction.astype(np.float32))[None, None]
    restored = F.interpolate(tensor, size=reference.shape[:3], mode="nearest")[0, 0].numpy()
    image = nib.Nifti1Image(restored.astype(np.uint8), reference.affine, reference.header.copy())
    image.set_data_dtype(np.uint8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(image, str(output_path))
