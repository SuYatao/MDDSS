from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F


def _as_probability(output: torch.Tensor) -> torch.Tensor:
    output = output.detach().float()
    if output.min() < 0.0 or output.max() > 1.0:
        output = torch.sigmoid(output)
    return output.clamp(0.0, 1.0)


def _match_target_shape(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    target = target.detach().float()
    if target.ndim == pred.ndim - 1:
        target = target.unsqueeze(1)
    if target.shape[2:] != pred.shape[2:]:
        target = F.interpolate(target, size=pred.shape[2:], mode="nearest")
    return target


def _surface(mask: np.ndarray) -> np.ndarray:
    mask = mask.astype(bool)
    if not mask.any():
        return mask

    try:
        from scipy import ndimage

        structure = ndimage.generate_binary_structure(mask.ndim, 1)
        eroded = ndimage.binary_erosion(mask, structure=structure, border_value=0)
        return mask ^ eroded
    except ImportError:
        padded = np.pad(mask, 1, mode="constant", constant_values=False)
        surface = np.zeros_like(mask, dtype=bool)
        for axis in range(mask.ndim):
            slc_center = [slice(1, -1)] * mask.ndim
            slc_prev = slc_center.copy()
            slc_next = slc_center.copy()
            slc_prev[axis] = slice(0, -2)
            slc_next[axis] = slice(2, None)
            surface |= mask & (~padded[tuple(slc_prev)] | ~padded[tuple(slc_next)])
        return surface


def _hausdorff_numpy(pred: np.ndarray, target: np.ndarray) -> float:
    pred = pred.astype(bool)
    target = target.astype(bool)
    if not pred.any() and not target.any():
        return 0.0
    if not pred.any() or not target.any():
        return float("inf")

    pred_surface = _surface(pred)
    target_surface = _surface(target)

    try:
        from scipy import ndimage

        pred_dt = ndimage.distance_transform_edt(~pred_surface)
        target_dt = ndimage.distance_transform_edt(~target_surface)
        return float(max(pred_dt[target_surface].max(), target_dt[pred_surface].max()))
    except ImportError:
        pred_points = torch.from_numpy(np.argwhere(pred_surface)).float()
        target_points = torch.from_numpy(np.argwhere(target_surface)).float()
        return _hausdorff_points(pred_points, target_points)


def _hausdorff_points(pred_points: torch.Tensor, target_points: torch.Tensor, chunk_size: int = 4096) -> float:
    if pred_points.numel() == 0 and target_points.numel() == 0:
        return 0.0
    if pred_points.numel() == 0 or target_points.numel() == 0:
        return float("inf")

    def directed(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        mins = []
        for start in range(0, a.shape[0], chunk_size):
            dist = torch.cdist(a[start:start + chunk_size], b)
            mins.append(dist.min(dim=1).values.cpu())
        return torch.cat(mins).max()

    return float(max(directed(pred_points, target_points), directed(target_points, pred_points)))


def compute_segmentation_metrics(
    output: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    eps: float = 1e-6,
    compute_hausdorff: bool = True,
) -> Dict[str, float]:
    """
    Compute segmentation metrics used in the report section 4.2.4.

    Dice, IoU and Hausdorff are computed on thresholded masks. MSE and MAE are
    computed on probability masks so calibration errors are still visible.
    """
    prob = _as_probability(output)
    target = _match_target_shape(prob, target).to(prob.device)
    target_bin = (target > threshold).float()
    pred_bin = (prob > threshold).float()

    reduce_dims = tuple(range(1, pred_bin.ndim))
    intersection = (pred_bin * target_bin).sum(dim=reduce_dims)
    pred_sum = pred_bin.sum(dim=reduce_dims)
    target_sum = target_bin.sum(dim=reduce_dims)
    union = ((pred_bin + target_bin) > 0).float().sum(dim=reduce_dims)

    dice = ((2.0 * intersection + eps) / (pred_sum + target_sum + eps)).mean().item()
    iou = ((intersection + eps) / (union + eps)).mean().item()
    mse = F.mse_loss(prob, target_bin).item()
    mae = F.l1_loss(prob, target_bin).item()

    metrics = {
        "dice": float(dice),
        "iou": float(iou),
        "mse": float(mse),
        "mae": float(mae),
    }

    if compute_hausdorff:
        pred_np = pred_bin.detach().cpu().numpy()
        target_np = target_bin.detach().cpu().numpy()
        hd_values = [
            _hausdorff_numpy(pred_np[i, 0], target_np[i, 0])
            for i in range(pred_np.shape[0])
        ]
        finite_values = [v for v in hd_values if np.isfinite(v)]
        metrics["hausdorff"] = (
            float(np.mean(finite_values)) if finite_values else float("inf")
        )

    return metrics


def get_segmentation_target(batch: Dict[str, torch.Tensor]) -> Optional[torch.Tensor]:
    for key in ("mask", "label", "seg", "target"):
        if key in batch:
            return batch[key]
    return None


@torch.no_grad()
def compute_multitissue_dice(
    logits: torch.Tensor,
    target: torch.Tensor,
    num_tissues: int,
    include_background: bool = False,
    eps: float = 1e-6,
) -> Dict[str, float]:
    """Return mean and per-class Dice for an integer multi-tissue label map."""
    if target.ndim == 5 and target.size(1) == 1:
        target = target[:, 0]
    prediction = logits.argmax(dim=1)
    first_class = 0 if include_background else 1
    result = {}
    dice_values = []
    for class_index in range(first_class, int(num_tissues)):
        pred_class = prediction == class_index
        target_class = target == class_index
        intersection = (pred_class & target_class).flatten(1).sum(1).float()
        denominator = pred_class.flatten(1).sum(1) + target_class.flatten(1).sum(1)
        dice = ((2.0 * intersection + eps) / (denominator.float() + eps)).mean().item()
        result[f"dice_class_{class_index}"] = float(dice)
        dice_values.append(dice)
    result["mean_dice"] = float(np.mean(dice_values)) if dice_values else 0.0
    return result
