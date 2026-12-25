"""Diagnostic metrics for reconstruction and deformation pretraining."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F


def _masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(dtype=value.dtype)
    return (value * mask).sum() / mask.sum().clamp_min(1.0)


def reconstruction_quality(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    foreground: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    reconstruction = reconstruction.float()
    target = target.float()
    mask = (target != 0) if foreground is None else foreground.bool()
    error = reconstruction - target
    mae = _masked_mean(error.abs(), mask)
    mse = _masked_mean(error.square(), mask)

    # Local 3-D SSIM with a fixed 7-voxel window; foreground-only aggregation
    # avoids artificially high scores from the large zero background.
    window = min(7, *target.shape[2:])
    if window % 2 == 0:
        window -= 1
    padding = window // 2
    mu_x = F.avg_pool3d(reconstruction, window, stride=1, padding=padding)
    mu_y = F.avg_pool3d(target, window, stride=1, padding=padding)
    sigma_x = F.avg_pool3d(reconstruction.square(), window, 1, padding) - mu_x.square()
    sigma_y = F.avg_pool3d(target.square(), window, 1, padding) - mu_y.square()
    sigma_xy = F.avg_pool3d(reconstruction * target, window, 1, padding) - mu_x * mu_y
    data_range = (target[mask].max() - target[mask].min()).clamp_min(1e-3) if mask.any() else target.new_tensor(1.0)
    c1 = (0.01 * data_range).square()
    c2 = (0.03 * data_range).square()
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x.square() + mu_y.square() + c1) * (sigma_x + sigma_y + c2)
    ).clamp_min(1e-8)
    return {
        "reconstruction_mae": float(mae.detach()),
        "reconstruction_mse": float(mse.detach()),
        "reconstruction_ssim": float(_masked_mean(ssim_map, mask).detach()),
    }


def deformation_quality(flow: Optional[torch.Tensor]) -> Dict[str, Optional[float]]:
    if flow is None:
        return {
            "flow_smoothness": None,
            "jacobian_fold_ratio": None,
            "mean_displacement_voxels": None,
            "max_displacement_voxels": None,
        }
    flow = flow.float()
    dz = torch.gradient(flow, dim=2)[0]
    dy = torch.gradient(flow, dim=3)[0]
    dx = torch.gradient(flow, dim=4)[0]
    # Flow channel order is (z, y, x); determinant of I + grad(u).
    j00, j01, j02 = 1 + dz[:, 0], dy[:, 0], dx[:, 0]
    j10, j11, j12 = dz[:, 1], 1 + dy[:, 1], dx[:, 1]
    j20, j21, j22 = dz[:, 2], dy[:, 2], 1 + dx[:, 2]
    determinant = (
        j00 * (j11 * j22 - j12 * j21)
        - j01 * (j10 * j22 - j12 * j20)
        + j02 * (j10 * j21 - j11 * j20)
    )
    magnitude = torch.linalg.vector_norm(flow, dim=1)
    smoothness = torch.stack([dz.square().mean(), dy.square().mean(), dx.square().mean()]).mean()
    return {
        "flow_smoothness": float(smoothness.detach()),
        "jacobian_fold_ratio": float((determinant <= 0).float().mean().detach()),
        "mean_displacement_voxels": float(magnitude.mean().detach()),
        "max_displacement_voxels": float(magnitude.max().detach()),
    }


def pretraining_diagnostics(model) -> Dict[str, Optional[float]]:
    values = getattr(model, "last_diagnostics", None)
    if not values:
        return {}
    result = reconstruction_quality(values["reconstruction"], values["input"])
    result.update(deformation_quality(values.get("flow")))
    return result
