"""Trusted deformation-manifold augmentation for small fetal-brain datasets.

The augmenter samples a conservative point on a deformation trajectory learned
by a frozen MDM model.  A candidate is used only when it passes gestational-age,
tissue-displacement, topology and atlas-similarity checks.  MRI, manual labels
and tissue priors are warped together, so supervision remains spatially valid.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def warp_volume(
    source: torch.Tensor,
    flow: torch.Tensor,
    mode: str = "bilinear",
    padding_mode: str = "border",
) -> torch.Tensor:
    """Warp a 3-D tensor with voxel-space flow ordered as ``(z, y, x)``."""
    batch, _, depth, height, width = source.shape
    z = torch.linspace(-1.0, 1.0, depth, device=source.device, dtype=source.dtype)
    y = torch.linspace(-1.0, 1.0, height, device=source.device, dtype=source.dtype)
    x = torch.linspace(-1.0, 1.0, width, device=source.device, dtype=source.dtype)
    zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
    base_grid = torch.stack((xx, yy, zz), dim=-1).unsqueeze(0)
    base_grid = base_grid.expand(batch, -1, -1, -1, -1)
    normalized_flow = torch.stack(
        (
            flow[:, 2] * (2.0 / max(width - 1, 1)),
            flow[:, 1] * (2.0 / max(height - 1, 1)),
            flow[:, 0] * (2.0 / max(depth - 1, 1)),
        ),
        dim=-1,
    )
    return F.grid_sample(
        source,
        base_grid + normalized_flow,
        mode=mode,
        padding_mode=padding_mode,
        align_corners=True,
    )


def _forward_difference(value: torch.Tensor, dim: int) -> torch.Tensor:
    """First-order voxel difference with a replicated last slice."""
    size = value.shape[dim]
    if size <= 1:
        return torch.zeros_like(value)
    front = [slice(None)] * value.ndim
    back = [slice(None)] * value.ndim
    front[dim] = slice(1, None)
    back[dim] = slice(0, -1)
    difference = value[tuple(front)] - value[tuple(back)]
    last = [slice(None)] * difference.ndim
    last[dim] = slice(-1, None)
    return torch.cat([difference, difference[tuple(last)]], dim=dim)


def jacobian_determinant(flow: torch.Tensor) -> torch.Tensor:
    """Return ``det(I + grad(flow))`` for a ``(B,3,D,H,W)`` voxel flow."""
    if flow.ndim != 5 or flow.shape[1] != 3:
        raise ValueError(f"Expected flow shape (B,3,D,H,W), got {tuple(flow.shape)}")
    fz, fy, fx = flow[:, 0], flow[:, 1], flow[:, 2]
    fz_z, fz_y, fz_x = (
        _forward_difference(fz, 1),
        _forward_difference(fz, 2),
        _forward_difference(fz, 3),
    )
    fy_z, fy_y, fy_x = (
        _forward_difference(fy, 1),
        _forward_difference(fy, 2),
        _forward_difference(fy, 3),
    )
    fx_z, fx_y, fx_x = (
        _forward_difference(fx, 1),
        _forward_difference(fx, 2),
        _forward_difference(fx, 3),
    )
    a00, a01, a02 = 1.0 + fz_z, fz_y, fz_x
    a10, a11, a12 = fy_z, 1.0 + fy_y, fy_x
    a20, a21, a22 = fx_z, fx_y, 1.0 + fx_x
    return (
        a00 * (a11 * a22 - a12 * a21)
        - a01 * (a10 * a22 - a12 * a20)
        + a02 * (a10 * a21 - a11 * a20)
    )


def _masked_ncc(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Per-sample normalized cross correlation over non-background voxels."""
    mask = ((left.abs() > 1e-6) | (right.abs() > 1e-6)).float()
    count = mask.flatten(1).sum(1).clamp_min(1.0)
    left_mean = (left * mask).flatten(1).sum(1) / count
    right_mean = (right * mask).flatten(1).sum(1) / count
    left_centered = (left - left_mean.view(-1, 1, 1, 1, 1)) * mask
    right_centered = (right - right_mean.view(-1, 1, 1, 1, 1)) * mask
    numerator = (left_centered * right_centered).flatten(1).sum(1)
    denominator = torch.sqrt(
        left_centered.square().flatten(1).sum(1)
        * right_centered.square().flatten(1).sum(1)
    ).clamp_min(1e-6)
    return numerator / denominator


class TrustedDeformationManifoldAugmenter(nn.Module):
    """Apply only anatomically credible MDM-derived deformations."""

    def __init__(self, config: Optional[Dict] = None):
        super().__init__()
        cfg = dict(config or {})
        self.enabled = bool(cfg.get("enabled", False))
        self.probability = float(cfg.get("probability", 0.5))
        self.flow_scale_min = float(cfg.get("flow_scale_min", 0.20))
        self.flow_scale_max = float(cfg.get("flow_scale_max", 0.65))
        self.mdm_mask_ratio = float(cfg.get("mdm_mask_ratio", 0.50))
        self.atlas_min_age = float(cfg.get("atlas_min_age", 21.0))
        self.atlas_max_age = float(cfg.get("atlas_max_age", 38.0))
        self.age_sigma_weeks = float(cfg.get("age_sigma_weeks", 1.0))
        self.minimum_age_score = float(cfg.get("minimum_age_score", 0.35))
        self.max_displacement_voxels = float(cfg.get("max_displacement_voxels", 4.0))
        self.max_fold_fraction = float(cfg.get("max_fold_fraction", 0.01))
        self.max_ncc_drop = float(cfg.get("max_ncc_drop", 0.05))
        self.minimum_confidence = float(cfg.get("minimum_confidence", 0.50))
        tissue_limits = cfg.get(
            "tissue_max_mean_displacement_voxels",
            [3.5, 2.5, 3.0, 2.5, 2.5, 3.0, 2.5],
        )
        self.register_buffer(
            "tissue_limits",
            torch.as_tensor(tissue_limits, dtype=torch.float32),
            persistent=False,
        )
        if not 0.0 <= self.probability <= 1.0:
            raise ValueError("probability must be in [0, 1]")
        if not 0.0 <= self.flow_scale_min <= self.flow_scale_max:
            raise ValueError("flow_scale_min/max must satisfy 0 <= min <= max")

    def _age_score(self, age: torch.Tensor) -> torch.Tensor:
        below = (self.atlas_min_age - age).clamp_min(0.0)
        above = (age - self.atlas_max_age).clamp_min(0.0)
        distance = below + above
        return torch.exp(-distance / max(self.age_sigma_weeks, 1e-6))

    def _tissue_score(
        self,
        magnitude: torch.Tensor,
        tissue_prior: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch = magnitude.shape[0]
        if tissue_prior is None:
            quantile = torch.quantile(magnitude.flatten(1), 0.995, dim=1)
            score = (self.max_displacement_voxels / quantile.clamp_min(1e-6)).clamp(max=1.0)
            return score, quantile <= self.max_displacement_voxels

        prior = tissue_prior.float().clamp_min(0.0)
        if prior.shape[2:] != magnitude.shape[2:]:
            prior = F.interpolate(prior, size=magnitude.shape[2:], mode="trilinear", align_corners=False)
        channels = min(prior.shape[1], int(self.tissue_limits.numel()))
        prior = prior[:, :channels]
        limits = self.tissue_limits[:channels].view(1, channels)
        weighted_sum = (prior * magnitude).flatten(2).sum(2)
        weight = prior.flatten(2).sum(2).clamp_min(1e-6)
        tissue_mean = weighted_sum / weight
        ratio = tissue_mean / limits.clamp_min(1e-6)
        score = torch.exp(-torch.relu(ratio - 1.0).mean(1))
        valid = (ratio <= 1.0).all(1)
        global_q = torch.quantile(magnitude.flatten(1), 0.995, dim=1)
        valid = valid & (global_q <= self.max_displacement_voxels)
        score = torch.minimum(
            score,
            (self.max_displacement_voxels / global_q.clamp_min(1e-6)).clamp(max=1.0),
        )
        return score, valid

    @torch.no_grad()
    def forward(
        self,
        flow_model: nn.Module,
        image: torch.Tensor,
        label: torch.Tensor,
        template: torch.Tensor,
        gestational_age: torch.Tensor,
        tissue_prior: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Dict[str, float]]:
        if not self.enabled:
            return image, label, tissue_prior, {"attempt_rate": 0.0, "accept_rate": 0.0}

        batch = image.shape[0]
        attempt = torch.rand(batch, device=image.device) < self.probability
        if not bool(attempt.any()):
            return image, label, tissue_prior, {"attempt_rate": 0.0, "accept_rate": 0.0}

        predicted_flow = flow_model.predict_deformation(
            image.float(),
            tissue_prior=tissue_prior,
            mask_ratio=self.mdm_mask_ratio,
        ).float()
        scale = torch.empty(batch, device=image.device).uniform_(
            self.flow_scale_min, self.flow_scale_max
        )
        flow = predicted_flow * scale.view(batch, 1, 1, 1, 1)
        magnitude = torch.linalg.vector_norm(flow, dim=1, keepdim=True)

        age_score = self._age_score(gestational_age.float().flatten())
        tissue_score, tissue_valid = self._tissue_score(magnitude, tissue_prior)
        determinant = jacobian_determinant(flow)
        fold_fraction = (determinant <= 0.0).float().flatten(1).mean(1)
        topology_score = (1.0 - fold_fraction / max(self.max_fold_fraction, 1e-6)).clamp(0.0, 1.0)

        warped_image = warp_volume(image.float(), flow, mode="bilinear")
        warped_label = warp_volume(
            label.float(), flow, mode="nearest", padding_mode="zeros"
        ).round().to(label.dtype)
        warped_prior = None
        if tissue_prior is not None:
            warped_prior = warp_volume(
                tissue_prior.float(), flow, mode="bilinear", padding_mode="zeros"
            ).clamp(0.0, 1.0)
        before_ncc = _masked_ncc(image.float(), template.float())
        after_ncc = _masked_ncc(warped_image, template.float())
        similarity_valid = after_ncc >= (before_ncc - self.max_ncc_drop)
        similarity_score = ((after_ncc + 1.0) * 0.5).clamp(0.0, 1.0)

        confidence = (age_score + tissue_score + topology_score + similarity_score) / 4.0
        accepted = (
            attempt
            & (age_score >= self.minimum_age_score)
            & tissue_valid
            & (fold_fraction <= self.max_fold_fraction)
            & similarity_valid
            & (confidence >= self.minimum_confidence)
        )
        selector = accepted.view(batch, 1, 1, 1, 1)
        output_image = torch.where(selector, warped_image.to(image.dtype), image)
        output_label = torch.where(selector, warped_label, label)
        output_prior = tissue_prior
        if tissue_prior is not None and warped_prior is not None:
            output_prior = torch.where(selector, warped_prior.to(tissue_prior.dtype), tissue_prior)

        attempted_count = int(attempt.sum().item())
        accepted_count = int(accepted.sum().item())
        statistics = {
            "attempted_count": float(attempted_count),
            "accepted_count": float(accepted_count),
            "attempt_rate": attempted_count / max(batch, 1),
            "accept_rate": accepted_count / max(attempted_count, 1),
            "accepted_fraction": accepted_count / max(batch, 1),
            "confidence": float(confidence[attempt].mean().item()),
            "age_score": float(age_score[attempt].mean().item()),
            "tissue_score": float(tissue_score[attempt].mean().item()),
            "fold_fraction": float(fold_fraction[attempt].mean().item()),
            "ncc_before": float(before_ncc[attempt].mean().item()),
            "ncc_after": float(after_ncc[attempt].mean().item()),
            "mean_displacement": float(magnitude[attempt].mean().item()),
            "max_displacement": float(magnitude[attempt].amax().item()),
            "flow_scale": float(scale[attempt].mean().item()),
        }
        return output_image, output_label, output_prior, statistics


__all__ = [
    "TrustedDeformationManifoldAugmenter",
    "jacobian_determinant",
    "warp_volume",
]
