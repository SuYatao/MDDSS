"""Lightweight TransVW adapter built from the vendored official source.

The published four restoration perturbations and joint reconstruction /
visual-word classification objective are retained.  FeTA volumes do not ship
with the LUNA16 visual-word files expected by the upstream repository, so
portable spatial visual words are sampled from the aligned fetal volumes.
"""

from __future__ import annotations

import copy
import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.baselines.pretraining.official_source import (
    load_source_module,
    source_provenance,
)


class OfficialTransVWLightweightPretrainer(nn.Module):
    """FeTA-compatible lightweight adaptation of the official TransVW code."""

    def __init__(self, encoder: nn.Module, decoder: nn.Module, config: Optional[Dict] = None):
        super().__init__()
        cfg = dict(config or {})
        self.encoder = encoder
        self.decoder = decoder
        self.num_visual_words = int(cfg.get("num_visual_words", 8))
        self.lambda_rec = float(cfg.get("lambda_rec", 1.0))
        self.lambda_cls = float(cfg.get("lambda_cls", 0.01))
        self.apply_elastic = bool(cfg.get("apply_elastic", True))
        self.output_size = tuple(int(v) for v in cfg.get("output_size", [64, 64, 32]))
        self.crop_sizes = tuple(int(v) for v in cfg.get("crop_sizes", [32, 40, 48]))
        grid = tuple(int(v) for v in cfg.get("visual_word_grid", [2, 2, 2]))
        if len(grid) != 3 or math.prod(grid) < self.num_visual_words:
            raise ValueError(
                "third_party.transvw.visual_word_grid must contain three values "
                "whose product covers num_visual_words"
            )
        self.visual_word_grid = grid
        self.force_corruption = str(cfg.get("force_corruption", "")).strip().lower()
        self.repository = str(cfg.get("repository", "TransVW-master"))
        self.official_perturbation = load_source_module(
            self.repository,
            "pytorch/utils/purturbation.py",
            "transvw_perturbation",
        )
        self.official_source = source_provenance(
            self.repository, "pytorch/utils/purturbation.py"
        )
        self.official_source.update(
            {
                "implementation": "official_source_lightweight_common_backbone",
                "upstream_project": "TransVW",
                "visual_word_source": "FeTA spatial visual words",
            }
        )

        finest = int(encoder.enc_feat_map_chs[0])
        deepest = int(encoder.enc_feat_map_chs[-1])
        self.reconstruction_head = nn.Sequential(nn.Conv3d(finest, 1, 1), nn.Sigmoid())
        self.visual_word_head = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(deepest, self.num_visual_words),
        )
        self.last_diagnostics = None

    @staticmethod
    def _scale_zero_one(image: torch.Tensor) -> torch.Tensor:
        flat = image.flatten(1)
        lower = flat.min(dim=1).values.view(-1, 1, 1, 1, 1)
        upper = flat.max(dim=1).values.view(-1, 1, 1, 1, 1)
        return ((image - lower) / (upper - lower).clamp_min(1e-6)).clamp(0.0, 1.0)

    def _anchor(self, label: int, spatial_shape: Sequence[int]) -> Tuple[int, int, int]:
        gz, gy, gx = self.visual_word_grid
        z_index = label // (gy * gx)
        y_index = (label // gx) % gy
        x_index = label % gx
        indices = (z_index, y_index, x_index)
        return tuple(
            int(round((index + 0.5) * size / divisions))
            for index, size, divisions in zip(indices, spatial_shape, self.visual_word_grid)
        )

    @staticmethod
    def _bounded_slice(center: int, length: int, limit: int) -> slice:
        length = min(max(2, int(length)), int(limit))
        start = max(0, min(int(center) - length // 2, int(limit) - length))
        return slice(start, start + length)

    def _extract_visual_words(
        self, image: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        patches: List[torch.Tensor] = []
        _, _, depth, height, width = image.shape
        for batch_index, label in enumerate(labels.tolist()):
            center = self._anchor(int(label), (depth, height, width))
            xy_size = random.choice(self.crop_sizes)
            depth_size = max(8, int(round(xy_size * self.output_size[2] / self.output_size[0])))
            region = image[
                batch_index : batch_index + 1,
                :,
                self._bounded_slice(center[0], xy_size, depth),
                self._bounded_slice(center[1], xy_size, height),
                self._bounded_slice(center[2], depth_size, width),
            ]
            patch = F.interpolate(
                region,
                size=self.output_size,
                mode="trilinear",
                align_corners=False,
            )
            patches.append(patch.squeeze(0))
        return torch.stack(patches, dim=0)

    def _choose_corruption(self) -> str:
        if self.force_corruption:
            return self.force_corruption
        value = random.random()
        if value <= 0.25:
            return "local-shuffle"
        if value <= 0.50:
            return "non-linear"
        if value <= 0.75:
            return "in-paint"
        return "out-paint"

    def _official_corrupt(self, target: torch.Tensor) -> torch.Tensor:
        source = target.detach().cpu().numpy().astype(np.float32)
        results = []
        for sample in source:
            value = copy.deepcopy(sample)
            if self.apply_elastic:
                value = self.official_perturbation.elastic_transform(value)
            corruption = self._choose_corruption()
            if corruption == "local-shuffle":
                value = self.official_perturbation.local_pixel_shuffling(value)
            elif corruption == "non-linear":
                value = self.official_perturbation.nonlinear_transformation(value)
            elif corruption == "in-paint":
                value = self.official_perturbation.image_in_painting(value)
            elif corruption == "out-paint":
                value = self.official_perturbation.image_out_painting(value)
            else:
                raise ValueError(f"Unknown TransVW corruption: {corruption}")
            results.append(np.ascontiguousarray(value, dtype=np.float32))
        return torch.from_numpy(np.stack(results)).to(device=target.device, dtype=target.dtype)

    def forward(
        self,
        inp: torch.Tensor,
        ref: Optional[torch.Tensor] = None,
        amp: bool = False,
        gestational_age: Optional[torch.Tensor] = None,
        atlas_prob: Optional[torch.Tensor] = None,
        tissue_prior: Optional[torch.Tensor] = None,
        mask_ratio: Optional[float] = None,
    ):
        del ref, amp, atlas_prob, tissue_prior, mask_ratio
        normalized = self._scale_zero_one(inp)
        labels = torch.randint(
            0, self.num_visual_words, (inp.size(0),), device=inp.device
        )
        target = self._extract_visual_words(normalized, labels)
        corrupted = self._official_corrupt(target)
        features = self.encoder(corrupted)
        logits = self.visual_word_head(features[-1])
        decoded = self.decoder(list(reversed(features)))
        reconstruction = self.reconstruction_head(decoded)
        reconstruction_loss = F.mse_loss(reconstruction.float(), target.float())
        classification_loss = F.cross_entropy(logits.float(), labels)
        loss = self.lambda_rec * reconstruction_loss + self.lambda_cls * classification_loss
        self.last_diagnostics = {
            "input": target.detach(),
            "template": None,
            "masked_input": corrupted.detach(),
            "active_mask": (corrupted == target).detach(),
            "reconstruction": reconstruction.detach(),
            "flow": None,
            "warped": None,
            "reconstruction_scale": inp.new_ones((inp.size(0), 1)),
            "deformation_scale": inp.new_zeros((inp.size(0), 1)),
            "gestational_age": None if gestational_age is None else gestational_age.detach(),
            "visual_word_labels": labels.detach(),
            "classification_loss": classification_loss.detach(),
            "official_source": self.official_source,
        }
        zero = loss.new_zeros(())
        return loss, reconstruction_loss, zero, zero, loss.new_tensor(1.0), zero, loss.new_tensor(0.0)


TransVWStylePretrainer = OfficialTransVWLightweightPretrainer


def build_transvw_adapter(encoder, decoder, config):
    cfg = config.get("third_party", {}).get("transvw", {})
    mode = str(cfg.get("mode", "official_source_lightweight")).lower()
    if mode != "official_source_lightweight":
        raise ValueError(
            "third_party.transvw.mode must be 'official_source_lightweight'. "
            "The former synthetic style approximation is no longer used."
        )
    return OfficialTransVWLightweightPretrainer(encoder, decoder, cfg)
