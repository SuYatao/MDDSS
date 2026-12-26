"""Lightweight 3-D MoCo-v3 adapter using the vendored official objective."""

from __future__ import annotations

import copy
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.baselines.pretraining.official_source import (
    load_source_module,
    source_provenance,
)


class _CommonEncoderClassifier(nn.Module):
    """Give the common 3-D encoder the ``fc`` contract expected by MoCo-v3."""

    def __init__(self, encoder: nn.Module, num_classes: int):
        super().__init__()
        self.encoder = copy.deepcopy(encoder)
        self.fc = nn.Linear(int(encoder.enc_feat_map_chs[-1]), int(num_classes))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        features = self.encoder(image)
        pooled = F.adaptive_avg_pool3d(features[-1], 1).flatten(1)
        return self.fc(pooled)


class OfficialMoCoV3LightweightPretrainer(nn.Module):
    """Official symmetric MoCo-v3 loss with a lightweight common 3-D backbone."""

    def __init__(
        self,
        encoder: nn.Module,
        repository: str = "moco-v3-3d-main",
        projection_dim: int = 128,
        mlp_dim: int = 512,
        momentum: float = 0.99,
        temperature: float = 1.0,
        momentum_cosine: bool = True,
        input_size: int = 64,
        crop_min: float = 0.5,
        augmentation_probability: float = 0.5,
    ):
        super().__init__()
        self.repository = str(repository)
        official_builder = load_source_module(
            self.repository, "moco/builder.py", "moco_v3_builder"
        )
        template = copy.deepcopy(encoder)

        def base_encoder(num_classes: int):
            return _CommonEncoderClassifier(template, num_classes)

        self.official_moco = official_builder.MoCo_ResNet(
            base_encoder,
            dim=int(projection_dim),
            mlp_dim=int(mlp_dim),
            T=float(temperature),
        )
        self.base_momentum = float(momentum)
        self.momentum_cosine = bool(momentum_cosine)
        self.training_progress = 0.0
        self.input_size = int(input_size)
        self.augmentation_probability = float(augmentation_probability)

        crop_module = load_source_module(
            self.repository, "transforms/from_fmcib.py", "moco_v3_crop"
        )
        self.random_crop = crop_module.RandomResizedCrop3D(
            size=self.input_size, scale=[float(crop_min), 1.0]
        )
        self.official_source = source_provenance(
            self.repository, "moco/builder.py"
        )
        self.official_source.update(
            {
                "implementation": "official_source_lightweight_common_backbone",
                "upstream_project": "MoCo v3 3D",
                "augmentation_source": str(
                    source_provenance(
                        self.repository, "transforms/from_fmcib.py"
                    )["source_file"]
                ),
            }
        )
        self.last_diagnostics = None

    @property
    def encoder(self) -> nn.Module:
        return self.official_moco.base_encoder.encoder

    def set_training_progress(
        self, epoch: int, batch_index: int, batches_per_epoch: int, total_epochs: int
    ) -> None:
        position = float(epoch) + float(batch_index) / max(int(batches_per_epoch), 1)
        self.training_progress = position / max(int(total_epochs), 1)

    def _current_momentum(self) -> float:
        if not self.momentum_cosine:
            return self.base_momentum
        progress = min(max(self.training_progress, 0.0), 1.0)
        return 1.0 - 0.5 * (1.0 + math.cos(math.pi * progress)) * (
            1.0 - self.base_momentum
        )

    @staticmethod
    def _histogram_shift(value: torch.Tensor, control_points: int = 10) -> torch.Tensor:
        """Lightweight monotone histogram shift matching the upstream transform."""
        lower, upper = value.min(), value.max()
        if float((upper - lower).abs()) < 1e-7:
            return value
        normalized = (value - lower) / (upper - lower)
        reference = torch.linspace(
            0.0, 1.0, control_points, device=value.device, dtype=value.dtype
        )
        floating = reference.clone()
        for index in range(1, control_points - 1):
            floating[index] = torch.empty((), device=value.device).uniform_(
                float(floating[index - 1]), float(floating[index + 1])
            )
        indices = torch.searchsorted(reference, normalized.flatten()).sub(1)
        indices = indices.clamp(0, control_points - 2)
        x0, x1 = reference[indices], reference[indices + 1]
        y0, y1 = floating[indices], floating[indices + 1]
        shifted = y0 + (normalized.flatten() - x0) * (y1 - y0) / (x1 - x0).clamp_min(1e-6)
        return shifted.view_as(value) * (upper - lower) + lower

    def _augment_one(self, sample: torch.Tensor) -> torch.Tensor:
        value = self.random_crop(sample)
        if torch.rand((), device=value.device) < self.augmentation_probability:
            axis = int(torch.randint(1, 4, (), device=value.device).item())
            value = torch.flip(value, dims=(axis,))
        if torch.rand((), device=value.device) < self.augmentation_probability:
            value = self._histogram_shift(value)
        if torch.rand((), device=value.device) < self.augmentation_probability:
            sigma = float(torch.empty((), device=value.device).uniform_(0.25, 0.75).item())
            kernel = 3
            coordinates = torch.arange(kernel, device=value.device, dtype=value.dtype) - 1
            weights = torch.exp(-(coordinates ** 2) / (2.0 * sigma ** 2))
            weights = weights / weights.sum()
            channels = value.size(0)
            for dimension in range(3):
                shape = [1, 1, 1]
                shape[dimension] = kernel
                conv_weight = weights.view(1, 1, *shape).repeat(channels, 1, 1, 1, 1)
                value = F.conv3d(
                    value.unsqueeze(0),
                    conv_weight,
                    padding=tuple(1 if index == dimension else 0 for index in range(3)),
                    groups=channels,
                ).squeeze(0)
        return torch.nan_to_num(value).to(dtype=sample.dtype, device=sample.device)

    def _two_views(self, image: torch.Tensor):
        first = torch.stack([self._augment_one(sample) for sample in image], dim=0)
        second = torch.stack([self._augment_one(sample) for sample in image], dim=0)
        return first, second

    def _evaluation_loss(self, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        model = self.official_moco
        query_one = model.predictor(model.base_encoder(first))
        query_two = model.predictor(model.base_encoder(second))
        with torch.no_grad():
            key_one = model.momentum_encoder(first)
            key_two = model.momentum_encoder(second)
        return model.contrastive_loss(query_one, key_two) + model.contrastive_loss(
            query_two, key_one
        )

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
        del ref, amp, gestational_age, atlas_prob, tissue_prior, mask_ratio
        if inp.size(0) < 2:
            raise ValueError(
                "Official MoCo-v3 uses in-batch negatives and BatchNorm projectors; "
                "set training.batch_size to at least 2."
            )
        first, second = self._two_views(inp)
        momentum = self._current_momentum()
        loss = (
            self.official_moco(first, second, momentum)
            if self.training
            else self._evaluation_loss(first, second)
        )
        self.last_diagnostics = {
            "input": inp.detach(),
            "template": None,
            "masked_input": first.detach(),
            "active_mask": None,
            "reconstruction": second.detach(),
            "flow": None,
            "warped": None,
            "reconstruction_scale": inp.new_ones((inp.size(0), 1)),
            "deformation_scale": inp.new_zeros((inp.size(0), 1)),
            "moco_momentum": momentum,
            "official_source": self.official_source,
        }
        zero = loss.new_zeros(())
        return loss, zero, zero, zero, loss.new_tensor(1.0), zero, loss.new_tensor(0.0)


MoCo3DPretrainer = OfficialMoCoV3LightweightPretrainer


def build_moco3d(encoder, config):
    cfg = config.get("pretraining", {}).get("moco3d", {})
    mode = str(cfg.get("mode", "official_source_lightweight")).lower()
    if mode != "official_source_lightweight":
        raise ValueError(
            "pretraining.moco3d.mode must be 'official_source_lightweight'."
        )
    return OfficialMoCoV3LightweightPretrainer(
        encoder=encoder,
        repository=str(cfg.get("repository", "moco-v3-3d-main")),
        projection_dim=int(cfg.get("projection_dim", 128)),
        mlp_dim=int(cfg.get("mlp_dim", 512)),
        momentum=float(cfg.get("momentum", 0.99)),
        temperature=float(cfg.get("temperature", 1.0)),
        momentum_cosine=bool(cfg.get("momentum_cosine", True)),
        input_size=int(config.get("model", {}).get("input_size", 64)),
        crop_min=float(cfg.get("crop_min", 0.5)),
        augmentation_probability=float(cfg.get("augmentation_probability", 0.5)),
    )
