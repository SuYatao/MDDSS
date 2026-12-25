"""Lightweight Models Genesis adapter built from the vendored official source.

The official context-restoration recipe is retained. The expensive 10,000-block
shuffle and 100,000-sample Bezier lookup are made configurable for a practical
single-GPU FeTA comparison. The common thesis backbone is retained so only the
pretext method changes.
"""

from __future__ import annotations

import copy
import random
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.baselines.pretraining.official_source import (
    load_source_module,
    source_provenance,
)


class OfficialModelsGenesisPretrainer(nn.Module):
    """Use the published Models Genesis corruption pipeline and MSE objective."""

    def __init__(self, encoder: nn.Module, decoder: nn.Module, config: Optional[Dict] = None):
        super().__init__()
        cfg = dict(config or {})
        self.encoder = encoder
        self.decoder = decoder
        self.reconstruction_head = nn.Sequential(
            nn.Conv3d(int(encoder.enc_feat_map_chs[0]), 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.flip_rate = float(cfg.get("flip_rate", 0.4))
        self.local_rate = float(cfg.get("local_rate", 0.5))
        self.nonlinear_rate = float(cfg.get("nonlinear_rate", 0.9))
        self.paint_rate = float(cfg.get("paint_rate", 0.9))
        self.outpaint_rate = float(cfg.get("outpaint_rate", 0.8))
        self.shuffle_blocks = int(cfg.get("shuffle_blocks", 8))
        self.bezier_samples = int(cfg.get("bezier_samples", 4096))
        self.repository = str(cfg.get("repository", "ModelsGenesis-master"))
        self.official_utils = load_source_module(
            self.repository, "pytorch/utils.py", "models_genesis_utils"
        )
        self.official_source = source_provenance(self.repository, "pytorch/utils.py")
        self.official_source.update(
            {
                "implementation": "official_source_lightweight_common_backbone",
                "upstream_project": "Models Genesis",
            }
        )
        self.last_diagnostics = None

    @staticmethod
    def _scale_zero_one(image: torch.Tensor) -> torch.Tensor:
        flat = image.flatten(1)
        lower = flat.min(dim=1).values.view(-1, 1, 1, 1, 1)
        upper = flat.max(dim=1).values.view(-1, 1, 1, 1, 1)
        return ((image - lower) / (upper - lower).clamp_min(1e-6)).clamp(0.0, 1.0)

    def _lightweight_local_shuffle(self, value: np.ndarray) -> np.ndarray:
        """Official local-shuffle operation with fewer sampled blocks."""
        image_temp = copy.deepcopy(value)
        original = copy.deepcopy(value)
        _, rows, cols, depths = value.shape
        for _ in range(self.shuffle_blocks):
            size_x = random.randint(1, max(1, rows // 10))
            size_y = random.randint(1, max(1, cols // 10))
            size_z = random.randint(1, max(1, depths // 10))
            start_x = random.randint(0, rows - size_x)
            start_y = random.randint(0, cols - size_y)
            start_z = random.randint(0, depths - size_z)
            window = original[
                0,
                start_x : start_x + size_x,
                start_y : start_y + size_y,
                start_z : start_z + size_z,
            ].flatten()
            np.random.shuffle(window)
            image_temp[
                0,
                start_x : start_x + size_x,
                start_y : start_y + size_y,
                start_z : start_z + size_z,
            ] = window.reshape(size_x, size_y, size_z)
        return image_temp

    def _lightweight_nonlinear(self, value: np.ndarray) -> np.ndarray:
        """Official Bezier intensity mapping with a smaller lookup table."""
        points = [
            [0, 0],
            [random.random(), random.random()],
            [random.random(), random.random()],
            [1, 1],
        ]
        xvals, yvals = self.official_utils.bezier_curve(
            points, nTimes=self.bezier_samples
        )
        if random.random() < 0.5:
            xvals = np.sort(xvals)
        else:
            xvals, yvals = np.sort(xvals), np.sort(yvals)
        return np.interp(value, xvals, yvals)

    def _official_pair(self, image: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        normalized = self._scale_zero_one(image.detach()).cpu().numpy().astype(np.float32)
        corrupted, targets = [], []
        for sample in normalized:
            target = copy.deepcopy(sample)
            value = copy.deepcopy(target)
            value, target = self.official_utils.data_augmentation(
                value, target, prob=self.flip_rate
            )
            if random.random() < self.local_rate:
                value = self._lightweight_local_shuffle(value)
            if random.random() < self.nonlinear_rate:
                value = self._lightweight_nonlinear(value)
            if random.random() < self.paint_rate:
                if random.random() < 1.0 - self.outpaint_rate:
                    value = self.official_utils.image_in_painting(value)
                else:
                    value = self.official_utils.image_out_painting(value)
            corrupted.append(np.ascontiguousarray(value, dtype=np.float32))
            targets.append(np.ascontiguousarray(target, dtype=np.float32))
        corrupted_tensor = torch.from_numpy(np.stack(corrupted)).to(
            device=image.device, dtype=image.dtype
        )
        target_tensor = torch.from_numpy(np.stack(targets)).to(
            device=image.device, dtype=image.dtype
        )
        return corrupted_tensor, target_tensor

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
        del ref, amp, atlas_prob, mask_ratio
        corrupted, target = self._official_pair(inp)
        features = self.encoder(corrupted, tissue_prior=tissue_prior)
        decoded = self.decoder(list(reversed(features)), tissue_prior=tissue_prior)
        reconstruction = self.reconstruction_head(decoded)
        loss = F.mse_loss(reconstruction.float(), target.float())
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
            "official_source": self.official_source,
        }
        zero = loss.new_zeros(())
        return loss, loss, zero, zero, loss.new_tensor(1.0), zero, loss.new_tensor(0.0)


# Compatibility with imports created before the official source was added.
ModelsGenesisStylePretrainer = OfficialModelsGenesisPretrainer


def build_models_genesis_adapter(encoder, decoder, config):
    cfg = config.get("third_party", {}).get("models_genesis", {})
    mode = str(cfg.get("mode", "official_source_lightweight")).lower()
    if mode != "official_source_lightweight":
        raise ValueError(
            "third_party.models_genesis.mode must be 'official_source_lightweight'. "
            "The former synthetic style approximation is no longer used."
        )
    return OfficialModelsGenesisPretrainer(encoder, decoder, cfg)
