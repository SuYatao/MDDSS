"""Same-backbone 3-D Autoencoder, MAE and SimMIM controls."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedReconstructionPretrainer(nn.Module):
    """Controlled reconstruction baseline with the same encoder/decoder as MDM.

    This is deliberately not presented as an official reproduction of a
    published codebase.  It provides fair same-backbone Autoencoder/MAE/SimMIM
    controls for the thesis experiments.
    """

    def __init__(self, encoder: nn.Module, decoder: nn.Module, method: str,
                 mask_ratio: float = 0.65, norm_pix_loss: bool = True):
        super().__init__()
        if method not in {"autoencoder3d", "mae3d", "simmim3d"}:
            raise ValueError(f"Unsupported reconstruction method: {method}")
        self.encoder = encoder
        self.decoder = decoder
        self.method = method
        self.mask_ratio = float(mask_ratio)
        self.norm_pix_loss = bool(norm_pix_loss)
        finest_channels = int(encoder.enc_feat_map_chs[0])
        self.reconstruction_head = nn.Conv3d(finest_channels, 1, kernel_size=1)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 1, 1, 1))
        self.last_diagnostics = None

    @staticmethod
    def _block_mask(image: torch.Tensor, ratio: float, grid_size: int = 8) -> torch.Tensor:
        if ratio <= 0:
            return torch.zeros_like(image, dtype=torch.bool)
        shape = image.shape[2:]
        grid = tuple(max(1, min(grid_size, size)) for size in shape)
        low = torch.rand((image.size(0), 1, *grid), device=image.device) < ratio
        return F.interpolate(low.float(), size=shape, mode="nearest").bool()

    @staticmethod
    def _voxel_mask(image: torch.Tensor, ratio: float) -> torch.Tensor:
        return torch.rand_like(image) < ratio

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
        del ref, amp, atlas_prob
        ratio = 0.0 if self.method == "autoencoder3d" else float(
            self.mask_ratio if mask_ratio is None else mask_ratio
        )
        mask = (
            self._voxel_mask(inp, ratio)
            if self.method == "mae3d"
            else self._block_mask(inp, ratio)
        )
        masked = torch.where(mask, self.mask_token.to(inp.dtype), inp)
        features = self.encoder(masked, tissue_prior=tissue_prior)
        decoded = self.decoder(list(reversed(features)), tissue_prior=tissue_prior)
        reconstruction = self.reconstruction_head(decoded)
        target = inp
        if self.norm_pix_loss:
            foreground = inp != 0
            count = foreground.flatten(1).sum(1).clamp_min(1).view(-1, 1, 1, 1, 1)
            mean = (inp * foreground).flatten(1).sum(1).view(-1, 1, 1, 1, 1) / count
            variance = (((inp - mean) * foreground) ** 2).flatten(1).sum(1).view(
                -1, 1, 1, 1, 1
            ) / count
            target = torch.where(foreground, (inp - mean) / torch.sqrt(variance + 1e-6), inp)
        if mask.any() and self.method != "autoencoder3d":
            recon_loss = F.l1_loss(reconstruction[mask], target[mask])
        else:
            recon_loss = F.l1_loss(reconstruction, target)
        self.last_diagnostics = {
            "input": inp.detach(),
            "template": None,
            "masked_input": masked.detach(),
            "active_mask": (~mask).detach(),
            "reconstruction": reconstruction.detach(),
            "flow": None,
            "warped": None,
            "reconstruction_scale": inp.new_ones((inp.size(0), 1)),
            "deformation_scale": inp.new_zeros((inp.size(0), 1)),
            "gestational_age": None if gestational_age is None else gestational_age.detach(),
        }
        zero = recon_loss.new_zeros(())
        return (
            recon_loss,
            recon_loss,
            zero,
            zero,
            recon_loss.new_tensor(1.0),
            zero,
            recon_loss.new_tensor(ratio),
        )
