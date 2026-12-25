"""
mdm.py  (修复版)
MDM (Masked Deformation Modeling) 核心框架

修复内容:
  - 损失计算强制在 FP32 下进行，避免 FP16 下 NCC/归一化出现 NaN
  - 对形变场进行 clamp，防止 grid_sample 越界产生 NaN
  - SpatialTransformer 网格注册为 float32，避免类型不匹配
"""
import contextlib
import sys
from pprint import pformat
from typing import List, Optional

import torch
import torch.nn as nn
from torch.nn import functional as F

try:
    # The current implementation uses a per-sample NCC below; avoid importing
    # MONAI here because it is unnecessary and expensive during model startup.
    LocalNormalizedCrossCorrelationLoss = None
    _MONAI_AVAILABLE = True
except ImportError:
    _MONAI_AVAILABLE = False
    print("[警告] MONAI 未安装，将使用简化版 NCC 损失", file=sys.stderr)


class SpatialTransformer(nn.Module):
    def __init__(self, size=(64, 64, 64), mode="bilinear"):
        super().__init__()
        self.mode = mode
        vectors = [torch.arange(0, s, dtype=torch.float32) for s in size]
        grids = torch.meshgrid(*vectors, indexing="ij")
        grid = torch.stack(grids).unsqueeze(0)
        self.register_buffer("grid", grid)

    def forward(self, src: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        src  = src.float()
        flow = flow.float()
        grid = self.grid.float()
        new_locs = grid + flow
        shape = flow.shape[2:]
        for i in range(len(shape)):
            new_locs[:, i] = 2 * (new_locs[:, i] / (shape[i] - 1) - 0.5)
        new_locs = new_locs.permute(0, 2, 3, 4, 1)[..., [2, 1, 0]]
        return F.grid_sample(src, new_locs, align_corners=False,
                             mode=self.mode, padding_mode="border")


class Grad3D(nn.Module):
    def forward(self, y_pred: torch.Tensor, _=None, reduction: str = "mean") -> torch.Tensor:
        y = y_pred.float()
        dy = (y[:, :, 1:] - y[:, :, :-1]).pow(2).flatten(1).mean(1)
        dx = (y[:, :, :, 1:] - y[:, :, :, :-1]).pow(2).flatten(1).mean(1)
        dz = (y[:, :, :, :, 1:] - y[:, :, :, :, :-1]).pow(2).flatten(1).mean(1)
        loss = (dx + dy + dz) / 3.0
        return loss if reduction == "none" else loss.mean()


class AtlasWeightedGrad3D(nn.Module):
    """Spatial smoothness loss weighted by a cerebellum probability atlas."""

    def __init__(self, core_weight: float = 0.5, boundary_weight: float = 1.5):
        super().__init__()
        self.core_weight = float(core_weight)
        self.boundary_weight = float(boundary_weight)

    def _make_weights(self, atlas_prob: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        weight = atlas_prob.float()
        if weight.ndim == 4:
            weight = weight.unsqueeze(1)
        if weight.size(1) != 1:
            weight = weight[:, :1]
        if weight.shape[2:] != flow.shape[2:]:
            weight = F.interpolate(weight, size=flow.shape[2:], mode="trilinear", align_corners=False)
        if weight.size(0) == 1 and flow.size(0) > 1:
            weight = weight.expand(flow.size(0), -1, -1, -1, -1)
        prob = weight.clamp(0.0, 1.0)
        return self.boundary_weight - (self.boundary_weight - self.core_weight) * prob

    def forward(
        self,
        y_pred: torch.Tensor,
        atlas_prob: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ) -> torch.Tensor:
        if atlas_prob is None:
            return Grad3D().forward(y_pred, reduction=reduction)

        y = y_pred.float()
        w = self._make_weights(atlas_prob, y)
        dy_w = 0.5 * (w[:, :, 1:] + w[:, :, :-1])
        dx_w = 0.5 * (w[:, :, :, 1:] + w[:, :, :, :-1])
        dz_w = 0.5 * (w[:, :, :, :, 1:] + w[:, :, :, :, :-1])
        dy = ((y[:, :, 1:] - y[:, :, :-1]).pow(2) * dy_w).flatten(1).mean(1)
        dx = ((y[:, :, :, 1:] - y[:, :, :, :-1]).pow(2) * dx_w).flatten(1).mean(1)
        dz = ((y[:, :, :, :, 1:] - y[:, :, :, :, :-1]).pow(2) * dz_w).flatten(1).mean(1)
        loss = (dx + dy + dz) / 3.0
        return loss if reduction == "none" else loss.mean()


class MultiTissueAdaptiveGrad3D(nn.Module):
    """Region-adaptive flow regularisation for multiple fetal-brain tissues.

    A tissue probability atlas supplies soft regional membership.  Each tissue
    has its own stiffness coefficient and anatomical interfaces receive an
    additional boundary penalty, allowing rigid and rapidly changing tissues
    to be regularised differently.
    """

    def __init__(
        self,
        tissue_weights=None,
        background_weight: float = 1.0,
        boundary_weight: float = 1.5,
    ):
        super().__init__()
        values = tissue_weights if tissue_weights is not None else [1.0]
        self.register_buffer("tissue_weights", torch.tensor(values, dtype=torch.float32))
        self.background_weight = float(background_weight)
        self.boundary_weight = float(boundary_weight)

    @staticmethod
    def _spatial_gradient(x: torch.Tensor) -> torch.Tensor:
        grad = torch.zeros_like(x)
        grad[:, :, 1:] += (x[:, :, 1:] - x[:, :, :-1]).abs()
        grad[:, :, :, 1:] += (x[:, :, :, 1:] - x[:, :, :, :-1]).abs()
        grad[:, :, :, :, 1:] += (x[:, :, :, :, 1:] - x[:, :, :, :, :-1]).abs()
        return grad

    def _weight_map(self, tissue_prob: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        prob = tissue_prob.float()
        if prob.ndim == 4:
            prob = prob.unsqueeze(1)
        if prob.shape[2:] != flow.shape[2:]:
            prob = F.interpolate(prob, size=flow.shape[2:], mode="trilinear", align_corners=False)
        if prob.size(0) == 1 and flow.size(0) > 1:
            prob = prob.expand(flow.size(0), -1, -1, -1, -1)
        prob = prob.clamp_min(0.0)

        weights = self.tissue_weights.to(device=prob.device, dtype=prob.dtype)
        if weights.numel() == prob.size(1) + 1:
            background_weight = weights[0]
            weights = weights[1:]
        else:
            background_weight = prob.new_tensor(self.background_weight)
        if weights.numel() == 1:
            weights = weights.expand(prob.size(1))
        elif weights.numel() > prob.size(1):
            weights = weights[:prob.size(1)]
        elif weights.numel() < prob.size(1):
            weights = torch.cat([weights, weights[-1:].expand(prob.size(1) - weights.numel())])

        tissue_sum = prob.sum(dim=1, keepdim=True)
        normalized = prob / tissue_sum.clamp_min(1e-6)
        tissue_weight = (normalized * weights.view(1, -1, 1, 1, 1)).sum(dim=1, keepdim=True)
        background = (1.0 - tissue_sum).clamp(0.0, 1.0)
        region_weight = tissue_weight * tissue_sum.clamp(0.0, 1.0) + background_weight * background

        interface = self._spatial_gradient(normalized).sum(dim=1, keepdim=True).clamp(0.0, 1.0)
        return region_weight * (1.0 + (self.boundary_weight - 1.0) * interface)

    def forward(
        self,
        y_pred: torch.Tensor,
        tissue_prob: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ) -> torch.Tensor:
        if tissue_prob is None:
            y = y_pred.float()
            weight = torch.ones_like(y[:, :1])
        else:
            y = y_pred.float()
            weight = self._weight_map(tissue_prob, y)

        dy_w = 0.5 * (weight[:, :, 1:] + weight[:, :, :-1])
        dx_w = 0.5 * (weight[:, :, :, 1:] + weight[:, :, :, :-1])
        dz_w = 0.5 * (weight[:, :, :, :, 1:] + weight[:, :, :, :, :-1])
        dy = ((y[:, :, 1:] - y[:, :, :-1]).pow(2) * dy_w).flatten(1).mean(1)
        dx = ((y[:, :, :, 1:] - y[:, :, :, :-1]).pow(2) * dx_w).flatten(1).mean(1)
        dz = ((y[:, :, :, :, 1:] - y[:, :, :, :, :-1]).pow(2) * dz_w).flatten(1).mean(1)
        loss = (dx + dy + dz) / 3.0
        return loss if reduction == "none" else loss.mean()


class SimpleNCCLoss(nn.Module):
    def forward(self, pred: torch.Tensor, target: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
        p = pred.float().flatten(1)
        t = target.float().flatten(1)
        p = p - p.mean(1, keepdim=True)
        t = t - t.mean(1, keepdim=True)
        ncc = (p * t).mean(1) / (
                p.std(1).clamp(min=1e-6) * t.std(1).clamp(min=1e-6)
        )
        loss = (1.0 - ncc).clamp(min=0.0)
        return loss if reduction == "none" else loss.mean()


class GestationalAgeBranchModulator(nn.Module):
    """Small FiLM-style modulator for intensity/deformation branch weights."""

    def __init__(
        self,
        min_age: float = 20.0,
        max_age: float = 40.0,
        default_age: float = 28.0,
        hidden_dim: int = 16,
        early_deform_bias: float = 0.35,
    ):
        super().__init__()
        self.min_age = float(min_age)
        self.max_age = float(max_age)
        self.default_age = float(default_age)
        self.early_deform_bias = float(early_deform_bias)
        self.mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, 2),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def _normalize_age(self, gestational_age: Optional[torch.Tensor], batch: int, device) -> torch.Tensor:
        if gestational_age is None:
            ga = torch.full((batch, 1), self.default_age, device=device, dtype=torch.float32)
        else:
            ga = gestational_age.to(device=device, dtype=torch.float32).view(batch, -1)[:, :1]
        span = max(self.max_age - self.min_age, 1e-6)
        return ((ga - self.min_age) / span).clamp(0.0, 1.0)

    def forward(self, gestational_age: Optional[torch.Tensor], batch: int, device):
        age_norm = self._normalize_age(gestational_age, batch, device)
        early = 1.0 - age_norm
        prior_recon = 1.0 - self.early_deform_bias * early
        prior_deform = 1.0 + self.early_deform_bias * early
        residual = 0.25 * torch.tanh(self.mlp(age_norm))
        recon_scale = (prior_recon + residual[:, 0:1]).clamp(0.25, 2.0)
        deform_scale = (prior_deform + residual[:, 1:2]).clamp(0.25, 2.0)
        norm = (recon_scale + deform_scale).clamp(min=1e-6)
        return 2.0 * recon_scale / norm, 2.0 * deform_scale / norm


class MDM(nn.Module):
    def __init__(self, encoder, decoder,
                 mask_ratio=0.6, norm_pix_loss=True,
                 loss_recon_weight=0.5, loss_warp_weight=0.5,
                 loss_smooth_weight=0.25, input_size=64,
                 ga_conditioning_cfg=None, atlas_reg_cfg=None,
                 tissue_reg_cfg=None,
                 tissue_masking_cfg=None):
        super().__init__()
        self.downsample_ratio = encoder.downsample_ratio
        self.fmap_size = input_size // self.downsample_ratio
        self.mask_ratio = mask_ratio
        self.len_keep = round(self.fmap_size ** 3 * (1 - mask_ratio))
        self.norm_pix_loss = norm_pix_loss
        self.loss_recon_weight = loss_recon_weight
        self.loss_warp_weight = loss_warp_weight
        self.loss_smooth_weight = loss_smooth_weight
        self.ga_conditioning_enabled = bool((ga_conditioning_cfg or {}).get("enabled", False))
        self.atlas_reg_enabled = bool((atlas_reg_cfg or {}).get("enabled", False))
        self.tissue_reg_enabled = bool((tissue_reg_cfg or {}).get("enabled", False))
        masking_cfg = tissue_masking_cfg or {}
        self.tissue_masking_enabled = bool(masking_cfg.get("tissue_guided", False))
        self.tissue_guidance_strength = float(masking_cfg.get("tissue_guidance_strength", 0.75))
        self.tissue_sampling_power = float(masking_cfg.get("rarity_power", 0.5))

        self.encoder = encoder
        self.decoder = decoder
        self.hierarchy = len(encoder.enc_feat_map_chs)

        self.spatial_trans = SpatialTransformer(size=(input_size,) * 3)

        # Per-sample NCC is required for gestational-age adaptive branch weights.
        self.ncc_loss = SimpleNCCLoss()
        if self.tissue_reg_enabled:
            tissue_cfg = tissue_reg_cfg or {}
            self.grad_loss = MultiTissueAdaptiveGrad3D(
                tissue_weights=tissue_cfg.get("tissue_weights", [1.0]),
                background_weight=tissue_cfg.get("background_weight", 1.0),
                boundary_weight=tissue_cfg.get("boundary_weight", 1.5),
            )
        elif self.atlas_reg_enabled:
            self.grad_loss = AtlasWeightedGrad3D(
                core_weight=(atlas_reg_cfg or {}).get("core_weight", 0.5),
                boundary_weight=(atlas_reg_cfg or {}).get("boundary_weight", 1.5),
            )
        else:
            self.grad_loss = Grad3D()
        if self.ga_conditioning_enabled:
            ga_cfg = ga_conditioning_cfg or {}
            self.branch_modulator = GestationalAgeBranchModulator(
                min_age=ga_cfg.get("min_age", 20.0),
                max_age=ga_cfg.get("max_age", 40.0),
                default_age=ga_cfg.get("default_age", 28.0),
                hidden_dim=ga_cfg.get("hidden_dim", 16),
                early_deform_bias=ga_cfg.get("early_deform_bias", 0.35),
            )
        else:
            self.branch_modulator = None

        finest_ch = encoder.enc_feat_map_chs[0]
        self.proj_intensity = nn.Conv3d(finest_ch, 1, 3, 1, 1, bias=True)
        self.proj_warp      = nn.Conv3d(finest_ch, 3, 3, 1, 1, bias=True)
        nn.init.normal_(self.proj_warp.weight, 0, 1e-5)
        nn.init.zeros_(self.proj_warp.bias)
        nn.init.normal_(self.proj_intensity.weight, 0, 1e-3)
        nn.init.zeros_(self.proj_intensity.bias)
        self.last_diagnostics = None

    def generate_mask(
        self,
        batch: int,
        device,
        mask_ratio: Optional[float] = None,
        tissue_prior: Optional[torch.Tensor] = None,
    ):
        """Generate an active-token mask, optionally balancing fetal tissues."""
        f = self.fmap_size
        ratio = self.mask_ratio if mask_ratio is None else float(mask_ratio)
        ratio = min(max(ratio, 0.0), 0.95)
        total_tokens = f ** 3
        num_masked = min(max(int(round(total_tokens * ratio)), 1), total_tokens - 1)

        if not self.tissue_masking_enabled or tissue_prior is None:
            masked_idx = torch.rand(batch, total_tokens, device=device).argsort(dim=1)[:, :num_masked]
        else:
            prior = tissue_prior.to(device=device, dtype=torch.float32)
            if prior.ndim == 4:
                prior = prior.unsqueeze(1)
            prior = F.adaptive_avg_pool3d(prior.clamp_min(0.0), output_size=(f, f, f))
            flat = prior.flatten(2)
            frequency = flat.mean(dim=2).clamp_min(1e-4)
            rarity = frequency.pow(-self.tissue_sampling_power)
            rarity = rarity / rarity.mean(dim=1, keepdim=True).clamp_min(1e-6)
            tissue_score = (flat * rarity.unsqueeze(-1)).sum(dim=1)
            tissue_score = tissue_score / tissue_score.mean(dim=1, keepdim=True).clamp_min(1e-6)
            strength = min(max(self.tissue_guidance_strength, 0.0), 1.0)
            sampling_weight = ((1.0 - strength) + strength * tissue_score).clamp_min(1e-4)
            masked_idx = torch.multinomial(sampling_weight, num_masked, replacement=False)

        active = torch.ones(batch, total_tokens, dtype=torch.bool, device=device)
        active.scatter_(1, masked_idx, False)
        return active.view(batch, 1, f, f, f)

    def forward(
        self,
        inp,
        ref,
        active_mask=None,
        amp=True,
        gestational_age: Optional[torch.Tensor] = None,
        atlas_prob: Optional[torch.Tensor] = None,
        mask_ratio: Optional[float] = None,
        tissue_prior: Optional[torch.Tensor] = None,
    ):
        # Step 1: 掩码
        if tissue_prior is None:
            tissue_prior = atlas_prob
        if active_mask is None:
            active_mask = self.generate_mask(
                inp.shape[0],
                inp.device,
                mask_ratio=mask_ratio,
                tissue_prior=tissue_prior,
            )
        dr = self.downsample_ratio
        active_pixel = (active_mask
                        .repeat_interleave(dr, 2)
                        .repeat_interleave(dr, 3)
                        .repeat_interleave(dr, 4))
        masked_inp = inp * active_pixel

        # Step 2: 编码解码（FP16 加速）
        autocast_ctx = (
            torch.amp.autocast(device_type="cuda", enabled=amp and inp.is_cuda)
            if hasattr(torch, "amp")
            else contextlib.nullcontext()
        )
        with autocast_ctx:
            feat_maps = self.encoder(masked_inp, tissue_prior=tissue_prior)
            out_feat = self.decoder(list(reversed(feat_maps)), tissue_prior=tissue_prior)

        # Step 3: 投影（强制 FP32，防止 NaN）
        out_feat = out_feat.float()
        rec  = self.proj_intensity(out_feat)
        warp = self.proj_warp(out_feat).clamp(-10.0, 10.0)  # 防止越界 NaN

        # Step 4: 重建损失（FP32）
        inp_f = inp.float()
        rec_p = self._patchify(rec)
        inp_p = self._patchify(inp_f)
        if self.norm_pix_loss:
            mean = inp_p.mean(-1, keepdim=True)
            var  = inp_p.var(-1, keepdim=True).clamp(min=1e-6).sqrt()
            inp_p = (inp_p - mean) / var
        l2 = (rec_p - inp_p).pow(2).mean(-1)
        non_active = active_mask.logical_not().int().view(inp.shape[0], -1)
        recon_per_sample = (l2 * non_active).sum(dim=1) / non_active.sum(dim=1).clamp(min=1)
        recon_loss = recon_per_sample.mean()

        # Step 5: 配准损失（FP32）
        warped = self.spatial_trans(inp_f, warp)
        warp_per_sample = self.ncc_loss(warped.float(), ref.float(), reduction="none")
        smooth_per_sample = self.grad_loss(warp, tissue_prior, reduction="none")
        warp_loss = warp_per_sample.mean()
        smooth_loss = smooth_per_sample.mean()

        # Step 6: 合并
        if self.branch_modulator is not None:
            recon_scale, deform_scale = self.branch_modulator(
                gestational_age=gestational_age,
                batch=inp.shape[0],
                device=inp.device,
            )
            recon_scale_loss = recon_scale.mean()
            deform_scale_loss = deform_scale.mean()
        else:
            recon_scale = inp.new_ones((inp.shape[0], 1))
            deform_scale = inp.new_ones((inp.shape[0], 1))
            recon_scale_loss = recon_scale.mean()
            deform_scale_loss = deform_scale.mean()

        semantic_per_sample = (
            self.loss_warp_weight * warp_per_sample
            + self.loss_smooth_weight * smooth_per_sample
        )
        total = (
            self.loss_recon_weight * recon_scale.flatten() * recon_per_sample
            + (1.0 - self.loss_recon_weight) * deform_scale.flatten() * semantic_per_sample
        ).mean()
        self.last_diagnostics = {
            "input": inp_f.detach(),
            "template": ref.float().detach(),
            "masked_input": masked_inp.float().detach(),
            "active_mask": active_pixel.detach(),
            "reconstruction": rec.detach(),
            "flow": warp.detach(),
            "warped": warped.detach(),
            "reconstruction_scale": recon_scale.detach(),
            "deformation_scale": deform_scale.detach(),
            "gestational_age": None if gestational_age is None else gestational_age.detach(),
        }
        current_mask_ratio = float(mask_ratio) if mask_ratio is not None else float(self.mask_ratio)
        return (
            total,
            recon_loss,
            smooth_loss,
            warp_loss,
            recon_scale_loss.detach(),
            deform_scale_loss.detach(),
            inp.new_tensor(current_mask_ratio),
        )

    def predict_deformation(
        self,
        inp: torch.Tensor,
        tissue_prior: Optional[torch.Tensor] = None,
        mask_ratio: Optional[float] = None,
    ) -> torch.Tensor:
        """Predict an MDM deformation field without constructing training losses.

        This inference path is used by the trusted small-sample augmentation
        module.  It retains the pretraining-time mask distribution and tissue
        guidance, while leaving all MDM parameters frozen in downstream use.
        """
        active_mask = self.generate_mask(
            inp.shape[0],
            inp.device,
            mask_ratio=mask_ratio,
            tissue_prior=tissue_prior,
        )
        dr = self.downsample_ratio
        active_pixel = (
            active_mask.repeat_interleave(dr, 2)
            .repeat_interleave(dr, 3)
            .repeat_interleave(dr, 4)
        )
        masked_input = inp * active_pixel
        feature_maps = self.encoder(masked_input, tissue_prior=tissue_prior)
        decoded = self.decoder(list(reversed(feature_maps)), tissue_prior=tissue_prior)
        return self.proj_warp(decoded.float()).clamp(-10.0, 10.0)

    def _patchify(self, x):
        p, f = self.downsample_ratio, self.fmap_size
        B, C = x.shape[:2]
        x = x.reshape(B, C, f, p, f, p, f, p)
        x = x.permute(0, 2, 4, 6, 3, 5, 7, 1).contiguous()
        return x.reshape(B, f**3, C * p**3)

    def get_config(self):
        return {
            "mask_ratio": self.mask_ratio,
            "fmap_size": self.fmap_size,
            "downsample_ratio": self.downsample_ratio,
            "hierarchy": self.hierarchy,
            "encoder.input_size": self.encoder.input_size,
            "decoder.width": self.decoder.width,
            "ga_conditioning_enabled": self.ga_conditioning_enabled,
            "atlas_reg_enabled": self.atlas_reg_enabled,
            "tissue_reg_enabled": self.tissue_reg_enabled,
            "tissue_masking_enabled": self.tissue_masking_enabled,
        }

    def state_dict_with_config(self):
        state = super().state_dict()
        state["_mdm_config"] = self.get_config()
        return state

    def load_state_dict_with_config(self, state, strict=True):
        config = state.pop("_mdm_config", None)
        result = super().load_state_dict(state, strict=strict)
        if config:
            for k, v in self.get_config().items():
                ckpt_v = config.get(k)
                if ckpt_v != v:
                    msg = f"[MDM] 配置不匹配: 当前 {k}={v}, ckpt {k}={ckpt_v}"
                    if strict:
                        raise AttributeError(msg)
                    print(msg, file=sys.stderr)
        return result

    def __repr__(self):
        return (f"\n[MDM.config]:\n{pformat(self.get_config(), indent=2)}\n"
                f"[MDM.structure]: {super().__repr__()}")
