"""MDDSS shared backbone and seven-tissue segmentation heads."""
import copy
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from decoder import UNetDecoder
from models.build import build_decoder, build_encoder


class FetalBrainMultiTissueSegNet(nn.Module):
    """MDM-initialisable multi-tissue segmentation network."""

    def __init__(self, config: Dict):
        super().__init__()
        local_config = copy.deepcopy(config)
        seg_cfg = config.get("segmentation", {})
        self.num_tissues = int(seg_cfg.get("num_tissues", 8))

        self.encoder = build_encoder(local_config)
        self.decoder = build_decoder(
            local_config,
            enc_channels=self.encoder.enc_feat_map_chs,
        )
        finest_channels = self.encoder.enc_feat_map_chs[0]
        self.preliminary_head = nn.Conv3d(finest_channels, self.num_tissues, kernel_size=1)
        self.base_flow_head = nn.Conv3d(finest_channels, 3, kernel_size=3, padding=1)

        self.segmentation_head = nn.Sequential(
            nn.Conv3d(finest_channels, finest_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(finest_channels, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(finest_channels, self.num_tissues, kernel_size=1),
        )
        nn.init.normal_(self.base_flow_head.weight, mean=0.0, std=1e-5)
        nn.init.zeros_(self.base_flow_head.bias)

    def forward(
        self,
        image: torch.Tensor,
        deformation_field: Optional[torch.Tensor] = None,
        tissue_prior: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        anatomical_maps = self.encoder(image, tissue_prior=tissue_prior)
        anatomical_feature = self.decoder(list(reversed(anatomical_maps)), tissue_prior=tissue_prior)

        auxiliary_logits = self.preliminary_head(anatomical_feature)
        tissue_probability = torch.softmax(auxiliary_logits, dim=1)
        base_flow = self.base_flow_head(anatomical_feature) if deformation_field is None else deformation_field
        aligned_feature = anatomical_feature
        logits = self.segmentation_head(aligned_feature)
        output = {
            "logits": logits,
            "segmentation": logits,
            "aux_logits": auxiliary_logits,
            "tissue_probability": tissue_probability,
            "deformation": base_flow,
            "tissue_flows": None,
        }
        if not self.training:
            # Evaluation-only exporters reduce these channel-wise before saving.
            # Avoid retaining three decoder tensors during memory-constrained training.
            output.update(
                {
                    "anatomical_feature": anatomical_feature,
                    "aligned_feature": aligned_feature,
                }
            )
        return output

    def load_mdm_pretrained(self, checkpoint_path: str) -> Dict[str, object]:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        state = dict(checkpoint.get("model", checkpoint))
        state.pop("_mdm_config", None)
        # The official MoCo-v3 adapter keeps the shared convolutional encoder
        # under its published base-encoder hierarchy. Expose those weights to
        # the same downstream encoder used by all controlled comparisons.
        moco_prefix = "official_moco.base_encoder.encoder."
        for key, value in tuple(state.items()):
            if key.startswith(moco_prefix):
                state.setdefault("encoder." + key[len(moco_prefix) :], value)
        transferred_flow = 0
        for parameter in ("weight", "bias"):
            mdm_key = f"proj_warp.{parameter}"
            segmenter_key = f"base_flow_head.{parameter}"
            if mdm_key in state and state[mdm_key].shape == self.state_dict()[segmenter_key].shape:
                state[segmenter_key] = state[mdm_key]
                transferred_flow += 1
        compatible = {
            key: value
            for key, value in state.items()
            if key in self.state_dict() and self.state_dict()[key].shape == value.shape
        }
        result = self.load_state_dict(compatible, strict=False)
        loaded_keys = tuple(sorted(compatible.keys()))
        return {
            "checkpoint": checkpoint_path,
            "loaded": len(compatible),
            "loaded_keys": loaded_keys,
            "encoder_parameters_loaded": sum(key.startswith("encoder.") for key in loaded_keys),
            "decoder_parameters_loaded": sum(key.startswith("decoder.") for key in loaded_keys),
            "mdm_flow_parameters_loaded": transferred_flow,
            "missing": len(result.missing_keys),
            "unexpected": len(result.unexpected_keys),
        }


class MultiTissueSegmentationLoss(nn.Module):
    """Cross-entropy + class-balanced soft Dice + auxiliary supervision."""

    def __init__(
        self,
        num_tissues: int,
        class_weights: Optional[torch.Tensor] = None,
        dice_weight: float = 1.0,
        ce_weight: float = 1.0,
        auxiliary_weight: float = 0.3,
        include_background: bool = False,
    ):
        super().__init__()
        self.num_tissues = int(num_tissues)
        self.dice_weight = float(dice_weight)
        self.ce_weight = float(ce_weight)
        self.auxiliary_weight = float(auxiliary_weight)
        self.include_background = bool(include_background)
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.class_weights = None

    def _dice_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probability = torch.softmax(logits.float(), dim=1)
        one_hot = F.one_hot(target, num_classes=self.num_tissues).permute(0, 4, 1, 2, 3).float()
        dims = (0, 2, 3, 4)
        intersection = (probability * one_hot).sum(dim=dims)
        denominator = (probability + one_hot).sum(dim=dims)
        dice = (2.0 * intersection + 1e-5) / (denominator + 1e-5)
        if not self.include_background and dice.numel() > 1:
            dice = dice[1:]
        return 1.0 - dice.mean()

    def forward(self, output: Dict[str, torch.Tensor], target: torch.Tensor) -> Dict[str, torch.Tensor]:
        if target.ndim == 5 and target.size(1) == 1:
            target = target[:, 0]
        target = target.long()
        logits = output["logits"]
        ce = F.cross_entropy(logits.float(), target, weight=self.class_weights)
        dice = self._dice_loss(logits, target)
        auxiliary = F.cross_entropy(output["aux_logits"].float(), target, weight=self.class_weights)
        total = self.ce_weight * ce + self.dice_weight * dice + self.auxiliary_weight * auxiliary
        return {"loss": total, "ce_loss": ce, "dice_loss": dice, "aux_loss": auxiliary}


def build_fetal_brain_segmentation_model(config: Dict) -> FetalBrainMultiTissueSegNet:
    return FetalBrainMultiTissueSegNet(config)
