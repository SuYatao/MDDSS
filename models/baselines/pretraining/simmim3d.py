"""Controlled block-masked 3-D SimMIM baseline using the common backbone."""

from models.baselines.pretraining.reconstruction import MaskedReconstructionPretrainer


class SimMIM3DPretrainer(MaskedReconstructionPretrainer):
    def __init__(self, encoder, decoder, mask_ratio=0.65, norm_pix_loss=True):
        super().__init__(
            encoder=encoder,
            decoder=decoder,
            method="simmim3d",
            mask_ratio=mask_ratio,
            norm_pix_loss=norm_pix_loss,
        )


def build_simmim3d(encoder, decoder, config):
    model_cfg = config.get("model", {})
    return SimMIM3DPretrainer(
        encoder,
        decoder,
        mask_ratio=float(model_cfg.get("mask_ratio", 0.65)),
        norm_pix_loss=bool(model_cfg.get("norm_pix_loss", True)),
    )
