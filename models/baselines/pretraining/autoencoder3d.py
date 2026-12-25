"""Controlled plain 3-D autoencoder pretraining baseline."""

from models.baselines.pretraining.reconstruction import MaskedReconstructionPretrainer


class Autoencoder3DPretrainer(MaskedReconstructionPretrainer):
    """Reconstruct the complete input without masking or deformation objectives."""

    def __init__(self, encoder, decoder, mask_ratio=0.0, norm_pix_loss=True):
        super().__init__(
            encoder=encoder,
            decoder=decoder,
            method="autoencoder3d",
            mask_ratio=mask_ratio,
            norm_pix_loss=norm_pix_loss,
        )


def build_autoencoder3d(encoder, decoder, config):
    return Autoencoder3DPretrainer(
        encoder,
        decoder,
        norm_pix_loss=bool(config.get("model", {}).get("norm_pix_loss", True)),
    )
