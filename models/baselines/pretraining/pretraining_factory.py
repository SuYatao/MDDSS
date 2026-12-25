"""Unified selector for all innovation-one comparison pretraining methods."""

import copy

from decoder import UNetDecoder
from models import build_encoder
from models.baselines.pretraining.autoencoder3d import build_autoencoder3d
from models.baselines.pretraining.mae3d import build_mae3d
from models.baselines.pretraining.moco3d import build_moco3d
from models.baselines.pretraining.models_genesis_adapter import build_models_genesis_adapter
from models.baselines.pretraining.simmim3d import build_simmim3d
from models.baselines.pretraining.transvw_adapter import build_transvw_adapter


PRETRAINING_METHODS = (
    "mdm",
    "autoencoder3d",
    "mae3d",
    "simmim3d",
    "moco3d",
    "models_genesis",
    "transvw",
)


def build_pretraining_baseline(config):
    method = str(config.get("pretraining", {}).get("method", "mdm")).lower()
    if method not in {"autoencoder3d", "mae3d", "simmim3d", "moco3d", "models_genesis", "transvw"}:
        raise ValueError(
            f"Unknown pretraining comparison method {method!r}; choices={PRETRAINING_METHODS}"
        )
    controlled = copy.deepcopy(config)
    encoder = build_encoder(controlled)
    if method == "moco3d":
        return build_moco3d(encoder, controlled)
    from models.build import build_decoder

    decoder = build_decoder(controlled, enc_channels=encoder.enc_feat_map_chs)
    if method == "models_genesis":
        return build_models_genesis_adapter(encoder, decoder, controlled)
    if method == "transvw":
        return build_transvw_adapter(encoder, decoder, controlled)
    builders = {
        "autoencoder3d": build_autoencoder3d,
        "mae3d": build_mae3d,
        "simmim3d": build_simmim3d,
    }
    return builders[method](encoder, decoder, controlled)
