"""V1 shared four-stage encoder and decoder."""
from encoder import DenseEncoder
from decoder import UNetDecoder
from models.unet_encoder import build_unet_encoder


def build_encoder(config):
    model = config["model"]
    if model.get("model_type", "unet") != "unet":
        raise ValueError("V1 uses the shared UNet backbone")
    size = model.get("input_size", 64)
    cnn = build_unet_encoder(input_size=size, channels=model["unet_channels"])
    return DenseEncoder(cnn=cnn, input_size=size)


def build_decoder(config, enc_channels):
    return UNetDecoder(enc_channels=enc_channels)
