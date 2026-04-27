"""Model registry."""

from bioe_denoise.dl.models.deepfilter import DeepFilter
from bioe_denoise.dl.models.drnn import DRNN
from bioe_denoise.dl.models.fcn_dae import FCNDenoisingAE
from bioe_denoise.dl.models.unet1d import UNet1D


MODELS = {
    "fcn_dae": FCNDenoisingAE,
    "unet1d": UNet1D,
    "deepfilter": DeepFilter,
    "drnn": DRNN,
}


def build_model(name: str, **kwargs):
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choices: {sorted(MODELS)}")
    return MODELS[name](**kwargs)
