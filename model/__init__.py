"""Model architectures, built by name from a config's `model` section."""
from torch import nn

from .cnn import CNN
from .fno import FNO
from .heuristics import SpiralFilterBank

MODELS = {"cnn": CNN, "fno": FNO}
FRONTENDS = {"spiral": SpiralFilterBank}


def build_model(cfg, in_channels, out_channels, uv_pairs=()):
    """cfg = {name, <architecture kwargs>, frontend: {name, <kwargs>} (optional)}."""
    cfg = dict(cfg)
    name, frontend = cfg.pop("name"), cfg.pop("frontend", None)
    if not frontend:
        return MODELS[name](in_channels, out_channels, **cfg)
    frontend = dict(frontend)
    front = FRONTENDS[frontend.pop("name")](uv_pairs, **frontend)
    return nn.Sequential(front, MODELS[name](in_channels + front.extra_channels, out_channels, **cfg))
