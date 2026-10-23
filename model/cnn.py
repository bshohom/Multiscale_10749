"""Fully convolutional CNN baseline (keeps the input resolution)."""
from torch import nn

from .blocks import ACTIVATIONS, NORMS, ResidualStack


def conv_block(width, kernel_size, dilation, norm, act):
    pad = dilation * (kernel_size // 2)
    return nn.Sequential(
        nn.Conv2d(width, width, kernel_size, padding=pad, dilation=dilation, padding_mode="reflect"),
        NORMS[norm](width), ACTIVATIONS[act](),
        nn.Conv2d(width, width, kernel_size, padding=pad, dilation=dilation, padding_mode="reflect"),
        NORMS[norm](width),
    )


class CNN(ResidualStack):
    """Residual CNN. Receptive field = 1 + 2 * depth * dilation * (kernel_size - 1) px (3 km each)."""

    def __init__(self, in_channels, out_channels, width=32, depth=4, kernel_size=3, dilation=1,
                 norm="group", act="gelu"):
        super().__init__(in_channels, out_channels, width, depth,
                         lambda: conv_block(width, kernel_size, dilation, norm, act), act)
