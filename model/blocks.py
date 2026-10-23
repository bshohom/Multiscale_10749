"""Pieces shared by the baselines: lookups and the lift -> residual blocks -> project skeleton."""
from torch import nn

ACTIVATIONS = {"gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU, "tanh": nn.Tanh}
NORMS = {
    "none": lambda ch: nn.Identity(),
    "batch": nn.BatchNorm2d,
    "group": lambda ch: nn.GroupNorm(min(8, ch), ch),
    "instance": lambda ch: nn.InstanceNorm2d(ch, affine=True),
}


class ResidualStack(nn.Module):
    """1x1 lift to `width` channels, `depth` residual blocks h <- h + block(h), 1x1 MLP projection.

    The CNN and FNO baselines differ only in `make_block`, so width/depth ablations compare like for like.
    """

    def __init__(self, in_channels, out_channels, width, depth, make_block, act="gelu"):
        super().__init__()
        self.lift = nn.Conv2d(in_channels, width, 1)
        self.blocks = nn.ModuleList(make_block() for _ in range(depth))
        self.project = nn.Sequential(nn.Conv2d(width, 2 * width, 1), ACTIVATIONS[act](),
                                     nn.Conv2d(2 * width, out_channels, 1))

    def body(self, h):
        for block in self.blocks:
            h = h + block(h)
        return h

    def forward(self, x):
        return self.project(self.body(self.lift(x)))
