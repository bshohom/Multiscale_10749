"""Classifier over several co-located channels that come on different grids.

Every channel covers the same ground footprint but at its own resolution. Each gets its own stem,
whose stride brings it to a common grid (4 km: 96 px for SEVIR's 384 km patch); the stem outputs are
concatenated and go through a shared trunk.

    channel -> [upsample] -> stem (stride to 4 km) --+
    channel -> [upsample] -> stem (stride to 4 km) --+-- concat -> trunk -> pool -> [features, present flags] -> logit
    ...

Missing channels. forward() takes a `present` mask per channel. A missing channel's stem output is
zeroed and the head sees the present flags, so one model handles events that lack, say, radar.
During training `channel_dropout` also hides present channels at random (never the first one),
which keeps the model from leaning on a channel that is not always there.

family = "plain"    ordinary 3 x 3 convolutions
         "hermite"  Hermite-Gaussian basis filters at one scale (model/scale_steerable.py)
         "ses"      the same basis at several scales (scale-equivariant); about 5x the compute
For the steerable families a stem's filter width is set in km, so the filters have the same
physical size on every grid.

    python model/multichannel.py      # shape and missing-channel self-test
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .scale_steerable import ScalePool, SESConvHH, SESConvZ2H, default_scales
except ImportError:  # run as a script
    from scale_steerable import ScalePool, SESConvHH, SESConvZ2H, default_scales

# stride: native grid -> common grid, after an optional bilinear upsample. sigma: filter width
# multiplier for the steerable families (px on the stem's input grid, relative to the 2 km grid).
SEVIR_CHANNELS = {
    "ir107": dict(stride=2, upsample=1, sigma=1.0),  # 192 px, 2 km
    "ir069": dict(stride=2, upsample=1, sigma=1.0),  # 192 px, 2 km
    "vil": dict(stride=4, upsample=1, sigma=2.0),    # 384 px, 1 km
    "lght": dict(stride=1, upsample=2, sigma=1.0),   # 48 px, 8 km -> 96 px
}
FAMILIES = ("plain", "hermite", "ses")


class MultiChannelClassifier(nn.Module):
    """forward(x, present=None) -> (N,) logits.

    x: {channel: (N, C, H, W)}; present: {channel: (N,) bool}, default all present.
    channels: {name: dict(stride, upsample, sigma[, in_channels])}, in a fixed order; the first is
    treated as always available.
    """

    def __init__(self, channels=None, family="hermite", stem_width=16, widths=(32, 32), dropout=0.2,
                 channel_dropout=0.15, order=3, sigma0=None):
        super().__init__()
        if family not in FAMILIES:
            raise ValueError(f"family must be one of {FAMILIES}, got {family!r}")
        self.spec = dict(SEVIR_CHANNELS if channels is None else channels)
        self.names, self.family, self.channel_dropout = list(self.spec), family, channel_dropout
        self.steerable = family != "plain"
        scales = default_scales(4, 2.0) if family == "ses" else (1.0,)
        if sigma0 is None:
            sigma0 = 1.0 if family == "ses" else 2.0 ** 0.5
        norm = nn.BatchNorm3d if self.steerable else nn.BatchNorm2d

        def block(cin, cout, stride, first, sigma=1.0):
            if self.steerable:
                conv = (SESConvZ2H if first else SESConvHH)(cin, cout, scales, order, sigma0 * sigma, stride, bias=False)
                return [conv, norm(cout), nn.ReLU()]
            layers = []
            while stride > 2:  # plain 3 x 3: reach large strides with stride-2 steps
                layers += [nn.Conv2d(cin, cout, 3, 2, 1, bias=False), norm(cout), nn.ReLU()]
                cin, stride = cout, stride // 2
            return layers + [nn.Conv2d(cin, cout, 3, stride, 1, bias=False), norm(cout), nn.ReLU()]

        self.stems = nn.ModuleDict({
            name: nn.Sequential(*block(s.get("in_channels", 1), stem_width, s["stride"], True, s.get("sigma", 1.0)))
            for name, s in self.spec.items()})
        trunk, c = [], stem_width * len(self.names)
        for w in widths:
            trunk += block(c, w, 2, False)
            c = w
        self.trunk = nn.Sequential(*trunk)
        self.pool = ScalePool() if self.steerable else nn.Identity()
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(c + len(self.names), 1))

    def forward(self, x, present=None):
        n = next(iter(x.values())).shape[0]
        dev = next(iter(x.values())).device
        flags = torch.stack([torch.ones(n, dtype=torch.bool, device=dev) if present is None else present[k].to(dev)
                             for k in self.names], 1)
        if self.training and self.channel_dropout > 0 and len(self.names) > 1:
            drop = torch.rand(flags.shape, device=dev) < self.channel_dropout
            drop[:, 0] = False
            flags = flags & ~drop
        feats = []
        for j, name in enumerate(self.names):
            v, up = x[name], self.spec[name].get("upsample", 1)
            if up != 1:
                v = F.interpolate(v, scale_factor=up, mode="bilinear", align_corners=False)
            f = self.stems[name](v)
            feats.append(f * flags[:, j].to(f.dtype).view(n, *([1] * (f.ndim - 1))))
        sizes = {tuple(f.shape[-2:]) for f in feats}
        if len(sizes) != 1:
            raise ValueError(f"stems do not land on a common grid: {sorted(sizes)}")
        h = self.pool(self.trunk(torch.cat(feats, 1))).mean((-2, -1))
        return self.head(torch.cat([h, flags.to(h.dtype)], 1))[:, 0]


if __name__ == "__main__":
    torch.manual_seed(0)
    sizes = {"ir107": 192, "ir069": 192, "vil": 384, "lght": 48}
    x = {k: torch.randn(4, 1, s, s) for k, s in sizes.items()}
    present = {k: torch.ones(4, dtype=torch.bool) for k in sizes}
    for family in FAMILIES:
        for names in (["ir107"], list(sizes)):
            net = MultiChannelClassifier({k: SEVIR_CHANNELS[k] for k in names}, family=family).eval()
            sub = {k: x[k] for k in names}
            with torch.no_grad():
                y = net(sub, {k: present[k] for k in names})
                line = f"{family:<8} {len(names)} channel(s)  {sum(p.numel() for p in net.parameters()):>6} params  out {tuple(y.shape)}"
                if len(names) > 1:
                    # a missing channel's values must not matter
                    miss = dict(present, vil=torch.zeros(4, dtype=torch.bool))
                    a = net(sub, miss)
                    b = net(dict(sub, vil=torch.randn(4, 1, 384, 384)), miss)
                    line += f"  missing-channel invariance: {bool(torch.allclose(a, b, atol=1e-5))}"
            print(line)
