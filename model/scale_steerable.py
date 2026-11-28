"""Scale-equivariant steerable convolutions (after Sosnovik, Szmaja & Smeulders, 2020).

Every filter is a learned linear combination of a fixed basis of Hermite-Gaussian functions

    psi_ab(x, y; sigma) = He_a(x / sigma) He_b(y / sigma) exp(-(x^2 + y^2) / (2 sigma^2)) / sigma^2,   a + b <= order

and the *same* coefficients are used at every scale sigma_s = sigma0 * scales[s]. A filter at a
larger scale is therefore the same shape, stretched; nothing is resampled. Feature maps carry an
extra scale axis, (N, C, S, H, W), and magnifying the input by scales[j + 1] / scales[j] moves the
response one step along that axis (and magnifies it), up to discretisation error. The 1 / sigma^2
factor makes the response to a stretched pattern equal, not just proportional.

    SESConvZ2H   image (N, C, H, W)       -> (N, C', S, H', W')    first layer
    SESConvHH    (N, C, S, H, W)          -> (N, C', S, H', W')    same filter at each scale, no
                                                                    mixing between scales
    ScalePool    (N, C, S, H, W)          -> (N, C, H, W)          max over scale: scale-invariant

With scales=(1.0,) the layers reduce to an ordinary convolution whose filters are restricted to the
Hermite-Gaussian basis; that is the control for "does the scale axis help?".

    python model/scale_steerable.py      # equivariance self-test
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def default_scales(n=4, max_scale=2.0):
    """n scales, geometrically spaced from 1 to max_scale."""
    return tuple(max_scale ** (i / (n - 1)) for i in range(n)) if n > 1 else (1.0,)


def hermite_basis(size, scales, order=3, sigma0=1.0):
    """(S, B, size, size) float32, B = (order + 1)(order + 2) / 2.

    Each basis function is divided by its L2 norm at the smallest scale; the factor is shared by
    all scales, so the scale covariance is kept.
    """
    if size % 2 == 0:
        raise ValueError(f"size must be odd, got {size}")
    c = torch.arange(size, dtype=torch.float64) - size // 2
    out = []
    for s in scales:
        sigma = sigma0 * s
        u = c / sigma
        he = [torch.ones_like(u), u]
        for n in range(1, order):
            he.append(u * he[n] - n * he[n - 1])  # probabilists' Hermite recurrence
        g = torch.exp(-u**2 / 2) / sigma
        one_d = [h * g for h in he[: order + 1]]
        out.append(torch.stack([torch.outer(one_d[a], one_d[b])  # rows = y, cols = x
                                for a in range(order + 1) for b in range(order + 1 - a)]))
    basis = torch.stack(out)
    norm = basis[0].pow(2).sum((-2, -1)).sqrt()
    return (basis / norm[None, :, None, None]).float()


def kernel_size_for(scales, order=3, sigma0=1.0):
    """Odd size holding the largest-scale basis (about 4 sigma on each side)."""
    return 2 * math.ceil(4 * sigma0 * max(scales)) + 1


class _SESConv(nn.Module):
    def __init__(self, in_channels, out_channels, scales, order=3, sigma0=1.0, stride=1, bias=True):
        super().__init__()
        self.scales, self.stride = tuple(scales), stride
        self.size = kernel_size_for(scales, order, sigma0)
        basis = hermite_basis(self.size, scales, order, sigma0)
        self.register_buffer("basis", basis)
        n_basis = basis.shape[1]
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, n_basis))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

    def filters(self):
        """(S, out, in, k, k): the learned filter at every scale."""
        return torch.einsum("oib,sbhw->soihw", self.weight, self.basis.to(self.weight.dtype))

    def extra_repr(self):
        o, i, b = self.weight.shape
        return f"{i}, {o}, basis={b}, kernel={self.size}, scales={[round(s, 2) for s in self.scales]}, stride={self.stride}"


class SESConvZ2H(_SESConv):
    def forward(self, x):
        k = self.filters()
        s, o = k.shape[:2]
        y = F.conv2d(x, k.flatten(0, 1), stride=self.stride, padding=self.size // 2)
        y = y.unflatten(1, (s, o)).transpose(1, 2)
        return y if self.bias is None else y + self.bias[None, :, None, None, None]


class SESConvHH(_SESConv):
    def forward(self, x):
        k = self.filters()
        s, o = k.shape[:2]
        if x.shape[2] != s:
            raise ValueError(f"expected {s} scales, got {x.shape[2]}")
        x = x.transpose(1, 2).flatten(1, 2)  # (N, S * C, H, W)
        y = F.conv2d(x, k.flatten(0, 1), stride=self.stride, padding=self.size // 2, groups=s)
        y = y.unflatten(1, (s, o)).transpose(1, 2)
        return y if self.bias is None else y + self.bias[None, :, None, None, None]


class ScalePool(nn.Module):
    def forward(self, x):
        return x.amax(2)


class SESClassifier(nn.Module):
    """Small scale-equivariant CNN: stride-2 steerable conv blocks, max over scale, global average,
    linear head. Returns one logit per image."""

    def __init__(self, in_channels=1, widths=(16, 32, 32), scales=None, order=3, sigma0=1.0, dropout=0.2):
        super().__init__()
        scales = default_scales() if scales is None else tuple(scales)
        layers, c = [], in_channels
        for i, w in enumerate(widths):
            conv = SESConvZ2H if i == 0 else SESConvHH
            layers += [conv(c, w, scales, order, sigma0, stride=2, bias=False), nn.BatchNorm3d(w), nn.ReLU()]
            c = w
        self.features = nn.Sequential(*layers)
        self.pool = ScalePool()
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(c, 1))

    def forward(self, x):
        return self.head(self.pool(self.features(x)).mean((-2, -1)))[:, 0]


class PlainClassifier(nn.Module):
    """The same layout with ordinary k x k convolutions."""

    def __init__(self, in_channels=1, widths=(16, 32, 32), kernel_size=3, dropout=0.2):
        super().__init__()
        layers, c = [], in_channels
        for w in widths:
            layers += [nn.Conv2d(c, w, kernel_size, stride=2, padding=kernel_size // 2, bias=False),
                       nn.BatchNorm2d(w), nn.ReLU()]
            c = w
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(c, 1))

    def forward(self, x):
        return self.head(self.features(x).mean((-2, -1)))[:, 0]


# ----------------------------------------------------------------------------- self-test

def _smooth_field(n, size, seed=0):
    """Band-limited random fields, so resampling them is accurate."""
    g = torch.Generator().manual_seed(seed)
    f = torch.fft.rfft2(torch.randn(n, 1, size, size, generator=g, dtype=torch.float64))
    ky = torch.fft.fftfreq(size)[:, None]
    kx = torch.fft.rfftfreq(size)[None, :]
    f = f * torch.exp(-(kx**2 + ky**2) / (2 * 0.03**2))
    x = torch.fft.irfft2(f, s=(size, size))
    return x / x.std()


def equivariance_error(layer, x, step=1):
    """Magnify x by scales[step] / scales[0] and compare with the response shifted `step` along the
    scale axis. Returns (error with the shift, error without it), each relative to the response norm.
    """
    scales = layer.scales
    ratio = scales[step] / scales[0]
    size = x.shape[-1]
    big = round(size * ratio)
    xs = F.interpolate(x, size=(big, big), mode="bicubic", align_corners=False)
    y, ys = layer(x), layer(xs)
    up = F.interpolate(y.flatten(1, 2), size=(big, big), mode="bicubic", align_corners=False).unflatten(1, y.shape[1:3])
    m = layer.size  # ignore the border, where zero padding differs
    crop = lambda t: t[..., m:-m, m:-m]
    n_s = len(scales) - step
    ref = crop(up[:, :, :n_s])
    with_shift = (crop(ys[:, :, step:]) - ref).norm() / ref.norm()
    without = (crop(ys[:, :, :n_s]) - ref).norm() / ref.norm()
    return float(with_shift), float(without)


if __name__ == "__main__":
    torch.manual_seed(0)
    x = _smooth_field(4, 160)
    print("relative error of 'magnify input == shift along scale axis' (lower is better)")
    print(f"{'sigma0':>7} {'order':>6} {'kernel':>7} {'with shift':>11} {'no shift':>9}")
    for sigma0 in (1.0, 1.5):
        for order in (2, 3):
            layer = SESConvZ2H(1, 8, default_scales(), order=order, sigma0=sigma0, bias=False).double()
            with torch.no_grad():
                a, b = equivariance_error(layer, x)
            print(f"{sigma0:>7} {order:>6} {layer.size:>7} {a:>11.4f} {b:>9.4f}")
    net = SESClassifier()
    print("SESClassifier params:", sum(p.numel() for p in net.parameters()),
          "| plain 3x3:", sum(p.numel() for p in PlainClassifier().parameters()),
          "| plain 7x7:", sum(p.numel() for p in PlainClassifier(kernel_size=7).parameters()))
    print("forward:", tuple(net(torch.randn(2, 1, 192, 192)).shape))
