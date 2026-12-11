"""U-Net nowcasters whose convolutions come from one of three families.

    plain     ordinary 3 x 3 convolutions: the SEVIR U-Net baseline (Veillette et al. 2020)
    hermite   every filter is a learned combination of Hermite-Gaussian basis functions at one scale
              (structured receptive fields, Jacobsen et al. 2016): smooth, band-limited filters
    ses       the same basis at several scales with shared coefficients, so features carry a scale
              axis and magnifying the input shifts them along it (Sosnovik et al. 2020)

Everything else (depth, widths, normalisation, pooling, skips, head, loss) is identical, so a
comparison isolates the filter family. With the same widths the three have nearly the same number of
parameters (9 weights per filter for plain, 10 for the order-3 Hermite basis).

Two further families, built by build():

    spiral    the plain U-Net, with |response| of a learnable log-spiral wavelet bank
              (Kernel/log_spiral_bank.py: psi = w(r) r^-2 exp(i(m theta + k ln r)), m = 0-4 arms, both
              handednesses) to the latest input frame appended as extra input channels. The
              magnitudes are invariant to rotating and rescaling a pattern inside the window, so this
              tests whether explicit spiral/ring structure adds information the 3 x 3 filters miss.
    fno       a Fourier neural operator (Li et al. 2021; model/fno.py): the global, resolution-agnostic
              counterpart to the local U-Net, at about the same parameter count.

Input (N, 13, 384, 384) VIL / 255 -> average-pooled by `down` -> U-Net -> 12 frames -> bilinear
upsampling back to 384 x 384. Output is unconstrained during training (MSE loss) and clamped to
[0, 1] by predict().

    python -m nowcast.models      # shapes, parameter counts, timing
"""
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.fno import FNO
from model.scale_steerable import SESConvHH, SESConvZ2H, default_scales

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Kernel"))
from log_spiral_bank import LogSpiralBank, default_spec  # noqa: E402

UNET_FAMILIES = ("plain", "hermite", "ses")
FAMILIES = UNET_FAMILIES + ("spiral", "fno", "earthformer", "hybrid")

# Official Earthformer code (github.com/amazon-science/earth-forecasting-transformer, Apache-2.0), cloned
# beside this repo and imported in place: pip-installing it would pull its old pinned dependencies.
EARTHFORMER = Path(os.environ.get("EARTHFORMER_REPO",
                                  Path(__file__).resolve().parents[2] / "earth-forecasting-transformer"))


def run_prefix(family):
    """Run-name stem: unet-<family> for the U-Nets (spiral included: it is a plain U-Net), else the family."""
    return family if family in ("fno", "earthformer") else f"unet-{family}"


class _Predict:
    @torch.no_grad()
    def predict(self, x_uint8):
        """(N, 13, H, W) uint8 or 0-255 floats -> (N, 12, H, W) in pixel units, clamped to 0-255."""
        return (self(x_uint8.float() / 255.0).clamp(0, 1) * 255.0).float()


class SpiralFeatures(nn.Module):
    """|log-spiral wavelet response| of the latest input frame, (N, n_kernels, H, W).

    Bank: default_spec (m = 0-4, pitches 20 and 45 deg; m = 0 blob and rings) plus the mirror-image
    kernel of every m >= 1, 18 kernels of `size` px, each starting where its spiral is resolvable on
    the grid. k (pitch), r_in and r_out are learned with the rest of the network. Computed in float32.
    """

    def __init__(self, size=33):
        super().__init__()
        spec = default_spec()
        spec = spec + [(m, -k) for m, k in spec if m > 0]
        self.bank = LogSpiralBank(size, spec=spec, r_in="nyquist").float()
        self.n = len(spec)

    def forward(self, x):
        with torch.autocast("cuda", enabled=False):
            return self.bank(x[:, -1:].float()).abs()


class FNONowcaster(_Predict, nn.Module):
    """Input pooled by `down`, residual FNO on the coarse grid, output upsampled: same I/O as UNet."""

    def __init__(self, family="fno", in_len=13, out_len=12, width=32, depth=4, modes=12, padding=8, down=2):
        super().__init__()
        self.family, self.down = family, down
        self.net = FNO(in_len, out_len, width=width, depth=depth, modes=modes, padding=padding, norm="none")

    def forward(self, x):
        size = x.shape[-2:]
        if self.down > 1:
            x = F.avg_pool2d(x, self.down)
        y = self.net(x)
        return F.interpolate(y, size=size, mode="bilinear", align_corners=False) if self.down > 1 else y


class EarthformerNowcaster(_Predict, nn.Module):
    """Earthformer (Gao et al. 2022), built from its released SEVIR config (cfg_sevir.yaml) with only the widths
    changed: `base_units` (transformer width, published 128) and `stem` (channels of the three conv + patch-merge
    downsampling stages, published [16, 64, 128]; the last must equal base_units). It reads the full 384 x 384
    input, since its own stem downsamples by 12. Published widths give 8.66 M parameters; (64, [8, 32, 64]),
    every width halved, gives 2.18 M."""

    def __init__(self, family="earthformer", base_units=128, stem=(16, 64, 128)):
        super().__init__()
        import yaml
        if str(EARTHFORMER / "src") not in sys.path:
            sys.path.insert(0, str(EARTHFORMER / "src"))
        from earthformer.cuboid_transformer.cuboid_transformer import CuboidTransformerModel
        cfg = yaml.safe_load(open(EARTHFORMER / "scripts/cuboid_transformer/sevir/cfg_sevir.yaml"))["model"]
        cfg.update(base_units=base_units, initial_downsample_stack_conv_dim_list=list(stem))
        cfg.setdefault("block_units", None)
        nb = len(cfg["enc_depth"])
        patterns = dict(enc_attn_patterns=[cfg.pop("self_pattern")] * nb,
                        dec_self_attn_patterns=[cfg.pop("cross_self_pattern")] * nb,
                        dec_cross_attn_patterns=[cfg.pop("cross_pattern")] * nb)
        self.family = family
        self.net = CuboidTransformerModel(**cfg, **patterns)

    def forward(self, x):
        return self.net(x.unsqueeze(-1)).squeeze(-1)  # (N, T, H, W) <-> Earthformer's NTHWC layout


class HybridUNet(_Predict, nn.Module):
    """Optical flow + learned correction. Input (N, 12 + 13, H, W): the optical-flow forecast (nowcast/optflow_cache.py)
    followed by the 13 observed frames, so the last channel is still the latest observation (which the spiral features
    read). Output = optical-flow forecast + U-Net(all 25 channels). The U-Net's output layer starts at zero, so before
    training the model is exactly optical flow (a warm start), and it learns growth, decay and motion errors."""

    def __init__(self, family="hybrid", base="plain", in_len=13, out_len=12, **kw):
        super().__init__()
        self.family, self.out_len = family, out_len
        self.net = UNet(base, in_len=out_len + in_len, out_len=out_len, **kw)
        nn.init.zeros_(self.net.head.weight)
        nn.init.zeros_(self.net.head.bias)

    def forward(self, x):
        return x[:, :self.out_len] + self.net(x)


def build(family="plain", **kw):
    """Model for a family name; the keyword arguments are stored in checkpoints as model_args."""
    if family == "fno":
        return FNONowcaster(family, **kw)
    if family == "earthformer":
        return EarthformerNowcaster(family, **kw)
    if family == "hybrid":
        return HybridUNet(family, **kw)
    return UNet(family, **kw)


def needs_optflow(model_args):
    """True if the model takes the cached optical-flow forecast as extra input channels."""
    return model_args.get("family") == "hybrid"


def _spatial(fn, x):
    """Apply a 2D op to a 4D (N, C, H, W) or 5D (N, C, S, H, W) tensor."""
    if x.ndim == 4:
        return fn(x)
    n, c, s = x.shape[:3]
    y = fn(x.reshape(n, c * s, *x.shape[3:]))
    return y.reshape(n, c, s, *y.shape[-2:])


class HermiteConv2d(nn.Module):
    """Single-scale Hermite-basis convolution with a 4D interface."""

    def __init__(self, cin, cout, sigma0, order):
        super().__init__()
        self.conv = SESConvZ2H(cin, cout, (1.0,), order, sigma0, bias=False)

    def forward(self, x):
        return self.conv(x)[:, :, 0]


class UNet(_Predict, nn.Module):
    def __init__(self, family="plain", in_len=13, out_len=12, widths=(32, 64, 128, 256), down=2,
                 order=3, sigma0=0.8, n_scales=3, max_scale=2.0, groups=8, spiral_size=33):
        super().__init__()
        if family not in UNET_FAMILIES + ("spiral",):
            raise ValueError(f"family must be one of {FAMILIES}, got {family!r}")
        self.family, self.down = family, down
        self.spiral = SpiralFeatures(spiral_size) if family == "spiral" else None
        if self.spiral is not None:
            in_len += self.spiral.n
            family = "plain"
        scales = default_scales(n_scales, max_scale)
        first = [True]

        def conv(cin, cout):
            if family == "plain":
                return nn.Conv2d(cin, cout, 3, padding=1, bias=False)
            if family == "hermite":
                return HermiteConv2d(cin, cout, sigma0, order)
            lift = first[0]
            first[0] = False
            return (SESConvZ2H if lift else SESConvHH)(cin, cout, scales, order, sigma0, bias=False)

        def block(cin, cout):
            return nn.Sequential(conv(cin, cout), nn.GroupNorm(groups, cout), nn.GELU(),
                                 conv(cout, cout), nn.GroupNorm(groups, cout), nn.GELU())

        self.enc = nn.ModuleList()
        c = in_len
        for w in widths:
            self.enc.append(block(c, w))
            c = w
        self.dec = nn.ModuleList()
        for w in reversed(widths[:-1]):
            self.dec.append(block(c + w, w))
            c = w
        self.head = nn.Conv2d(c, out_len, 1)

    def forward(self, x):
        size = x.shape[-2:]
        if self.down > 1:
            x = F.avg_pool2d(x, self.down)
        if self.spiral is not None:
            x = torch.cat([x, self.spiral(x).to(x.dtype)], 1)
        skips = []
        for i, blk in enumerate(self.enc):
            if i:
                x = _spatial(lambda t: F.max_pool2d(t, 2), x)
            x = blk(x)
            skips.append(x)
        for blk, skip in zip(self.dec, reversed(skips[:-1])):
            x = _spatial(lambda t: F.interpolate(t, size=skip.shape[-2:], mode="bilinear", align_corners=False), x)
            x = blk(torch.cat([x, skip], 1))
        if x.ndim == 5:
            x = x.amax(2)  # max over scale: scale-invariant read-out
        y = self.head(x)
        return F.interpolate(y, size=size, mode="bilinear", align_corners=False) if self.down > 1 else y


def n_params(m):
    """Real-valued parameter count (a complex FNO weight counts twice)."""
    return sum(p.numel() * (2 if p.is_complex() else 1) for p in m.parameters())


if __name__ == "__main__":
    import time
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.rand(4, 13, 384, 384, device=dev)
    for family in FAMILIES:
        net = build(family).to(dev)
        opt = torch.optim.AdamW(net.parameters(), 1e-3)
        for i in range(4):  # warm-up, then timed training steps
            if i == 1:
                torch.cuda.synchronize()
                t0 = time.time()
            with torch.autocast(dev, dtype=torch.bfloat16):
                loss = net(x).float().pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        print(f"{family:<8} {n_params(net):>9,} params  out {tuple(net(x[:1]).shape)}  "
              f"{(time.time() - t0) / 3 / 4 * 1e3:6.1f} ms per training sample  "
              f"peak mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        torch.cuda.reset_peak_memory_stats()
