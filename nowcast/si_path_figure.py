"""Figures for the stochastic-interpolant (SI) nowcaster: the interpolant's coefficients, and one example path from
t = 0 (the hybrid forecast) to t = 1, for the deck's representative test window at +30 min.

    python -m nowcast.si_path_figure [--ckpt runs/nowcast/si-hybrid_full/last.pt]
    -> nowcast/outputs/figures/slides_updated/generative/g1_si_coefficients.png, g2_si_path.png, numbers.json

Row "Interpolant": I_t = (1 - t) x0 + t^2 x1 + eps (1 - t) sqrt(t) z with one fixed z, x0 = the hybrid forecast,
x1 = the observed frames (what the drift is trained on; needs the truth). Row "Sampler": the learned SDE
dX = b dt + eps (1 - t) dW from X_0 = x0, 200 Euler-Maruyama steps, EMA weights of --ckpt (needs no truth).
Both are drawn as forecasts, mu + upsample(state - x0) on the 2 km grid, clipped to VIL 0-255, as the SI
nowcaster outputs them. Badges: CSI-181 of the panel against the observed +30 min frame.
"""
import argparse
import ast
import json
import math

import numpy as np
import torch
import torch.nn.functional as F

from nowcast import data
from nowcast import slide_figures as sf
from nowcast.models import UNet
from nowcast.si_train import HYBRID, RUNS, SINowcaster
from nowcast.evaluate import load_model

plt = sf.plt
OUTDIR = sf.FIG / "generative"
TS = [0.0, 0.25, 0.5, 0.75, 1.0]
LEAD = 5  # +30 min


def coefficients(eps, scale):
    t = np.linspace(0, 1, 401)
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    curves = [((1 - t), sf.C["hybrid"], "Hybrid forecast weight, 1 − t"),
              (t ** 2, sf.C["plain"], "Observed weight, t²"),
              (eps * (1 - t) * np.sqrt(t), "#ec4647", "Noise std, ε(1 − t)√t")]
    for y, c, _ in curves:
        ax.plot(t, y, color=c, lw=2, zorder=3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks(TS)
    ax.set_xlabel("Interpolation time t")
    ax.set_ylabel("Coefficient")
    sf.top_legend(fig, [sf.Line2D([], [], color=c, lw=2) for _, c, _ in curves], [l for _, _, l in curves],
                  titled=False)
    sf.save(fig, "g1_si_coefficients", OUTDIR)
    g = eps * (1 - t) * np.sqrt(t)
    return dict(eps=eps, scale=scale, peak_t=float(t[g.argmax()]), peak_noise=float(g.max()),
                noise_at_half=float(eps * 0.5 * math.sqrt(0.5)), field_weight_sum_at_half=0.75,
                noise_std_vil_at_half=float(eps * 0.5 * math.sqrt(0.5) * scale * 255),
                noise_std_vil_at_peak=float(g.max() * scale * 255))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=str(RUNS / "si-hybrid_full" / "last.pt"))
    p.add_argument("--case", default="representative")
    p.add_argument("--steps", type=int, default=200)
    args = p.parse_args(argv)
    dev = "cuda"
    ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
    scale, eps = ck["scale"], ck["eps"]
    num = dict(coefficients=coefficients(eps, scale), ckpt=args.ckpt, epoch=ck.get("epoch"))

    s = np.load(sf.FIG / "sample_forecasts.npz")
    case = ast.literal_eval(str(s["cases"]))[args.case]
    of = np.load(data.OF_CACHE / f"{case['id']}.npy", mmap_mode="r")[case["start"] // data.STRIDE]
    x = torch.from_numpy(np.concatenate([np.array(of), s[f"{args.case}_input"]]))[None].float().to(dev)
    truth = s[f"{args.case}_truth"].astype(float)

    hybrid = load_model(HYBRID, dev)[0].requires_grad_(False)
    drift = UNet("plain", in_len=50, out_len=12, widths=tuple(ck["widths"]), down=1).to(dev).eval()
    drift.load_state_dict(ck["ema"])
    model = SINowcaster(hybrid, drift, scale, eps)
    mu, x0, c = model.prepare(x)
    x1 = F.avg_pool2d(torch.from_numpy(truth)[None].float().to(dev) / 255.0, 2) / scale

    def as_forecast(state):
        up = F.interpolate((state - x0) * scale, size=mu.shape[-2:], mode="bilinear", align_corners=False)
        return ((mu + up).clamp(0, 1) * 255)[0, LEAD].cpu().numpy()

    gen = torch.Generator(dev).manual_seed(0)
    z = torch.randn(x0.shape, device=dev, generator=gen)
    interp = []
    for t in TS:
        tt = torch.full((1, 1, 1, 1), t, device=dev)
        interp.append(as_forecast(model.si.sample(x0, x1, tt, z)[0]))

    path, xs = {}, x0.clone()  # Euler-Maruyama, recording the states at TS
    grid = torch.linspace(0, 1, args.steps + 1, device=dev)
    keep = {round(t * args.steps): t for t in TS}
    with torch.no_grad():
        for i in range(args.steps + 1):
            if i in keep:
                path[keep[i]] = as_forecast(xs)
            if i == args.steps:
                break
            t = grid[i].expand(1, 1, 1, 1)
            dt = float(grid[i + 1] - grid[i])
            xs = xs + model.b(xs, t, x0, c) * dt + model.si.sigma(t) * math.sqrt(dt) * torch.randn(
                xs.shape, device=dev, generator=gen)
    sampled = [path[t] for t in TS]

    obs = truth[LEAD]
    box = sf.crop_box(obs)
    fig, axes = plt.subplots(2, len(TS) + 1, figsize=(13.6, 4.8))
    num["csi181"] = {}
    for r, (row, fields) in enumerate((("Interpolant", interp), ("Sampler", sampled))):
        for j, (t, f) in enumerate(zip(TS, fields)):
            sc = sf.csi_field(f, obs) if t in (0.0, 1.0) else None
            sf.show(axes[r, j], f, box, sc)
            num["csi181"][f"{row} t={t}"] = None if sc is None else float(sc)
        sf.show(axes[r, -1], obs, box)
        axes[r, 0].set_ylabel(row, color=sf.INK2, fontsize=9.5)
    for j, t in enumerate(TS):
        axes[0, j].set_title(f"t = {t:g}", fontsize=9.5)
    axes[0, -1].set_title("Observed, +30 min", fontsize=9.5)
    fig.subplots_adjust(wspace=0.04, hspace=0.06)
    sf.vil_colorbar(fig, axes)
    sf.save(fig, "g2_si_path", OUTDIR)
    (OUTDIR / "numbers.json").write_text(json.dumps(dict(num, case=case), indent=1))


if __name__ == "__main__":
    main()
