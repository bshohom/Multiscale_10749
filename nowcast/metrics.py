"""Nowcast verification, accumulated over a test set.

Categorical scores at the SEVIR VIL thresholds (pixel values; Veillette et al. 2020, Gao et al. 2022):

    hits H, misses M, false alarms F counted over all pixels and samples, per lead time (for curves)
    and summed over lead times too (headline numbers, as in Earthformer), then
    CSI  = H / (H + M + F)      critical success index; CSI-M is its mean over the six thresholds
    POD  = H / (H + M)          probability of detection
    SUCR = H / (H + F)          success ratio (1 - false alarm ratio)
    BIAS = (H + F) / (H + M)    frequency bias; < 1 means the forecast under-predicts the area

With pool > 1, both fields are max-pooled over pool x pool px before thresholding (as in later SEVIR
papers), which forgives small displacement errors.

Continuous scores on value / 255: MSE and MAE.

Spectra: radially averaged power spectral density of forecast and truth for each lead time. An
MSE-trained forecast loses power at small scales (blurring); forecast / truth PSD shows at which
wavelengths and lead times.
"""
import numpy as np
import torch
import torch.nn.functional as F

THRESHOLDS = (16, 74, 133, 160, 181, 219)


def radial_bins(size, n_bins=None):
    """Integer radial wavenumber of every rfft2 coefficient of a size x size field, and the bin count."""
    ky = torch.fft.fftfreq(size) * size
    kx = torch.fft.rfftfreq(size) * size
    k = torch.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2).round().long()
    n_bins = n_bins or size // 2
    return k.clamp(max=n_bins), n_bins


class Scores:
    """Accumulate scores. update(pred, truth) with (N, T, H, W) tensors in pixel units (0-255)."""

    def __init__(self, out_len, size=384, thresholds=THRESHOLDS, pools=(1, 4, 16), device="cpu"):
        self.thresholds, self.pools, self.out_len = tuple(thresholds), tuple(pools), out_len
        z = lambda: torch.zeros(len(pools), len(thresholds), out_len, dtype=torch.float64, device=device)
        self.hits, self.misses, self.false = z(), z(), z()
        self.sq = torch.zeros(out_len, dtype=torch.float64, device=device)
        self.abs = torch.zeros(out_len, dtype=torch.float64, device=device)
        self.n_pix = torch.zeros(out_len, dtype=torch.float64, device=device)
        self.k, self.n_bins = radial_bins(size)
        self.k = self.k.to(device)
        self.psd_pred = torch.zeros(out_len, self.n_bins + 1, dtype=torch.float64, device=device)
        self.psd_true = torch.zeros_like(self.psd_pred)
        self.n_frames = 0
        # per-sample counts at pool 1 and per-sample MSE, for paired bootstrap comparisons
        self.per_sample = dict(hits=[], misses=[], false=[], sq=[])

    @torch.no_grad()
    def update(self, pred, truth):
        pred, truth = pred.double(), truth.double()
        n, t = pred.shape[:2]
        if t != self.out_len:
            raise ValueError(f"expected {self.out_len} lead times, got {t}")
        err = (pred - truth) / 255.0
        self.sq += err.pow(2).sum((0, 2, 3))
        self.abs += err.abs().sum((0, 2, 3))
        self.n_pix += n * pred.shape[-2] * pred.shape[-1]
        self.per_sample["sq"].append(err.pow(2).mean((2, 3)).float().cpu())  # (N, T)
        for i, p in enumerate(self.pools):
            a, b = (pred, truth) if p == 1 else (F.max_pool2d(pred, p), F.max_pool2d(truth, p))
            counts = []
            for j, thr in enumerate(self.thresholds):
                pa, ta = a >= thr, b >= thr
                c = [(pa & ta).sum((2, 3)), (~pa & ta).sum((2, 3)), (pa & ~ta).sum((2, 3))]  # each (N, T)
                self.hits[i, j] += c[0].sum(0)
                self.misses[i, j] += c[1].sum(0)
                self.false[i, j] += c[2].sum(0)
                counts.append(c)
            if p == 1:
                for k, name in enumerate(("hits", "misses", "false")):
                    self.per_sample[name].append(torch.stack([c[k] for c in counts], 1).int().cpu())  # (N, thr, T)
        k = self.k.flatten()
        for field, acc in ((pred, self.psd_pred), (truth, self.psd_true)):
            power = torch.fft.rfft2(field / 255.0).abs().pow(2).flatten(2)  # (N, T, n_coef)
            acc.index_add_(1, k, power.sum(0))
        self.n_frames += n

    def result(self):
        """Dict of numpy arrays. Categorical: [pool][threshold][lead]; per lead: [lead]."""
        h, m, f = self.hits, self.misses, self.false
        def div(a, b):  # undefined (no events at that threshold) -> nan
            return torch.where(b > 0, a / b.clamp(min=1e-12), torch.full_like(a, float("nan"))).cpu().numpy()
        out = dict(thresholds=list(self.thresholds), pools=list(self.pools),
                   csi=div(h, h + m + f), pod=div(h, h + m), sucr=div(h, h + f), bias=div(h + f, h + m),
                   mse=div(self.sq, self.n_pix), mae=div(self.abs, self.n_pix))
        out["csi_m"] = np.nanmean(out["csi"], 1)  # [pool][lead]
        counts = torch.bincount(self.k.flatten(), minlength=self.n_bins + 1).double().clamp(min=1)
        out["psd_pred"] = (self.psd_pred / counts / max(self.n_frames, 1)).cpu().numpy()
        out["psd_true"] = (self.psd_true / counts / max(self.n_frames, 1)).cpu().numpy()
        out["wavenumber"] = np.arange(self.n_bins + 1)  # cycles per domain (384 km); wavelength = 384 / k km
        return out

    def samples(self):
        """Per-sample arrays: hits/misses/false (N, thr, T) at pool 1, sq (N, T) = per-frame MSE."""
        return {k: torch.cat(v).numpy() for k, v in self.per_sample.items() if v}

    def summary(self, pool=1):
        """Headline scores over all lead times, as Earthformer defines them (its Appendix E, Eqn. 12):
        hits, misses and false alarms are summed over samples, lead times and pixels, and one CSI is
        computed per threshold from those totals; CSI-M is the mean of the six. (This is not the mean
        of the 12 per-lead CSIs, which weights lead times differently.) MSE and MAE are means over all
        pixels of all frames."""
        r, i = self.result(), self.pools.index(pool)
        h, m, f = (c[i].sum(-1) for c in (self.hits, self.misses, self.false))  # [threshold]
        csi = (h / (h + m + f).clamp(min=1)).cpu().numpy()
        bias = ((h + f) / (h + m).clamp(min=1)).cpu().numpy()
        s = {"CSI-M": float(csi.mean()), "MSE x1e3": 1e3 * r["mse"].mean(), "MAE x1e3": 1e3 * r["mae"].mean()}
        for j, thr in enumerate(self.thresholds):
            s[f"CSI-{thr}"] = float(csi[j])
        s["BIAS-74"] = float(bias[self.thresholds.index(74)]) if 74 in self.thresholds else np.nan
        return s


def paired_bootstrap(a, b, groups, n=2000, seed=0, thr_index=None):
    """Bootstrap the difference b - a in CSI-M (or CSI at one threshold) and in MSE, resampling groups.

    a, b: Scores.samples() dicts for the same windows in the same order; groups: (N,) labels such as
    dates, resampled as blocks. Returns {metric: (mean diff, [2.5%, 97.5%], P(diff <= 0))}.
    """
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(uniq))]

    def csi(s, idx):
        h, m, f = (s[k][idx].sum((0, 2)).astype(float) for k in ("hits", "misses", "false"))  # per threshold
        v = h / np.maximum(h + m + f, 1)
        return v.mean() if thr_index is None else v[thr_index]

    mse = lambda s, idx: s["sq"][idx].mean()
    out = {}
    for name, fn, sign in (("CSI", csi, 1.0), ("MSE", mse, -1.0)):
        d = []
        for _ in range(n):
            idx = np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])
            d.append(fn(b, idx) - fn(a, idx))
        d = np.array(d)
        full = np.arange(len(groups))
        out[name] = (fn(b, full) - fn(a, full), np.percentile(d, [2.5, 97.5]).tolist(), float(np.mean(sign * d <= 0)))
    return out

def to_jsonable(result):
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in result.items()}
