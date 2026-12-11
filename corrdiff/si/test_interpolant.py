"""Check the interpolant and sampler on a problem with a closed-form drift.

x0 = a (a point), x1 ~ N(m, s^2). (I_t, R_t) are jointly Gaussian, so the exact drift is
b_t(x) = E[R_t] + Cov(R_t, I_t) / Var(I_t) (x - E[I_t]). Integrating dX = b dt + sigma dW from
X_0 = a must give X_1 ~ N(m, s^2), and X_t must match I_t's law at intermediate t. A sign or
sqrt(t) error in the W_t bookkeeping shows up as a wrong variance.

    python corrdiff/si/test_interpolant.py
"""
import torch

from interpolant import Interpolant


def exact_drift(si, a, m, s):
    def b(x, t):
        ei = si.alpha(t) * a + si.beta(t) * m
        er = si.dalpha(t) * a + si.dbeta(t) * m
        var_i = si.beta(t) ** 2 * s**2 + si.sigma(t) ** 2 * t
        cov = si.dbeta(t) * si.beta(t) * s**2 + si.dsigma(t) * si.sigma(t) * t
        return er + torch.where(var_i > 0, cov / var_i.clamp_min(1e-12), 0.0) * (x - ei)
    return b


def main():
    torch.manual_seed(0)
    torch.set_num_threads(4)  # leave the CPU to any training run
    a, m, s, n = 0.3, 1.5, 0.7, 100_000
    for eps in (0.5, 1.0, 2.0):
        si = Interpolant(eps)
        x0 = torch.full((n, 1, 1, 1), a, dtype=torch.float64)
        x1 = si.integrate(exact_drift(si, a, m, s), x0, 1000,
                          lambda shape: torch.randn(shape, dtype=torch.float64))
        print(f"eps={eps}: X_1 mean {x1.mean():.4f} (target {m}), std {x1.std():.4f} (target {s})")
        assert abs(x1.mean() - m) < 0.01 and abs(x1.std() - s) < 0.01

        # the drift is the conditional mean of the regression target: at t = 0.5, R - b has mean
        # 0 and is uncorrelated with I (enough for jointly Gaussian variables)
        t = torch.full((n, 1, 1, 1), 0.5, dtype=torch.float64)
        it, rt = si.sample(x0, m + s * torch.randn_like(x0), t, torch.randn_like(x0))
        b = exact_drift(si, a, m, s)(it, t)
        resid = (rt - b).mean().item()
        corr = ((rt - b) * (it - it.mean())).mean().item()
        print(f"        E[R - b] = {resid:+.4f}, E[(R - b) I] = {corr:+.4f} (both ~0)")
        assert abs(resid) < 0.01 and abs(corr) < 0.01
    print("ok")


if __name__ == "__main__":
    main()
