"""Stochastic interpolant from a point mass (the regression mean) to the target field.

Chen, Goldstein, Hua, Albergo, Boffi & Vanden-Eijnden (2024), "Probabilistic forecasting with
stochastic interpolants and Föllmer processes", ICML (arXiv:2403.13724), Sec. 3:

    I_t = alpha_t x0 + beta_t x1 + sigma_t W_t,      t in [0, 1]
    alpha_t = 1 - t,  beta_t = t^2,  sigma_t = eps (1 - t)        (their Sec. 4 choice)

with W a Wiener process independent of (x0, x1), so W_t has the law of sqrt(t) z, z ~ N(0, I).
The drift b_t(x | c) = E[R_t | I_t = x, c], where R_t = alpha'_t x0 + beta'_t x1 + sigma'_t W_t,
is learned by square-loss regression of R_t on (I_t, t, c). The SDE

    dX_t = b_t(X_t | c) dt + sigma_t dW_t,   X_0 = x0

then has Law(X_t) = Law(I_t | x0, c) for every t (their Thm 3.1): X_1 is a sample of x1 | c.
(I_t solves dI = R_t dt + sigma_t dW with a deterministic diffusion coefficient, and replacing
R_t by its conditional expectation keeps every one-time marginal; this is Gyongy's
mimicking theorem.)

Here x0 = mu(c), the CorrDiff regression UNet's prediction, so x0 is a deterministic function of
the coarse input c, as in the paper's forecasting setting. x1 = the HRRR field. All in
normalised units.
"""
from __future__ import annotations

import math
from typing import Callable

import torch


class Interpolant:
    def __init__(self, eps: float = 1.0):
        self.eps = eps

    # coefficients and their time derivatives; t has shape (B, 1, 1, 1)
    def alpha(self, t): return 1 - t
    def dalpha(self, t): return -torch.ones_like(t)
    def beta(self, t): return t ** 2
    def dbeta(self, t): return 2 * t
    def sigma(self, t): return self.eps * (1 - t)
    def dsigma(self, t): return -self.eps * torch.ones_like(t)

    def sample(self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor, z: torch.Tensor):
        """Interpolant I_t and regression target R_t, with W_t = sqrt(t) z."""
        w = t.sqrt() * z
        it = self.alpha(t) * x0 + self.beta(t) * x1 + self.sigma(t) * w
        rt = self.dalpha(t) * x0 + self.dbeta(t) * x1 + self.dsigma(t) * w
        return it, rt

    @torch.no_grad()
    def integrate(
        self,
        drift: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        x0: torch.Tensor,
        num_steps: int,
        noise: Callable[[tuple], torch.Tensor],
    ) -> torch.Tensor:
        """Euler-Maruyama for dX = b dt + sigma dW on a uniform grid, X_0 = x0 (Chen et al.
        Algorithm 2 with g = sigma). drift(x, t) gets t of shape (B, 1, 1, 1); noise(shape)
        returns standard normal draws, so the caller controls the seeds. Returns X_1."""
        x = x0.clone()
        ts = torch.linspace(0, 1, num_steps + 1, device=x0.device, dtype=x0.dtype)
        for i in range(num_steps):
            t = ts[i].expand(x.shape[0], 1, 1, 1)
            dt = float(ts[i + 1] - ts[i])
            x = x + drift(x, t) * dt + self.sigma(t) * math.sqrt(dt) * noise(x.shape)
        return x
