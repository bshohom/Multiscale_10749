"""Loss functions, combined as a weighted sum from a config's `loss` section, e.g. {mse: 1.0, spectral: 0.1}."""
import torch
import torch.nn.functional as F


def rel_l2(pred, target, eps=1e-8):
    """Per-sample ||pred - target|| / ||target||, averaged (the usual neural-operator loss)."""
    diff = (pred - target).flatten(1).norm(dim=1)
    return (diff / (target.flatten(1).norm(dim=1) + eps)).mean()


def spectral(pred, target):
    """L1 distance between log power spectra: penalises missing or spurious small-scale variance, which
    pointwise losses let a model trade away by smoothing."""
    def log_power(a):
        return torch.log1p(torch.fft.rfft2(a.float(), norm="ortho").abs().square())
    return (log_power(pred) - log_power(target)).abs().mean()


LOSSES = {"mse": F.mse_loss, "l1": F.l1_loss, "rel_l2": rel_l2, "spectral": spectral}


def build_loss(weights):
    """fn(pred, target) -> (weighted total, {term: value}) for weights {loss name: weight}."""
    unknown = set(weights) - set(LOSSES)
    if unknown:
        raise ValueError(f"unknown losses {sorted(unknown)}; choose from {list(LOSSES)}")

    def loss_fn(pred, target):
        terms = {name: LOSSES[name](pred, target) for name in weights}
        return sum(weights[name] * value for name, value in terms.items()), terms

    return loss_fn
