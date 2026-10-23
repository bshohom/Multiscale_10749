"""Optimizers and LR schedulers by torch class name, e.g. {name: AdamW, lr: 1.0e-3}."""
import torch


def build_optimizer(params, cfg):
    cfg = dict(cfg)
    return getattr(torch.optim, cfg.pop("name"))(params, **cfg)


def build_scheduler(optimizer, cfg, epochs):
    """None if cfg is empty. Stepped once per epoch; CosineAnnealingLR defaults T_max to the run length."""
    if not cfg:
        return None
    cfg = dict(cfg)
    name = cfg.pop("name")
    if name == "CosineAnnealingLR":
        cfg.setdefault("T_max", epochs)
    return getattr(torch.optim.lr_scheduler, name)(optimizer, **cfg)
