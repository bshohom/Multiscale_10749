"""YAML experiment configs: `base:` inheritance, `--set key.path=value` overrides and `sweep:` grids.

A config may name a parent with `base: other.yaml` (relative to itself); the child's keys are merged
over the parent's. A `sweep:` section maps dotted keys to lists of values; expand_sweep returns one
config per combination, each value replacing the whole entry at that key. A dict value may carry a
`tag` used in the run name instead of the default "<key><index>".
"""
import copy
import itertools
from pathlib import Path

import yaml


def merge(base, override):
    """Recursive dict merge; values in override win."""
    out = dict(base)
    for k, v in override.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def set_path(cfg, dotted, value):
    *parents, leaf = dotted.split(".")
    for key in parents:
        cfg = cfg.setdefault(key, {})
    cfg[leaf] = value


def read(path):
    path = Path(path)
    cfg = yaml.safe_load(path.read_text()) or {}
    base = cfg.pop("base", None)
    return merge(read(path.parent / base), cfg) if base else cfg


def load_config(path, overrides=()):
    """Config at path with "key.path=value" overrides applied (values parsed as YAML)."""
    cfg = read(path)
    for item in overrides:
        key, _, value = item.partition("=")
        set_path(cfg, key, yaml.safe_load(value))
    return cfg


def expand_sweep(cfg):
    """[(label, config)] for every combination in cfg["sweep"]; [("", cfg)] without a sweep."""
    sweep = cfg.get("sweep") or {}
    base = {k: v for k, v in cfg.items() if k != "sweep"}
    runs = []
    for combo in itertools.product(*(list(enumerate(values)) for values in sweep.values())):
        run, labels = copy.deepcopy(base), []
        for key, (i, value) in zip(sweep, combo):
            value = copy.deepcopy(value)
            leaf = key.split(".")[-1]
            if isinstance(value, dict):
                labels.append(str(value.pop("tag", f"{leaf}{i}")))
            else:
                labels.append(value if isinstance(value, str) else f"{leaf}{value}")
            set_path(run, key, value)
        runs.append(("_".join(labels), run))
    return runs
