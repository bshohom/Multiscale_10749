"""Train every run a config describes.

    python main.py config/ablation_baselines.yaml
    python main.py config/base.yaml --set model.name=fno --set train.epochs=5
    python main.py config/ablation_baselines.yaml --dry-run         # list the runs and exit
    python main.py config/base.yaml --preprocess-only               # build the data cache and exit

Each run logs to W&B (group = config name + launch time) and to logs/<group>/<run>.log, and keeps its
resolved config and best/last checkpoints in runs/<group>/<run>/.
"""
import argparse
import logging
import time
from pathlib import Path

import torch
import wandb
import yaml
from torch.utils.data import DataLoader

from config import expand_sweep, load_config
from data.dataset import build_datasets
from loss import build_loss
from model import build_model
from runners import Trainer, build_optimizer, build_scheduler

ROOT = Path(__file__).resolve().parent
log = logging.getLogger("main")


def setup_logging(path):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s", force=True,
                        handlers=[logging.StreamHandler(), logging.FileHandler(path)])


def train(cfg, group, name):
    run_dir = ROOT / cfg["paths"]["runs"] / group / name
    log_dir = ROOT / cfg["paths"]["logs"] / group
    run_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(log_dir / f"{name}.log")
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    torch.manual_seed(cfg["seed"])

    train_set, val_set = build_datasets(cfg["data"], cfg["task"], root=ROOT, seed=cfg["seed"])
    t = cfg["train"]
    loader = dict(batch_size=t["batch_size"], num_workers=t["num_workers"], pin_memory=True,
                  persistent_workers=t["num_workers"] > 0)
    train_loader, val_loader = DataLoader(train_set, drop_last=True, **loader), DataLoader(val_set, **loader)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg["model"], train_set.in_channels, train_set.out_channels, train_set.uv_pairs)
    optimizer = build_optimizer(model.parameters(), cfg["optim"])
    scheduler = build_scheduler(optimizer, cfg.get("scheduler"), t["epochs"])
    n_params = sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters() if p.requires_grad)
    log.info("run %s/%s: %s on %s, %d -> %d channels, %d params, %d train / %d val samples", group, name,
             cfg["task"]["name"], device, train_set.in_channels, train_set.out_channels, n_params,
             len(train_set), len(val_set))

    w = cfg["wandb"]
    run = wandb.init(project=w["project"], entity=w.get("entity"), mode=w["mode"], group=group, name=name,
                     config=cfg, dir=log_dir)
    run.summary["params"] = n_params
    try:
        Trainer(model, build_loss(cfg["loss"]), optimizer, scheduler, train_loader, val_loader, run_dir, run,
                device, train_set.variables, residual=cfg["task"]["residual"],
                amp=t["amp"] and device.type == "cuda", grad_clip=t.get("grad_clip")).fit(t["epochs"])
    finally:
        run.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="YAML file in config/")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config entry, e.g. model.width=64 (repeatable)")
    parser.add_argument("--dry-run", action="store_true", help="print the expanded runs and exit")
    parser.add_argument("--preprocess-only", action="store_true", help="build the data cache and exit")
    args = parser.parse_args()

    cfg = load_config(args.config, args.set)
    runs = expand_sweep(cfg)
    if args.dry_run:
        for label, run_cfg in runs:
            print(f"{label or cfg['name']:40s} task={run_cfg['task']}  model={run_cfg['model']}")
        return
    if args.preprocess_only:
        logging.basicConfig(level=logging.INFO)
        for _, run_cfg in runs:
            build_datasets(run_cfg["data"], run_cfg["task"], root=ROOT, seed=run_cfg["seed"])
        return

    group = f"{cfg['name']}-{time.strftime('%Y%m%d-%H%M%S')}"
    for label, run_cfg in runs:
        train(run_cfg, group, label or cfg["name"])


if __name__ == "__main__":
    main()
