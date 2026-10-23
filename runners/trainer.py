"""Training loop: epochs over {x, y, naive} batches, W&B + log-file metrics, checkpoints in the run dir."""
import logging
import math
from collections import defaultdict

import torch

log = logging.getLogger(__name__)


class Trainer:
    """Fits a model with a loss from loss/ and reports, per epoch, the loss terms plus RMSE of the model
    and of the dataset's naive baseline (all in normalised units). skill = 1 - mse / naive_mse: 0 means
    no better than interpolating neighbouring levels, 1 is perfect. residual=True makes the model predict
    a correction added to the naive baseline instead of the target itself.
    """

    def __init__(self, model, loss_fn, optimizer, scheduler, train_loader, val_loader, run_dir, wandb_run,
                 device, variables, residual=False, amp=True, grad_clip=None):
        self.model, self.loss_fn = model.to(device), loss_fn
        self.optimizer, self.scheduler = optimizer, scheduler
        self.train_loader, self.val_loader = train_loader, val_loader
        self.run_dir, self.wandb_run, self.device = run_dir, wandb_run, device
        self.variables, self.residual, self.amp, self.grad_clip = variables, residual, amp, grad_clip

    def fit(self, epochs):
        best = math.inf
        for epoch in range(1, epochs + 1):
            train = self.run_epoch(self.train_loader, train=True)
            val = self.run_epoch(self.val_loader, train=False)
            lr = self.optimizer.param_groups[0]["lr"]
            if self.scheduler is not None:
                self.scheduler.step()

            metrics = {f"train/{k}": v for k, v in train.items()} | {f"val/{k}": v for k, v in val.items()}
            self.wandb_run.log({"epoch": epoch, "lr": lr, **metrics}, step=epoch)
            log.info("epoch %d/%d  lr %.2e  train loss %.4f  val loss %.4f  val rmse %.4f  "
                     "(naive %.4f, skill %.3f)", epoch, epochs, lr, train["loss"], val["loss"],
                     val["rmse"], val["naive_rmse"], val["skill"])

            self.save("last", epoch, metrics)
            if val["loss"] < best:
                best = val["loss"]
                self.save("best", epoch, metrics)
                self.wandb_run.summary["best/val_loss"] = best
        return best

    def run_epoch(self, loader, train):
        self.model.train(train)
        sums, n = defaultdict(float), 0
        with torch.set_grad_enabled(train):
            for batch in loader:
                x, y, naive = (batch[k].to(self.device, non_blocking=True) for k in ("x", "y", "naive"))
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
                    pred = self.model(x)
                if self.residual:
                    pred = pred.float() + naive
                loss, terms = self.loss_fn(pred.float(), y)
                if train:
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    if self.grad_clip:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.optimizer.step()

                b, sq_err = len(x), (pred.detach().float() - y).square()
                sums["loss"] += loss.item() * b
                for name, value in terms.items():
                    sums[f"loss/{name}"] += value.item() * b
                for name, mse in zip(self.variables, sq_err.mean((0, 2, 3))):
                    sums[f"mse/{name}"] += mse.item() * b
                sums["mse"] += sq_err.mean().item() * b
                sums["naive_mse"] += (naive - y).square().mean().item() * b
                n += b

        out = {k: v / n for k, v in sums.items()}
        for k in [k for k in out if k.startswith("mse/")]:
            out[f"rmse/{k[4:]}"] = math.sqrt(out.pop(k))
        out["skill"] = 1 - out["mse"] / out["naive_mse"]
        out["rmse"], out["naive_rmse"] = math.sqrt(out.pop("mse")), math.sqrt(out.pop("naive_mse"))
        return out

    def save(self, tag, epoch, metrics):
        torch.save({"epoch": epoch, "metrics": metrics, "model": self.model.state_dict(),
                    "optimizer": self.optimizer.state_dict()}, self.run_dir / f"{tag}.pt")
