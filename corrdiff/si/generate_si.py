"""Sample the stochastic-interpolant ensemble on the evaluation times and write CorrDiff's format.

Same inputs and outputs as the example's generate.py, so score_samples.py scores the file
unchanged: the times come from the same generation config, the dataset and time lookup are
helpers.generate_helpers.get_dataset_and_sampler, the regression mean is
physicsnemo's regression_step, and the file is written by NetCDFWriter/save_images.

Each member i is drawn with a torch.Generator seeded i at every time, as CorrDiff seeds its
members. AMP is off at inference, as in generate.py.

    python corrdiff/si/generate_si.py --si-dir RUN/si --reg-ckpt REG.mdlus --data DIR \
        --times-config conf/config_generate_hrrr_mini_test2021.yaml --steps 35 --out RUN/eval/si_35.nc
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import netCDF4 as nc
import torch
from omegaconf import OmegaConf

from train_si import NAME, checkpoints, dataset_cfg, drift_input, noise_labels  # sets sys.path

from datasets.dataset import register_dataset  # noqa: E402
from helpers.generate_helpers import NetCDFWriter, get_dataset_and_sampler, save_images  # noqa: E402
from physicsnemo import Module  # noqa: E402
from physicsnemo.diffusion.generate import regression_step  # noqa: E402
from physicsnemo.distributed import DistributedManager  # noqa: E402

from interpolant import Interpolant  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--si-dir", type=Path, required=True, help="train_si.py --out directory")
    p.add_argument("--reg-ckpt", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True, help="dir with test.nc, stats.json")
    p.add_argument("--times-config", type=Path, required=True)
    p.add_argument("--steps", type=int, default=35, help="Euler-Maruyama steps (= drift evaluations)")
    p.add_argument("--members", type=int, default=None, help="default: the config's num_ensembles")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-times", type=int, default=None, help="first N times only (testing)")
    a = p.parse_args()

    DistributedManager.initialize()
    dev = DistributedManager().device
    train_args = json.loads((a.si_dir / "args.json").read_text())
    te = train_args["time_embedding"]
    si = Interpolant(float(train_args["eps"]))
    ckpt = checkpoints(a.si_dir / "checkpoints", rf"{NAME}\.(\d+)\.mdlus")[-1]
    gcfg = OmegaConf.load(a.times_config).generation
    times = list(gcfg.times)[: a.max_times]
    members = a.members or gcfg.num_ensembles
    print(f"drift {ckpt.name}, regression {a.reg_ckpt.name}, {len(times)} times x {members} members, "
          f"{a.steps} EM steps, eps {si.eps}, time embedding {te}", flush=True)

    def load(path):
        net = Module.from_checkpoint(str(path))
        if hasattr(net, "amp_mode"):
            net.amp_mode = False
        return net.eval().to(dev)

    net, reg = load(ckpt), load(a.reg_ckpt)

    register_dataset("hrrr_mini")
    dataset, sampler = get_dataset_and_sampler(dataset_cfg(a.data, "test"), times)
    all_times = dataset.time()
    n_out = len(dataset.output_channels())
    h, w = dataset.image_shape()

    a.out.parent.mkdir(parents=True, exist_ok=True)
    f = nc.Dataset(a.out, "w")
    f.cfg = json.dumps({"method": "stochastic interpolant", "steps": a.steps, "members": members,
                        "drift_ckpt": str(ckpt), "reg_ckpt": str(a.reg_ckpt), "train_args": train_args})
    writer = NetCDFWriter(f, lat=dataset.latitude(), lon=dataset.longitude(),
                          input_channels=dataset.input_channels(),
                          output_channels=dataset.output_channels())
    t_start = time.time()
    with torch.inference_mode():
        for time_index, idx in enumerate(sampler):
            y, c, *_ = dataset[idx]
            y = torch.as_tensor(y)[None].to(dev, torch.float32)
            c = torch.as_tensor(c)[None].to(dev, torch.float32)
            mu = regression_step(net=reg, img_lr=c, latents_shape=(1, n_out, h, w)).float()
            mu_b, c_b = mu.expand(members, -1, -1, -1), c.expand(members, -1, -1, -1)
            gens = [torch.Generator(device=dev).manual_seed(i) for i in range(members)]

            def noise(shape):
                return torch.stack([torch.randn(shape[1:], generator=g, device=dev) for g in gens])

            def drift(x, t):
                return net(drift_input(x, t, mu_b, c_b, te), noise_labels(t, te)).float()

            x1 = si.integrate(drift, mu_b.clone(), a.steps, noise)
            save_images(writer, dataset, list(all_times), x1.cpu(), y.cpu(), c.cpu(), time_index, idx)
            if time_index % 20 == 0:
                print(f"time {time_index + 1}/{len(times)} ({time.time() - t_start:.0f}s)", flush=True)
    f.close()
    print(f"wrote {a.out} in {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
