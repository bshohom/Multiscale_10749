"""Split NVIDIA's HRRR-Mini file by year into a training file and a held-out test file.

NVIDIA's CorrDiff-Mini recipe trains on every sample in hrrr_mini_train.nc and its generation
config evaluates on a date inside that same file. The paper holds out a whole year (2021 for
the Taiwan data), so we do the same here: 2018-2020 for training, 2021 for testing only.

The output files keep the source layout (root `time`/`coord`, groups `input`, `output`,
`invariant`), so datasets/hrrrmini.py in the PhysicsNeMo example reads them unchanged.
stats.json is reused as is: NVIDIA computed it on the full file, so the test year leaks into
the normalisation constants only, as it does in their recipe.

It also writes conf/config_generate_hrrr_mini_test2021.yaml: the generation config listing the
evaluation times (205 hours spread evenly over the test year, 64 ensemble members).

    python split_hrrr_mini.py data/hrrr_mini/hrrr_mini_train.nc data/hrrr_mini_split --test-year 2021
"""
import argparse
from pathlib import Path

import numpy as np
import xarray as xr


def write_subset(src: Path, dst: Path, idx: np.ndarray) -> None:
    root = xr.open_dataset(src)
    root.isel(sample=idx).load().to_netcdf(dst, mode="w", engine="netcdf4")
    for group in ("input", "output"):
        ds = xr.open_dataset(src, group=group)
        ds.isel(sample=idx).load().to_netcdf(dst, mode="a", group=group, engine="netcdf4")
    xr.open_dataset(src, group="invariant").load().to_netcdf(
        dst, mode="a", group="invariant", engine="netcdf4"
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--test-year", type=int, default=2021)
    p.add_argument("--n-eval", type=int, default=205)
    p.add_argument("--eval-config", type=Path,
                   default=Path(__file__).parent / "conf" / "config_generate_hrrr_mini_test2021.yaml")
    a = p.parse_args()

    years = xr.open_dataset(a.src)["time"].dt.year.values
    test = np.flatnonzero(years == a.test_year)
    train = np.flatnonzero(years != a.test_year)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    write_subset(a.src, a.out_dir / "train.nc", train)
    write_subset(a.src, a.out_dir / "test.nc", test)
    print(f"train: {len(train)} samples, test ({a.test_year}): {len(test)} samples -> {a.out_dir}")

    # Evaluation times: n_eval hours spread evenly over the test year. generate.py takes the
    # first sample at each requested time, so this is one 64 x 64 patch per time.
    hours = np.unique(xr.open_dataset(a.src)["time"].values[test])
    pick = hours[np.linspace(0, len(hours) - 1, a.n_eval).round().astype(int)]
    times = [str(np.datetime_as_string(t, unit="s")) for t in pick]
    a.eval_config.parent.mkdir(parents=True, exist_ok=True)
    a.eval_config.write_text(EVAL_CONFIG.format(
        year=a.test_year, n=a.n_eval, times="\n".join(f"        - {t}" for t in times)))
    print(f"eval config: {len(times)} times, {times[0]} .. {times[-1]} -> {a.eval_config}")


# Same as conf/config_generate_hrrr_mini.yaml in the PhysicsNeMo example, except for the times,
# the ensemble size (64, as in config_generate_taiwan.yaml), the paths (run.sh passes them) and
# seed_batch_size: all 64 members in one batch. Member i still uses seed i, so the samples are the
# same; with batches of 1 a 64 x 64 image leaves the GPU idle (~18 s per time, over an hour per
# pass; batched, both passes over the 205 times take ~12 min).
EVAL_CONFIG = """\
# Written by split_hrrr_mini.py: {n} evaluation times spread evenly over {year}.
hydra:
    job:
          chdir: false
          name: generate_hrrr_mini_test{year}
    run:
          dir: ./outputs/${{hydra:job.name}}
    searchpath:
          - pkg://conf/base
defaults:
    - dataset: hrrr_mini
    - generation: non_patched
dataset:
    data_path: ???
    stats_path: ???
generation:
    num_ensembles: 64
    seed_batch_size: 64
    times:
{times}
    io:
        res_ckpt_filename: ???
        reg_ckpt_filename: ???
wandb:
    mode: disabled
"""


if __name__ == "__main__":
    main()
