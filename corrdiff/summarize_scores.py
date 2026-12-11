"""Table of test-year scores: CorrDiff, the regression UNet alone, and the SI variants.

Reads the scores_<name>.nc files written by the example's score_samples.py (one value per
metric, variable and time, already averaged over the 64 x 64 patch) and prints the mean over
the evaluation times, in physical units (m/s for 10 m winds).

For the regression UNet, every "ensemble member" is the same deterministic field, so its CRPS
equals its MAE and its spread is 0: the paper's UNet row is read the same way.

    python summarize_scores.py runs/mini_ref/eval
"""
import re
import sys
from pathlib import Path

import xarray as xr


def label(name: str) -> str:
    if name == "all":
        return "CorrDiff (EDM, 35 NFE)"
    if name == "regression":
        return "UNet (regression only)"
    if m := re.fullmatch(r"si_(\d+)", name):
        return f"SI ({m.group(1)} EM steps)"
    return name


d = Path(sys.argv[1])
order = {"regression": 0, "all": 1}
files = sorted(d.glob("scores_*.nc"),
               key=lambda f: (order.get(f.stem[7:], 2), int(re.sub(r"\D", "", f.stem) or 0)))
rows = []
for f in files:
    s = xr.open_dataset(f).mean("time")
    for var in s.data_vars:
        rows.append((var, label(f.stem[7:]), {m: float(s[var].sel(metric=m)) for m in s.metric.values}))

print(f"{'variable':<12}{'model':<26}{'RMSE':>8}{'MAE':>8}{'CRPS':>8}{'spread':>8}")
for var, lab, v in sorted(rows, key=lambda r: r[0]):  # stable: keeps the file order per variable
    print(f"{var:<12}{lab:<26}{v['rmse']:>8.3f}{v['mae']:>8.3f}{v['crps']:>8.3f}{v['std_dev']:>8.3f}")
