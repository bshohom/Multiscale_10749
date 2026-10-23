"""Download the parts of HRRR native-level (wrfnat) analyses the project uses, via Herbie.

Only the GRIB messages matching SEARCH are fetched (HTTP byte ranges from the .idx file), about 1/8
of the 670 MB file: u/v on all 50 hybrid levels and composite reflectivity. Files land in data/raw/ as
hrrr.<YYYYMMDD>.t<HH>z.wrfnatf<FF>.subset.grib2, which the default `data.gribs` globs pick up.

The model's rotation diagnostics (max updraft helicity, max low-level vorticity) are maxima over the
hour before the valid time, so they are all zero in an analysis. They are taken from the previous
cycle's 1-h forecast instead (same valid time) and saved as hrrr.<YYYYMMDD>.t<HH>z.rotation1h.grib2,
a name the training globs do not match (it has no u/v).

    python scripts/download_hrrr.py                       # every case in CASES
    python scripts/download_hrrr.py 2021-12-11T03 ian     # chosen cases / times
"""
import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd
from herbie import Herbie

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

SEARCH = (":(?:UGRD|VGRD):[0-9]+ hybrid level:"   # u, v on hybrid levels 1..50
          "|:REFC:")                               # composite reflectivity
ROTATION_SEARCH = ":MXUPHL:|:RELV:"                # 1-h max updraft helicity (0-2, 0-3, 2-5 km), max vorticity (0-1, 0-2 km)

# name -> (valid time UTC, note)
CASES = {
    "baseline": ("2022-12-08 00:00", "the partner's original file; quiet day"),
    "mayfield": ("2021-12-11 03:00", "Quad-State supercell, Mayfield KY tornado ~03:26Z"),
    "rolling_fork": ("2023-03-25 01:00", "Rolling Fork MS EF4 tornado ~01:05Z"),
    "ian": ("2022-09-28 18:00", "Hurricane Ian, SW Florida landfall ~19:05Z"),
}


def local_path(time, fxx=0):
    t = pd.Timestamp(time)
    return RAW / f"hrrr.{t:%Y%m%d}.t{t:%H}z.wrfnatf{fxx:02d}.subset.grib2"


def rotation_path(time):
    t = pd.Timestamp(time)
    return RAW / f"hrrr.{t:%Y%m%d}.t{t:%H}z.rotation1h.grib2"


def _fetch(out, cycle, fxx, search):
    if out.exists():
        print(f"have {out.name}")
        return out
    H = Herbie(cycle, model="hrrr", product="nat", fxx=fxx, save_dir=RAW / "_herbie", verbose=False)
    if H.grib is None:
        raise FileNotFoundError(f"no HRRR wrfnat file for cycle {cycle} f{fxx:02d}")
    got = Path(H.download(search, verbose=False))
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(got, out)
    print(f"saved {out.name}  ({out.stat().st_size / 1e6:.1f} MB, from {H.grib_source})")
    return out


def download(time, fxx=0):
    """u/v + reflectivity from cycle `time`, forecast hour fxx, plus the 1-h rotation maxima valid at
    the same time (cycle time + fxx)."""
    t = pd.Timestamp(time)
    fields = _fetch(local_path(t, fxx), t, fxx, SEARCH)
    rotation = _fetch(rotation_path(t + pd.Timedelta(hours=fxx)), t + pd.Timedelta(hours=fxx - 1), 1,
                      ROTATION_SEARCH)
    return fields, rotation


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cases", nargs="*", help=f"case names {list(CASES)} or times like 2021-12-11T03")
    p.add_argument("--fxx", type=int, default=0, help="forecast hour (0 = analysis)")
    args = p.parse_args(argv)
    for c in args.cases or list(CASES):
        download(CASES[c][0] if c in CASES else c, args.fxx)
    shutil.rmtree(RAW / "_herbie", ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
