from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import xarray as xr


ROOT = Path(__file__).resolve().parents[2]
SIC_ZARR = ROOT / "data" / "processed" / "barents_kara_full.zarr"


def date_string(value: np.datetime64 | str) -> str:
    return str(value)[:10]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", required=True)
    parser.add_argument("--zarr", type=Path, default=SIC_ZARR)
    args = parser.parse_args()

    ds = xr.open_zarr(args.zarr, consolidated=True)
    try:
        dates = [date_string(value) for value in ds.time.values]
    finally:
        ds.close()

    if args.date not in dates:
        print(
            f"date {args.date} is not available in {args.zarr}; "
            f"available range is {dates[0]}..{dates[-1]}. "
            "Daily refresh for newer dates requires updating OSI SAF/ERA5 source data first.",
            flush=True,
        )
        return 1

    print(f"date {args.date} is available in {args.zarr}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
