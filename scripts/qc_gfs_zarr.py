from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import xarray as xr


ROOT = Path(".")
ZARR = ROOT / "data" / "processed" / "gfs_barents_kara_forecasts.zarr"
REPORT = ROOT / "data" / "reports" / "gfs_zarr_qc_summary.md"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zarr", type=Path, default=ZARR)
    parser.add_argument("--target-zarr", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()

    ds = xr.open_zarr(args.zarr, consolidated=True)
    target = xr.open_zarr(args.target_zarr, consolidated=True) if args.target_zarr else None
    issues = []
    required = ["GFS_U10", "GFS_V10", "GFS_T2M"]
    for var in required:
        if var not in ds:
            issues.append(f"missing variable {var}")

    expected_sizes = {"horizon": 7}
    if target is not None:
        expected_sizes["y"] = int(target.sizes["y"])
        expected_sizes["x"] = int(target.sizes["x"])
        mask = target["VALID_ICE_MASK"].values.astype(bool) if "VALID_ICE_MASK" in target else target["REGION_MASK"].values.astype(bool)
    else:
        expected_sizes["y"] = 165
        expected_sizes["x"] = 125
        mask = None
    if int(ds.sizes.get("time", 0)) < 1:
        issues.append(f"unexpected time size {ds.sizes.get('time')}")
    for dim, expected in expected_sizes.items():
        if int(ds.sizes.get(dim, -1)) != expected:
            issues.append(f"unexpected {dim} size {ds.sizes.get(dim)} expected {expected}")

    expected_horizons = [1, 2, 3, 4, 5, 6, 7]
    horizons = [int(value) for value in ds.horizon.values]
    if horizons != expected_horizons:
        issues.append(f"unexpected horizons {horizons}")
    if tuple(ds["valid_time"].dims) != ("time", "horizon"):
        issues.append(f"unexpected valid_time dims {ds['valid_time'].dims}")

    stats = []
    for var in required:
        if var not in ds:
            continue
        arr = ds[var].values
        finite = np.isfinite(arr)
        nan_fraction = 1.0 - float(finite.sum()) / float(finite.size)
        mask_nan_fraction = None
        if mask is not None:
            mask_values = arr[:, :, mask]
            mask_nan_fraction = float(np.isnan(mask_values).mean())
        row = {
            "var": var,
            "min": float(np.nanmin(arr)),
            "max": float(np.nanmax(arr)),
            "mean": float(np.nanmean(arr)),
            "nan_fraction": nan_fraction,
            "mask_nan_fraction": mask_nan_fraction,
        }
        stats.append(row)
        if mask_nan_fraction is not None:
            if mask_nan_fraction > 0.0:
                issues.append(f"{var} contains NaN fraction {mask_nan_fraction:.6f} inside target mask")
        elif nan_fraction > 0.0:
            issues.append(f"{var} contains NaN fraction {nan_fraction:.6f}")
    for row in stats:
        if row["var"] in {"GFS_U10", "GFS_V10"} and (row["min"] < -80 or row["max"] > 80):
            issues.append(f"{row['var']} range suspicious {row['min']:.2f}..{row['max']:.2f}")
        if row["var"] == "GFS_T2M" and (row["min"] < 180 or row["max"] > 330):
            issues.append(f"{row['var']} range suspicious {row['min']:.2f}..{row['max']:.2f}")

    lines = [
        "# GFS Forecast Zarr QC Summary",
        "",
        f"- Path: `{args.zarr}`",
        f"- Target Zarr: `{args.target_zarr}`",
        f"- Sizes: `{dict(ds.sizes)}`",
        f"- Source time range: `{str(ds.time.values[0])[:10]}`..`{str(ds.time.values[-1])[:10]}`",
        f"- Source times: `{int(ds.sizes.get('time', 0))}`",
        f"- Horizons: `{horizons}`",
        f"- Variables: `{list(ds.data_vars)}`",
        "",
        "## Variable Stats",
        "",
    ]
    for row in stats:
        mask_part = ""
        if row["mask_nan_fraction"] is not None:
            mask_part = f", target_mask_nan_fraction=`{row['mask_nan_fraction']:.6f}`"
        lines.append(
            f"- `{row['var']}`: min=`{row['min']:.4f}`, max=`{row['max']:.4f}`, "
            f"mean=`{row['mean']:.4f}`, nan_fraction=`{row['nan_fraction']:.6f}`{mask_part}"
        )
    lines.extend(
        [
            "",
            "## Result",
            "",
            "- GFS forecast Zarr QC: `ready`." if not issues else "- GFS forecast Zarr QC: `not ready`.",
            "",
            "## Issues",
            "",
            *(f"- {issue}" for issue in issues),
            "",
        ]
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines), encoding="utf-8")
    print(f"issues={len(issues)} summary={args.report}", flush=True)
    ds.close()
    if target is not None:
        target.close()
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
