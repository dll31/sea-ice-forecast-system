from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr


ROOT = Path(".")
ZARR = ROOT / "data" / "processed" / "mvp_barents_kara.zarr"
REPORT = ROOT / "data" / "reports" / "mvp_zarr_qc_summary.md"


def main() -> int:
    ds = xr.open_zarr(ZARR, consolidated=True)
    required = [
        "SIC",
        "U10_ERA5",
        "V10_ERA5",
        "T2M_ERA5",
        "SST_ERA5",
        "REGION_MASK",
        "LAND_MASK",
        "VALID_ICE_MASK",
        "split",
    ]
    issues: list[str] = []
    for var in required:
        if var not in ds:
            issues.append(f"missing variable {var}")

    region = ds["REGION_MASK"].values.astype(bool)
    valid_mask = ds["VALID_ICE_MASK"].values.astype(bool)
    region_count = int(region.sum())
    valid_ice_count = int(ds["VALID_ICE_MASK"].values.astype(bool).sum())
    land_count = int(ds["LAND_MASK"].values.astype(bool).sum())

    stats = []
    for var in ["SIC", "U10_ERA5", "V10_ERA5", "T2M_ERA5", "SST_ERA5"]:
        arr = ds[var].values
        inside = arr[:, region]
        finite = np.isfinite(inside)
        nan_fraction = 1.0 - float(finite.sum()) / float(finite.size)
        stats.append(
            {
                "var": var,
                "min": float(np.nanmin(inside)),
                "max": float(np.nanmax(inside)),
                "mean": float(np.nanmean(inside)),
                "nan_fraction": nan_fraction,
            }
        )
        if var != "SIC":
            valid = arr[:, valid_mask]
            valid_nan_fraction = 1.0 - float(np.isfinite(valid).sum()) / float(valid.size)
            if valid_nan_fraction > 0.0:
                issues.append(f"{var} nan_fraction inside VALID_ICE_MASK is non-zero: {valid_nan_fraction:.6f}")

    split_array = np.array([str(value) for value in ds["split"].values], dtype=object)
    split_values, split_counts = np.unique(split_array, return_counts=True)
    split_summary = dict(zip(split_values.tolist(), split_counts.astype(int).tolist()))
    expected_splits = {"train": 731, "val": 365, "test": 360}
    if split_summary != expected_splits:
        issues.append(f"unexpected split counts: {split_summary}, expected {expected_splits}")

    first_time = str(ds.time.values[0])[:10]
    last_time = str(ds.time.values[-1])[:10]
    if first_time != "2022-05-01" or last_time != "2026-04-25":
        issues.append(f"unexpected time range {first_time}..{last_time}")
    if int(ds.sizes["time"]) != 1456:
        issues.append(f"unexpected time size {ds.sizes['time']}")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# MVP Zarr QC Summary",
        "",
        "## Dataset",
        "",
        f"- Path: `{ZARR}`",
        f"- Sizes: `{dict(ds.sizes)}`",
        f"- Time range: `{first_time} - {last_time}`",
        f"- Variables: `{list(ds.data_vars)}`",
        "",
        "## Masks",
        "",
        f"- REGION_MASK pixels: `{region_count}`",
        f"- VALID_ICE_MASK pixels: `{valid_ice_count}`",
        f"- LAND_MASK pixels: `{land_count}`",
        "",
        "## Splits",
        "",
        f"- Split counts: `{split_summary}`",
        "",
        "## Variable Stats Inside REGION_MASK",
        "",
    ]
    for row in stats:
        lines.append(
            f"- `{row['var']}`: min=`{row['min']:.4f}`, max=`{row['max']:.4f}`, "
            f"mean=`{row['mean']:.4f}`, nan_fraction=`{row['nan_fraction']:.6f}`"
        )
    lines.extend(
        [
            "",
            "## Итог",
            "",
            "- Processed MVP Zarr: `готов`." if not issues else "- Processed MVP Zarr: `не готов`.",
            "",
            "## Issues",
            "",
            *(f"- {issue}" for issue in issues),
            "",
        ]
    )
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"issues={len(issues)}")
    ds.close()
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
