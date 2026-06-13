from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import xarray as xr


ROOT = Path(".")
SIC_ZARR = ROOT / "data" / "processed" / "mvp_barents_kara.zarr"
GFS_ZARR = ROOT / "data" / "processed" / "gfs_barents_kara_forecasts.zarr"
OUT_CSV = ROOT / "data" / "reports" / "gfs_feature_inventory.csv"
OUT_MD = ROOT / "data" / "reports" / "gfs_feature_inventory.md"


def finite_stats(values: np.ndarray) -> dict[str, object]:
    arr = values.astype("float32")
    finite = np.isfinite(arr)
    if not bool(finite.any()):
        return {"finite_pct": 0.0, "min": "", "max": "", "mean": ""}
    valid = arr[finite]
    return {
        "finite_pct": float(finite.mean() * 100.0),
        "min": float(valid.min()),
        "max": float(valid.max()),
        "mean": float(valid.mean()),
    }


def main() -> int:
    gfs = xr.open_zarr(GFS_ZARR, consolidated=True)
    sic = xr.open_zarr(SIC_ZARR, consolidated=True)
    try:
        rows = []
        for name in gfs.data_vars:
            if name == "valid_time":
                continue
            stats = finite_stats(gfs[name].values)
            rows.append(
                {
                    "source": "gfs",
                    "name": name,
                    "dims": " ".join(gfs[name].dims),
                    "shape": "x".join(str(v) for v in gfs[name].shape),
                    **stats,
                    "recommended_use": {
                        "GFS_U10": "future wind u component by horizon; already used",
                        "GFS_V10": "future wind v component by horizon; already used",
                        "GFS_T2M": "future 2m temperature by horizon; already used",
                    }.get(name, "candidate"),
                }
            )
        for name in ["lat", "lon"]:
            stats = finite_stats(sic[name].values)
            rows.append(
                {
                    "source": "sic_grid",
                    "name": name,
                    "dims": " ".join(sic[name].dims),
                    "shape": "x".join(str(v) for v in sic[name].shape),
                    **stats,
                    "recommended_use": "static normalized spatial coordinate channel",
                }
            )
        rows.extend(
            [
                {
                    "source": "derived",
                    "name": "GFS_WIND_SPEED",
                    "dims": "time horizon y x",
                    "shape": "same as GFS_U10",
                    "finite_pct": "",
                    "min": "",
                    "max": "",
                    "mean": "",
                    "recommended_use": "sqrt(U10^2 + V10^2), normalized by 25 m/s",
                },
                {
                    "source": "derived",
                    "name": "DOY_SIN/DOY_COS",
                    "dims": "y x",
                    "shape": "same as SIC grid",
                    "finite_pct": "",
                    "min": "-1",
                    "max": "1",
                    "mean": "",
                    "recommended_use": "seasonal source-date channels",
                },
            ]
        )

        OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
        with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["source", "name", "dims", "shape", "finite_pct", "min", "max", "mean", "recommended_use"],
            )
            writer.writeheader()
            writer.writerows(rows)

        lines = [
            "# GFS Feature Inventory",
            "",
            f"- GFS Zarr: `{GFS_ZARR}`",
            f"- SIC Zarr: `{SIC_ZARR}`",
            f"- GFS dates: `{str(gfs.time.values[0])[:10]}..{str(gfs.time.values[-1])[:10]}`",
            f"- GFS horizons: `{', '.join(str(int(v)) for v in gfs.horizon.values)}`",
            f"- CSV: `{OUT_CSV}`",
            "",
            "## Available And Derived Features",
            "",
            "| Source | Name | Dims | Shape | Finite % | Use |",
            "| --- | --- | --- | --- | ---: | --- |",
        ]
        for row in rows:
            finite = row["finite_pct"]
            finite_text = f"{finite:.2f}" if isinstance(finite, float) else str(finite)
            lines.append(
                f"| {row['source']} | {row['name']} | {row['dims']} | {row['shape']} | "
                f"{finite_text} | {row['recommended_use']} |"
            )
        lines.extend(
            [
                "",
                "## Recommended Next Feature Set",
                "",
                "`gfs_static_time`: existing SIC history + GFS U10/V10/T2M for +1..+7 + derived wind speed for +1..+7 + normalized lat/lon + day-of-year sin/cos.",
                "",
                "Pressure, radiation, precipitation, and other GFS variables are not present in the current Zarr. They require expanding `scripts/download_gfs.py` and `scripts/build_gfs_zarr.py` before they can be used.",
                "",
            ]
        )
        OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    finally:
        gfs.close()
        sic.close()
    print(f"csv={OUT_CSV}", flush=True)
    print(f"summary={OUT_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
