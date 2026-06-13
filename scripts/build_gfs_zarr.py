from __future__ import annotations

import argparse
import csv
import os
import shutil
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.interpolate import RegularGridInterpolator


ROOT = Path(".")
GFS_READER_INVENTORY = ROOT / "data" / "reports" / "gfs_grib_reader_inventory.csv"
SIC_ZARR = ROOT / "data" / "processed" / "mvp_barents_kara.zarr"
OUT_ZARR = ROOT / "data" / "processed" / "gfs_barents_kara_forecasts.zarr"
REPORT = ROOT / "data" / "reports" / "gfs_zarr_summary.md"
EXPECTED_HORIZONS = np.array([1, 2, 3, 4, 5, 6, 7], dtype="int16")


def configure_ecmwflibs() -> str:
    import ecmwflibs

    lib_dir = Path(ecmwflibs.__file__).parent
    os.environ.setdefault("ECCODES_PYTHON_USE_FINDLIBS", "1")
    os.environ["PATH"] = str(lib_dir) + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(lib_dir))
    return str(lib_dir)


def read_inventory(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return [row for row in csv.DictReader(f) if row.get("ok") == "1"]


def read_gfs_file(path: Path) -> xr.Dataset:
    ds10 = xr.open_dataset(
        path,
        engine="cfgrib",
        backend_kwargs={
            "indexpath": "",
            "filter_by_keys": {"typeOfLevel": "heightAboveGround", "level": 10},
        },
    )
    ds2 = xr.open_dataset(
        path,
        engine="cfgrib",
        backend_kwargs={
            "indexpath": "",
            "filter_by_keys": {"typeOfLevel": "heightAboveGround", "level": 2},
        },
    )
    ds = xr.Dataset(
        data_vars={
            "u10": ds10["u10"],
            "v10": ds10["v10"],
            "t2m": ds2["t2m"],
        },
        coords={
            "latitude": ds10.latitude,
            "longitude": ds10.longitude,
            "time": ds10.time,
            "step": ds10.step,
            "valid_time": ds10.valid_time,
        },
    )
    ds10.close()
    ds2.close()
    return ds


def interpolate_to_sic_grid(field: xr.DataArray, target_lat: np.ndarray, target_lon: np.ndarray) -> np.ndarray:
    source_lat = field.latitude.values.astype("float64")
    source_lon = field.longitude.values.astype("float64")
    values = field.values.astype("float32")
    interp_lon = target_lon.astype("float64")

    if source_lat[0] > source_lat[-1]:
        source_lat = source_lat[::-1]
        values = values[::-1, :]
    if np.nanmin(source_lon) >= 0.0 and np.nanmax(source_lon) > 180.0:
        interp_lon = np.where(interp_lon < 0.0, interp_lon + 360.0, interp_lon)

    interpolator = RegularGridInterpolator(
        (source_lat, source_lon),
        values,
        bounds_error=False,
        fill_value=np.nan,
    )
    points = np.column_stack([target_lat.ravel(), interp_lon.ravel()])
    out = interpolator(points).reshape(target_lat.shape)
    return out.astype("float32")


def build_dataset(rows: list[dict[str, str]], sic_zarr: Path) -> tuple[xr.Dataset, list[str]]:
    sic = xr.open_zarr(sic_zarr, consolidated=True)
    try:
        target_lat = sic["lat"].values.astype("float64")
        target_lon = sic["lon"].values.astype("float64")
        y = sic.y.values
        x = sic.x.values

        grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
        for row in rows:
            grouped.setdefault((row["source_date"], row["cycle"]), []).append(row)

        if not grouped:
            raise ValueError("no valid GFS rows found")

        source_times = []
        cycles = []
        valid_time_rows = []
        arrays = {"GFS_U10": [], "GFS_V10": [], "GFS_T2M": []}
        skipped_groups = []
        for (source_date, cycle), group_rows in sorted(grouped.items()):
            group_rows = sorted(group_rows, key=lambda row: int(row["forecast_hour"][1:]))
            horizons = np.array([int(row["forecast_hour"][1:]) // 24 for row in group_rows], dtype="int16")
            if not np.array_equal(horizons, EXPECTED_HORIZONS):
                skipped_groups.append(f"{source_date} {cycle}: expected horizons 1..7, got {horizons.tolist()}")
                continue

            source_times.append(np.datetime64(source_date))
            cycles.append(cycle)
            valid_time_rows.append(np.array([np.datetime64(row["valid_date"]) for row in group_rows]))

            sample_arrays = {"GFS_U10": [], "GFS_V10": [], "GFS_T2M": []}
            for row in group_rows:
                gfs = read_gfs_file(Path(row["path"]))
                try:
                    sample_arrays["GFS_U10"].append(interpolate_to_sic_grid(gfs["u10"], target_lat, target_lon))
                    sample_arrays["GFS_V10"].append(interpolate_to_sic_grid(gfs["v10"], target_lat, target_lon))
                    sample_arrays["GFS_T2M"].append(interpolate_to_sic_grid(gfs["t2m"], target_lat, target_lon))
                finally:
                    gfs.close()
            for var in arrays:
                arrays[var].append(np.stack(sample_arrays[var]))

        if not source_times:
            raise ValueError("no complete GFS source-date groups found")

        ds = xr.Dataset(
            data_vars={
                "GFS_U10": (("time", "horizon", "y", "x"), np.stack(arrays["GFS_U10"])),
                "GFS_V10": (("time", "horizon", "y", "x"), np.stack(arrays["GFS_V10"])),
                "GFS_T2M": (("time", "horizon", "y", "x"), np.stack(arrays["GFS_T2M"])),
            },
            coords={
                "time": np.array(source_times),
                "cycle": ("time", np.array(cycles, dtype=object)),
                "horizon": EXPECTED_HORIZONS,
                "valid_time": (("time", "horizon"), np.stack(valid_time_rows)),
                "y": y,
                "x": x,
                "lat": (("y", "x"), target_lat.astype("float32")),
                "lon": (("y", "x"), target_lon.astype("float32")),
            },
            attrs={
                "source": "NOAA GFS 0.25 degree via NOMADS/AWS filtered GRIB2",
                "sic_grid_source": str(sic_zarr),
                "variables": "UGRD 10m, VGRD 10m, TMP 2m",
            },
        )
        return ds, skipped_groups
    finally:
        sic.close()


def write_summary(ds: xr.Dataset, out_zarr: Path, sic_zarr: Path, report: Path, lib_dir: str, skipped_groups: list[str]) -> None:
    lines = [
        "# GFS Forecast Zarr Summary",
        "",
        f"- Path: `{out_zarr}`",
        f"- SIC grid source: `{sic_zarr}`",
        f"- ecCodes library dir: `{lib_dir}`",
        f"- Sizes: `{dict(ds.sizes)}`",
        f"- Source time range: `{str(ds.time.values[0])[:10]}`..`{str(ds.time.values[-1])[:10]}`",
        f"- Source times: `{int(ds.sizes['time'])}`",
        f"- Horizons: `{', '.join(str(int(h)) for h in ds.horizon.values)}`",
        f"- Variables: `{list(ds.data_vars)}`",
        "",
        "## Variable Stats",
        "",
    ]
    for var in ["GFS_U10", "GFS_V10", "GFS_T2M"]:
        arr = ds[var].values
        lines.append(
            f"- `{var}`: min=`{float(np.nanmin(arr)):.4f}`, max=`{float(np.nanmax(arr)):.4f}`, "
            f"mean=`{float(np.nanmean(arr)):.4f}`, nan_fraction=`{float(np.isnan(arr).mean()):.6f}`"
        )
    lines.extend(
        [
            "",
            "## Skipped Source-Date Groups",
            "",
        ]
    )
    if skipped_groups:
        lines.extend(f"- `{group}`" for group in skipped_groups)
    else:
        lines.append("- none")
    lines.extend(
        [
            "",
            "## Result",
            "",
            "- GFS forecast Zarr: `ready for operational smoke inference integration`.",
            "",
        ]
    )
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, default=GFS_READER_INVENTORY)
    parser.add_argument("--target-zarr", "--sic-zarr", dest="sic_zarr", type=Path, default=SIC_ZARR)
    parser.add_argument("--out", type=Path, default=OUT_ZARR)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    lib_dir = configure_ecmwflibs()
    rows = read_inventory(args.inventory)
    ds, skipped_groups = build_dataset(rows, args.sic_zarr)
    if args.out.exists():
        if not args.overwrite:
            raise FileExistsError(f"{args.out} exists; pass --overwrite")
        shutil.rmtree(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ds.to_zarr(args.out, mode="w", consolidated=True)
    write_summary(ds, args.out, args.sic_zarr, args.report, lib_dir, skipped_groups)
    ds.close()
    print(f"wrote {args.out}", flush=True)
    print(f"summary={args.report}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
