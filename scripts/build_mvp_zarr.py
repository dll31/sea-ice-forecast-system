from __future__ import annotations

import argparse
import shutil
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt


ROOT = Path(".")
START = date(2022, 5, 1)
END = date(2026, 4, 25)
SWITCH = date(2023, 4, 25)
REGION_PRESETS = {
    "mvp": {
        "region_name": "Barents-Kara shelf MVP",
        "source_region": "barents_kara_mvp",
        "bbox": {"lat_min": 70.0, "lat_max": 80.0, "lon_min": 30.0, "lon_max": 75.0},
        "era5_dir": ROOT / "data" / "raw" / "era5",
        "output": ROOT / "data" / "processed" / "mvp_barents_kara.zarr",
    },
    "full": {
        "region_name": "Barents-Kara full region",
        "source_region": "barents_kara_full",
        "bbox": {"lat_min": 68.0, "lat_max": 82.0, "lon_min": 20.0, "lon_max": 90.0},
        "era5_dir": ROOT / "data" / "raw" / "era5_full",
        "output": ROOT / "data" / "processed" / "barents_kara_full.zarr",
    },
    "custom": {
        "region_name": "Custom region",
        "source_region": "custom",
        "bbox": {"lat_min": 68.0, "lat_max": 82.0, "lon_min": 20.0, "lon_max": 90.0},
        "era5_dir": ROOT / "data" / "raw" / "era5_full",
        "output": ROOT / "data" / "processed" / "custom_region.zarr",
    },
}


def daterange(start: date, end: date):
    current = start
    while current <= end:
        yield current
        current += timedelta(days=1)


def product_dir(day: date) -> Path:
    name = "osi_408a" if day >= SWITCH else "osi_408"
    return ROOT / "data" / "raw" / "osi_saf" / name


def sic_path(day: date) -> Path:
    return product_dir(day) / f"ice_conc_nh_polstere-100_amsr2_{day:%Y%m%d}1200.nc"


def era5_path(era5_dir: Path, year: int, month: int) -> Path:
    return era5_dir / f"era5_single_levels_{year}_{month:02d}.nc"


def bbox_label(bbox: dict[str, float]) -> str:
    return f"lat {bbox['lat_min']:g}N-{bbox['lat_max']:g}N, lon {bbox['lon_min']:g}E-{bbox['lon_max']:g}E"


def find_osi_subset(bbox: dict[str, float]) -> tuple[slice, slice, np.ndarray, np.ndarray, np.ndarray]:
    sample = sic_path(START)
    ds = xr.open_dataset(sample)
    lat = ds["lat"].values
    lon = ds["lon"].values
    mask = (
        (lat >= bbox["lat_min"])
        & (lat <= bbox["lat_max"])
        & (lon >= bbox["lon_min"])
        & (lon <= bbox["lon_max"])
    )
    ys, xs = np.where(mask)
    y_slice = slice(int(ys.min()), int(ys.max()) + 1)
    x_slice = slice(int(xs.min()), int(xs.max()) + 1)
    sub_lat = ds["lat"].isel(yc=y_slice, xc=x_slice).values.astype("float32")
    sub_lon = ds["lon"].isel(yc=y_slice, xc=x_slice).values.astype("float32")
    region_mask = (
        (sub_lat >= bbox["lat_min"])
        & (sub_lat <= bbox["lat_max"])
        & (sub_lon >= bbox["lon_min"])
        & (sub_lon <= bbox["lon_max"])
    )
    ds.close()
    return y_slice, x_slice, sub_lat, sub_lon, region_mask


def split_for_day(day: date) -> str:
    if day <= date(2024, 4, 30):
        return "train"
    if day <= date(2025, 4, 30):
        return "val"
    return "test"


def load_sic(days: list[date], y_slice: slice, x_slice: slice, region_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_size, x_size = region_mask.shape
    sic = np.full((len(days), y_size, x_size), np.nan, dtype="float32")
    finite_seen = np.zeros((y_size, x_size), dtype=bool)
    for i, day in enumerate(days):
        ds = xr.open_dataset(sic_path(day))
        arr = ds["ice_conc"].isel(time=0, yc=y_slice, xc=x_slice).values.astype("float32")
        arr[~region_mask] = np.nan
        sic[i] = arr
        finite_seen |= np.isfinite(arr)
        ds.close()
        if (i + 1) % 100 == 0 or i == len(days) - 1:
            print(f"SIC {i + 1}/{len(days)} {day}", flush=True)
    valid_ice_mask = region_mask & finite_seen
    land_mask = region_mask & ~finite_seen
    return sic, land_mask, valid_ice_mask


def interpolate_month(path: Path, target_lat: np.ndarray, target_lon: np.ndarray) -> dict[str, xr.DataArray]:
    ds = xr.open_dataset(path)
    daily = ds.resample(valid_time="1D").mean()
    lat = daily["latitude"].values
    lon = daily["longitude"].values

    if lat[0] > lat[-1]:
        daily = daily.sortby("latitude")
        lat = daily["latitude"].values

    points = np.column_stack([target_lat.ravel(), target_lon.ravel()])
    y_size, x_size = target_lat.shape
    result: dict[str, xr.DataArray] = {}
    for var in ["u10", "v10", "t2m", "sst"]:
        values = daily[var].values.astype("float32")
        out = np.full((values.shape[0], y_size, x_size), np.nan, dtype="float32")
        for t in range(values.shape[0]):
            interp = RegularGridInterpolator(
                (lat, lon),
                values[t],
                bounds_error=False,
                fill_value=np.nan,
            )
            out[t] = interp(points).reshape(y_size, x_size).astype("float32")
        result[var] = xr.DataArray(out, coords={"time": pd.to_datetime(daily["valid_time"].values)}, dims=("time", "y", "x"))
    ds.close()
    return result


def load_era5(
    days: list[date],
    target_lat: np.ndarray,
    target_lon: np.ndarray,
    region_mask: np.ndarray,
    era5_dir: Path,
) -> dict[str, np.ndarray]:
    y_size, x_size = region_mask.shape
    arrays = {
        "u10": np.full((len(days), y_size, x_size), np.nan, dtype="float32"),
        "v10": np.full((len(days), y_size, x_size), np.nan, dtype="float32"),
        "t2m": np.full((len(days), y_size, x_size), np.nan, dtype="float32"),
        "sst": np.full((len(days), y_size, x_size), np.nan, dtype="float32"),
    }
    day_to_index = {pd.Timestamp(day): i for i, day in enumerate(days)}
    months = sorted({(day.year, day.month) for day in days})
    for month_i, (year, month) in enumerate(months, start=1):
        path = era5_path(era5_dir, year, month)
        if not path.exists():
            raise FileNotFoundError(f"ERA5 file not found: {path}")
        month_data = interpolate_month(path, target_lat, target_lon)
        for var, da in month_data.items():
            for t in da["time"].values:
                ts = pd.Timestamp(t).normalize()
                idx = day_to_index.get(ts)
                if idx is None:
                    continue
                arr = da.sel(time=t).values.astype("float32")
                arr[~region_mask] = np.nan
                arrays[var][idx] = arr
        print(f"ERA5 {month_i}/{len(months)} {year}-{month:02d}", flush=True)
    return arrays


def fill_feature_nans(arrays: dict[str, np.ndarray], valid_mask: np.ndarray) -> None:
    for var, values in arrays.items():
        for t in range(values.shape[0]):
            arr = values[t]
            needs_fill = valid_mask & ~np.isfinite(arr)
            if not needs_fill.any():
                continue
            finite = np.isfinite(arr)
            if not finite.any():
                raise ValueError(f"{var} has no finite values at time index {t}")
            _, indices = distance_transform_edt(~finite, return_indices=True)
            filled = arr[tuple(indices)]
            arr[needs_fill] = filled[needs_fill]
            values[t] = arr


def build_dataset(
    *,
    start: date,
    end: date,
    bbox: dict[str, float],
    region_name: str,
    source_region: str,
    era5_dir: Path,
    sic_only: bool,
) -> xr.Dataset:
    days = list(daterange(start, end))
    time = pd.to_datetime([day.isoformat() for day in days])
    y_slice, x_slice, lat, lon, region_mask = find_osi_subset(bbox)
    print(f"subset yc={y_slice.start}:{y_slice.stop} xc={x_slice.start}:{x_slice.stop} shape={region_mask.shape}", flush=True)

    sic, land_mask, valid_ice_mask = load_sic(days, y_slice, x_slice, region_mask)
    splits = np.array([split_for_day(day) for day in days], dtype=object)

    data_vars = {
        "SIC": (("time", "y", "x"), sic),
        "REGION_MASK": (("y", "x"), region_mask),
        "LAND_MASK": (("y", "x"), land_mask),
        "VALID_ICE_MASK": (("y", "x"), valid_ice_mask),
        "split": (("time",), splits),
    }
    if sic_only:
        empty = np.full_like(sic, np.nan, dtype="float32")
        data_vars.update(
            {
                "U10_ERA5": (("time", "y", "x"), empty.copy()),
                "V10_ERA5": (("time", "y", "x"), empty.copy()),
                "T2M_ERA5": (("time", "y", "x"), empty.copy()),
                "SST_ERA5": (("time", "y", "x"), empty.copy()),
            }
        )
    else:
        era5 = load_era5(days, lat, lon, region_mask, era5_dir)
        fill_feature_nans(era5, valid_ice_mask)
        data_vars.update(
            {
                "U10_ERA5": (("time", "y", "x"), era5["u10"]),
                "V10_ERA5": (("time", "y", "x"), era5["v10"]),
                "T2M_ERA5": (("time", "y", "x"), era5["t2m"]),
                "SST_ERA5": (("time", "y", "x"), era5["sst"]),
            }
        )

    ds = xr.Dataset(
        data_vars=data_vars,
        coords={
            "time": time,
            "y": np.arange(region_mask.shape[0], dtype="int32"),
            "x": np.arange(region_mask.shape[1], dtype="int32"),
            "lat": (("y", "x"), lat),
            "lon": (("y", "x"), lon),
        },
        attrs={
            "region_name": region_name,
            "source_region": source_region,
            "bbox": bbox_label(bbox),
            "period_start": start.isoformat(),
            "period_end": end.isoformat(),
            "target_products": "OSI SAF OSI-408 until 2023-04-24; OSI-408-a from 2023-04-25",
            "era5_variables": "not loaded; SIC-only operational build" if sic_only else "u10, v10, t2m, sst daily means",
            "era5_dir": str(era5_dir),
            "split_dates": "train until 2024-04-30; val 2024-05-01..2025-04-30; test from 2025-05-01",
            "osi_y_slice": f"{y_slice.start}:{y_slice.stop}",
            "osi_x_slice": f"{x_slice.start}:{x_slice.stop}",
            "sic_only": str(bool(sic_only)),
        },
    )
    for var in ["SIC", "U10_ERA5", "V10_ERA5", "T2M_ERA5", "SST_ERA5"]:
        ds[var].encoding = {"chunks": (30, region_mask.shape[0], region_mask.shape[1])}
    return ds


def resolve_config(args: argparse.Namespace) -> dict[str, object]:
    preset = REGION_PRESETS[args.region].copy()
    bbox = dict(preset["bbox"])
    for key in ["lat_min", "lat_max", "lon_min", "lon_max"]:
        value = getattr(args, key)
        if value is not None:
            bbox[key] = float(value)

    source_region = str(preset["source_region"])
    region_name = str(preset["region_name"])
    if args.region_name:
        region_name = args.region_name
    if args.region == "custom" or any(getattr(args, key) is not None for key in ["lat_min", "lat_max", "lon_min", "lon_max"]):
        source_region = args.source_region or "custom"
        if not args.region_name:
            region_name = "Custom region"

    output = args.output or Path(preset["output"])
    era5_dir = args.era5_dir or Path(preset["era5_dir"])
    return {
        "bbox": bbox,
        "region_name": region_name,
        "source_region": source_region,
        "era5_dir": Path(era5_dir),
        "output": Path(output),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build SIC/ERA5 Zarr for Barents-Kara regions.")
    parser.add_argument("--region", choices=["mvp", "full", "custom"], default="mvp")
    parser.add_argument("--start", default=START.isoformat())
    parser.add_argument("--end", default=END.isoformat())
    parser.add_argument("--lat-min", type=float)
    parser.add_argument("--lat-max", type=float)
    parser.add_argument("--lon-min", type=float)
    parser.add_argument("--lon-max", type=float)
    parser.add_argument("--region-name")
    parser.add_argument("--source-region")
    parser.add_argument("--era5-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--sic-only", action="store_true", help="Build SIC/mask/coordinate fields without requiring ERA5 files.")
    args = parser.parse_args()

    start = datetime.strptime(args.start, "%Y-%m-%d").date()
    end = datetime.strptime(args.end, "%Y-%m-%d").date()
    if end < start:
        raise SystemExit("--end must be greater than or equal to --start")

    config = resolve_config(args)
    out = Path(config["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        if not args.overwrite:
            raise SystemExit(f"Output already exists: {out}. Pass --overwrite to rebuild it.")
        shutil.rmtree(out)
    ds = build_dataset(
        start=start,
        end=end,
        bbox=config["bbox"],
        region_name=str(config["region_name"]),
        source_region=str(config["source_region"]),
        era5_dir=Path(config["era5_dir"]),
        sic_only=bool(args.sic_only),
    )
    ds.to_zarr(out, mode="w", consolidated=True)
    ds.close()
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
