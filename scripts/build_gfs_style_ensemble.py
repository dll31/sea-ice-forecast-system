from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import xarray as xr


ROOT = Path(".")
DEFAULT_PRIMARY_ROOT = ROOT / "data" / "reports" / "gfs_style_cnn_experiments" / "dilated_short_focus_delta035_60ep" / "forecasts"
DEFAULT_SECONDARY_ROOT = ROOT / "data" / "reports" / "gfs_style_cnn_experiments" / "unet_front_loaded_delta035_60ep" / "forecasts"
DEFAULT_OUT_ROOT = ROOT / "data" / "reports" / "gfs_style_ensemble_forecasts"


def date_string(value: np.datetime64 | str) -> str:
    return str(value)[:10]


def forecast_path(root: Path, source_date: str) -> Path:
    return root / source_date / f"gfs_style_forecast_{source_date}.nc"


def build_ensemble(primary: np.ndarray, secondary: np.ndarray, mode: str, primary_weight: float | None = None) -> np.ndarray:
    if mode == "weighted":
        if primary_weight is None:
            raise ValueError("primary_weight is required for weighted mode")
        return (primary * primary_weight + secondary * (1.0 - primary_weight)).astype("float32")
    if mode == "mean":
        return ((primary + secondary) * 0.5).astype("float32")
    if mode == "dilated_06":
        return (primary * 0.6 + secondary * 0.4).astype("float32")
    if mode == "unet_06":
        return (primary * 0.4 + secondary * 0.6).astype("float32")
    if mode == "horizon_selector":
        out = primary.copy()
        out[0] = secondary[0]
        return out.astype("float32")
    if mode == "h12_unet":
        out = primary.copy()
        out[:2] = secondary[:2]
        return out.astype("float32")
    raise ValueError(f"unknown ensemble mode: {mode}")


def write_forecast(
    source_date: str,
    primary_path: Path,
    secondary_path: Path,
    out_root: Path,
    mode: str,
    primary_weight: float | None = None,
) -> Path:
    primary = xr.open_dataset(primary_path)
    secondary = xr.open_dataset(secondary_path)
    try:
        primary_pred = primary["sic_prediction_gfs_style"].values.astype("float32")
        secondary_pred = secondary["sic_prediction_gfs_style"].values.astype("float32")
        pred = build_ensemble(primary_pred, secondary_pred, mode, primary_weight)

        out = primary.copy(deep=True)
        out["sic_prediction_gfs_style"].values[:] = pred
        out.attrs["ensemble_mode"] = mode
        if primary_weight is not None:
            out.attrs["ensemble_primary_weight"] = float(primary_weight)
        out.attrs["ensemble_primary"] = str(primary_path)
        out.attrs["ensemble_secondary"] = str(secondary_path)
        out.attrs["note"] = "GFS-style ensemble forecast built from two candidate model forecasts."

        out_dir = out_root / source_date
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"gfs_style_forecast_{source_date}.nc"
        out.to_netcdf(path)
        return path
    finally:
        primary.close()
        secondary.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-date", required=True)
    parser.add_argument("--primary-root", type=Path, default=DEFAULT_PRIMARY_ROOT)
    parser.add_argument("--secondary-root", type=Path, default=DEFAULT_SECONDARY_ROOT)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--mode", choices=["mean", "dilated_06", "unet_06", "horizon_selector", "h12_unet", "weighted"], default="mean")
    parser.add_argument("--primary-weight", type=float, default=None)
    args = parser.parse_args()

    primary_path = forecast_path(args.primary_root, args.source_date)
    secondary_path = forecast_path(args.secondary_root, args.source_date)
    if not primary_path.exists():
        raise FileNotFoundError(primary_path)
    if not secondary_path.exists():
        raise FileNotFoundError(secondary_path)

    out_path = write_forecast(args.source_date, primary_path, secondary_path, args.out_root, args.mode, args.primary_weight)
    print(f"wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
