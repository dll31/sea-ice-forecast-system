from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

ROOT = Path(".")
MPL_CONFIG_DIR = ROOT / "data" / "reports" / "gfs_style_cnn_forecasts" / ".matplotlib"
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR.resolve()))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import xarray as xr

from train_mvp_cnn import DEFAULT_SIC_HISTORY_DAYS, HORIZONS, build_model


SIC_ZARR = ROOT / "data" / "processed" / "mvp_barents_kara.zarr"
GFS_ZARR = ROOT / "data" / "processed" / "gfs_barents_kara_forecasts.zarr"
DEFAULT_MODEL_PATH = ROOT / "data" / "reports" / "gfs_style_cnn" / "model.pt"
DEFAULT_OUT_DIR = ROOT / "data" / "reports" / "gfs_style_cnn_forecasts"


def date_string(value: np.datetime64 | str) -> str:
    return str(value)[:10]


def find_time_index(ds: xr.Dataset, source_date: str) -> int:
    dates = np.array([date_string(value) for value in ds.time.values])
    matches = np.where(dates == source_date)[0]
    if len(matches) != 1:
        raise ValueError(f"date {source_date} not found")
    return int(matches[0])


def load_model(device: torch.device, model_path: Path) -> tuple[torch.nn.Module, dict[str, object]]:
    model_bundle = torch.load(model_path, map_location=device)
    config = model_bundle.get("config", {})
    sic_history_days = int(config.get("sic_history_days", DEFAULT_SIC_HISTORY_DAYS))
    model = build_model(
        str(config.get("model", "residual_cnn")),
        in_channels=int(config.get("input_channels", sic_history_days + 21)),
        out_channels=len(config.get("horizons", list(HORIZONS))),
        sic_history_days=sic_history_days,
    )
    if "max_delta_normalized_sic" in config:
        model.max_delta = float(config["max_delta_normalized_sic"])
    elif "max_delta" in config:
        model.max_delta = float(config["max_delta"])
    model.load_state_dict(model_bundle["model_state_dict"])
    model.to(device)
    model.eval()
    return model, config


def normalize_coord(values: np.ndarray) -> np.ndarray:
    arr = values.astype("float32")
    finite = np.isfinite(arr)
    low = float(np.nanmin(arr[finite]))
    high = float(np.nanmax(arr[finite]))
    if math.isclose(low, high):
        return np.zeros_like(arr, dtype="float32")
    return (((arr - low) / (high - low)) * 2.0 - 1.0).astype("float32")


def date_doy_channels(date: str, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    day = np.datetime64(date).astype("datetime64[D]")
    year_start = day.astype("datetime64[Y]").astype("datetime64[D]")
    doy = int((day - year_start).astype(int)) + 1
    angle = 2.0 * math.pi * (doy - 1) / 366.0
    return (
        np.full(shape, math.sin(angle), dtype="float32"),
        np.full(shape, math.cos(angle), dtype="float32"),
    )


def canonical_feature_set(config: dict[str, object]) -> str:
    feature_set = str(config.get("feature_set", "gfs_basic"))
    if feature_set == "sic_history_plus_gfs_future_u10_v10_t2m":
        return "gfs_basic"
    if feature_set in {"gfs_basic", "gfs_static_time"}:
        return feature_set
    description = str(config.get("feature_description", ""))
    if "wind_speed_lat_lon_doy" in description:
        return "gfs_static_time"
    return "gfs_basic"


def build_feature_tensor(
    sic_ds: xr.Dataset,
    gfs_ds: xr.Dataset,
    sic_index: int,
    gfs_index: int,
    sic_history_days: int,
    feature_set: str,
    source_date: str,
) -> torch.Tensor:
    sic = sic_ds["SIC"].values.astype("float32")
    features = [
        np.nan_to_num(sic[sic_index - offset] / 100.0, nan=0.0, posinf=0.0, neginf=0.0)
        for offset in reversed(range(sic_history_days))
    ]
    features.extend(
        np.nan_to_num(gfs_ds["GFS_U10"].values[gfs_index, h] / 20.0, nan=0.0, posinf=0.0, neginf=0.0)
        for h in range(len(HORIZONS))
    )
    features.extend(
        np.nan_to_num(gfs_ds["GFS_V10"].values[gfs_index, h] / 20.0, nan=0.0, posinf=0.0, neginf=0.0)
        for h in range(len(HORIZONS))
    )
    features.extend(
        np.nan_to_num((gfs_ds["GFS_T2M"].values[gfs_index, h] - 273.15) / 30.0, nan=0.0, posinf=0.0, neginf=0.0)
        for h in range(len(HORIZONS))
    )
    if feature_set == "gfs_static_time":
        u10 = gfs_ds["GFS_U10"].values[gfs_index]
        v10 = gfs_ds["GFS_V10"].values[gfs_index]
        features.extend(
            np.nan_to_num(np.sqrt(u10[h] ** 2 + v10[h] ** 2) / 25.0, nan=0.0, posinf=0.0, neginf=0.0)
            for h in range(len(HORIZONS))
        )
        lat_norm = np.nan_to_num(normalize_coord(sic_ds.lat.values), nan=0.0, posinf=0.0, neginf=0.0)
        lon_norm = np.nan_to_num(normalize_coord(sic_ds.lon.values), nan=0.0, posinf=0.0, neginf=0.0)
        doy_sin, doy_cos = date_doy_channels(source_date, lat_norm.shape)
        features.extend([lat_norm, lon_norm, doy_sin, doy_cos])
    return torch.from_numpy(np.stack(features).astype("float32"))[None, :, :, :]


def masked(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = arr.astype("float32").copy()
    out[~mask] = np.nan
    return out


def save_netcdf(
    source_date: str,
    sic_ds: xr.Dataset,
    gfs_ds: xr.Dataset,
    sic_index: int,
    gfs_index: int,
    pred: np.ndarray,
    out_dir: Path,
    model_path: Path,
) -> Path:
    mask = sic_ds["VALID_ICE_MASK"].values.astype(bool)
    horizons = np.array(list(HORIZONS), dtype="int16")
    valid_times = gfs_ds["valid_time"].values[gfs_index]
    source = sic_ds["SIC"].values[sic_index].astype("float32")
    persistence = np.stack([source.copy() for _ in HORIZONS])
    out = xr.Dataset(
        data_vars={
            "sic_prediction_gfs_style": (("horizon", "y", "x"), np.stack([masked(row, mask) for row in pred])),
            "sic_persistence": (("horizon", "y", "x"), np.stack([masked(row, mask) for row in persistence])),
            "sic_source": (("y", "x"), masked(source, mask)),
            "GFS_U10": (("horizon", "y", "x"), gfs_ds["GFS_U10"].values[gfs_index].astype("float32")),
            "GFS_V10": (("horizon", "y", "x"), gfs_ds["GFS_V10"].values[gfs_index].astype("float32")),
            "GFS_T2M": (("horizon", "y", "x"), gfs_ds["GFS_T2M"].values[gfs_index].astype("float32")),
        },
        coords={
            "horizon": horizons,
            "time": np.datetime64(source_date),
            "valid_time": ("horizon", valid_times),
            "y": sic_ds.y.values,
            "x": sic_ds.x.values,
            "lat": (("y", "x"), sic_ds.lat.values),
            "lon": (("y", "x"), sic_ds.lon.values),
        },
        attrs={
            "model_path": str(model_path),
            "sic_source": str(SIC_ZARR),
            "gfs_source": str(GFS_ZARR),
            "note": "GFS-style CNN trained directly with GFS U10/V10/T2M forecast fields for horizons +1..+7.",
        },
    )
    path = out_dir / f"gfs_style_forecast_{source_date}.nc"
    out.to_netcdf(path)
    return path


def draw_png(
    source: np.ndarray,
    pred: np.ndarray,
    persistence: np.ndarray,
    mask: np.ndarray,
    source_date: str,
    valid_date: str,
    horizon: int,
    path: Path,
) -> None:
    arrays = [
        ("SIC source", masked(source, mask), "sic"),
        ("GFS-style prediction", masked(pred, mask), "sic"),
        ("Persistence", masked(persistence, mask), "sic"),
        ("Prediction - persistence", masked(pred - persistence, mask), "err"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), constrained_layout=True)
    fig.suptitle(f"GFS-style forecast: {source_date} -> {valid_date} (+{horizon}d)", fontsize=13)
    for ax, (title, arr, kind) in zip(axes.flat, arrays):
        if kind == "sic":
            im = ax.imshow(arr, origin="lower", vmin=0, vmax=100, cmap="Blues")
        else:
            im = ax.imshow(arr, origin="lower", vmin=-50, vmax=50, cmap="RdBu_r")
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def write_summary(source_date: str, nc_path: Path, png_paths: list[Path], out_dir: Path, model_path: Path) -> None:
    lines = [
        "# GFS-Style CNN Forecast",
        "",
        f"- Source date: `{source_date}`",
        f"- NetCDF: `{nc_path}`",
        f"- Model: `{model_path}`",
        f"- SIC source: `{SIC_ZARR}`",
        f"- GFS source: `{GFS_ZARR}`",
        "",
        "## PNG Panels",
        "",
        *(f"- `{path}`" for path in png_paths),
        "",
        "## Notes",
        "",
        "- This model was trained directly with GFS forecast fields, unlike the ERA5-trained GFS adapter.",
        "- No future target SIC is required for forecast output.",
        "",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-date", default=None)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config = load_model(device, args.model_path)
    sic_history_days = int(config.get("sic_history_days", DEFAULT_SIC_HISTORY_DAYS))
    feature_set = canonical_feature_set(config)

    sic_ds = xr.open_zarr(SIC_ZARR, consolidated=True)
    gfs_ds = xr.open_zarr(GFS_ZARR, consolidated=True)
    try:
        source_date = args.source_date or date_string(gfs_ds.time.values[0])
        sic_index = find_time_index(sic_ds, source_date)
        gfs_index = find_time_index(gfs_ds, source_date)
        if sic_index < sic_history_days - 1:
            raise ValueError(f"source date {source_date} does not have {sic_history_days} SIC history days")

        with torch.no_grad():
            x = build_feature_tensor(sic_ds, gfs_ds, sic_index, gfs_index, sic_history_days, feature_set, source_date).to(device)
            pred = model(x).cpu().numpy()[0].astype("float32") * 100.0

        out_dir = args.out_dir / source_date
        out_dir.mkdir(parents=True, exist_ok=True)
        nc_path = save_netcdf(source_date, sic_ds, gfs_ds, sic_index, gfs_index, pred, out_dir, args.model_path)

        mask = sic_ds["VALID_ICE_MASK"].values.astype(bool)
        source = sic_ds["SIC"].values[sic_index].astype("float32")
        png_paths = []
        for horizon in HORIZONS:
            valid_date = date_string(gfs_ds["valid_time"].values[gfs_index, horizon - 1])
            path = out_dir / f"gfs_style_{source_date}_plus_{horizon}.png"
            draw_png(source, pred[horizon - 1], source, mask, source_date, valid_date, horizon, path)
            png_paths.append(path)
        write_summary(source_date, nc_path, png_paths, out_dir, args.model_path)
    finally:
        sic_ds.close()
        gfs_ds.close()

    print(f"wrote {nc_path}", flush=True)
    print(f"summary={out_dir / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
