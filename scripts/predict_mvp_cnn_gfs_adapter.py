from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(".")
MPL_CONFIG_DIR = ROOT / "data" / "reports" / "mvp_cnn_gfs_adapter" / ".matplotlib"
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
MODEL_PATH = ROOT / "data" / "reports" / "mvp_cnn" / "model.pt"
OUT_DIR = ROOT / "data" / "reports" / "mvp_cnn_gfs_adapter"


def date_string(value: np.datetime64 | str) -> str:
    return str(value)[:10]


def find_time_index(ds: xr.Dataset, source_date: str) -> int:
    dates = np.array([date_string(value) for value in ds.time.values])
    matches = np.where(dates == source_date)[0]
    if len(matches) != 1:
        raise ValueError(f"date {source_date} not found")
    return int(matches[0])


def load_model(device: torch.device) -> tuple[torch.nn.Module, dict[str, object]]:
    model_bundle = torch.load(MODEL_PATH, map_location=device)
    config = model_bundle.get("config", {})
    sic_history_days = int(config.get("sic_history_days", DEFAULT_SIC_HISTORY_DAYS))
    model = build_model(
        str(config.get("model", "residual_cnn")),
        in_channels=int(config.get("input_channels", sic_history_days + 4)),
        out_channels=len(config.get("horizons", list(HORIZONS))),
        sic_history_days=sic_history_days,
    )
    model.load_state_dict(model_bundle["model_state_dict"])
    model.to(device)
    model.eval()
    return model, config


def build_feature_tensor(
    sic_ds: xr.Dataset,
    gfs_ds: xr.Dataset,
    sic_index: int,
    gfs_index: int,
    horizon: int,
    sic_history_days: int,
) -> torch.Tensor:
    sic = sic_ds["SIC"].values.astype("float32")
    features = [
        np.nan_to_num(sic[sic_index - offset] / 100.0, nan=0.0, posinf=0.0, neginf=0.0)
        for offset in reversed(range(sic_history_days))
    ]
    h_idx = int(np.where(gfs_ds.horizon.values.astype("int16") == horizon)[0][0])
    features.extend(
        [
            np.nan_to_num(gfs_ds["GFS_U10"].values[gfs_index, h_idx] / 20.0, nan=0.0, posinf=0.0, neginf=0.0),
            np.nan_to_num(gfs_ds["GFS_V10"].values[gfs_index, h_idx] / 20.0, nan=0.0, posinf=0.0, neginf=0.0),
            np.nan_to_num(
                (gfs_ds["GFS_T2M"].values[gfs_index, h_idx] - 273.15) / 30.0,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ),
            np.nan_to_num(
                (sic_ds["SST_ERA5"].values[sic_index].astype("float32") - 273.15) / 10.0,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ),
        ]
    )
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
) -> Path:
    mask = sic_ds["VALID_ICE_MASK"].values.astype(bool)
    horizons = np.array(list(HORIZONS), dtype="int16")
    valid_times = gfs_ds["valid_time"].values[gfs_index]
    source = sic_ds["SIC"].values[sic_index].astype("float32")
    persistence = np.stack([source.copy() for _ in HORIZONS])
    out = xr.Dataset(
        data_vars={
            "sic_prediction_gfs_adapter": (("horizon", "y", "x"), np.stack([masked(row, mask) for row in pred])),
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
            "model_path": str(MODEL_PATH),
            "sic_source": str(SIC_ZARR),
            "gfs_source": str(GFS_ZARR),
            "adapter_note": "GFS forecast fields are used as inference-time replacements for ERA5 U10/V10/T2M channels; SST remains ERA5 at source date.",
        },
    )
    path = out_dir / f"gfs_adapter_forecast_{source_date}.nc"
    out.to_netcdf(path)
    return path


def draw_png(source: np.ndarray, pred: np.ndarray, persistence: np.ndarray, mask: np.ndarray, source_date: str, valid_date: str, horizon: int, path: Path) -> None:
    arrays = [
        ("SIC source", masked(source, mask), "sic"),
        ("GFS-adapter prediction", masked(pred, mask), "sic"),
        ("Persistence", masked(persistence, mask), "sic"),
        ("Prediction - persistence", masked(pred - persistence, mask), "err"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), constrained_layout=True)
    fig.suptitle(f"GFS adapter forecast: {source_date} -> {valid_date} (+{horizon}d)", fontsize=13)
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


def write_summary(source_date: str, nc_path: Path, png_paths: list[Path], out_dir: Path) -> None:
    lines = [
        "# GFS Adapter Forecast",
        "",
        f"- Source date: `{source_date}`",
        f"- NetCDF: `{nc_path}`",
        f"- Model: `{MODEL_PATH}`",
        f"- SIC source: `{SIC_ZARR}`",
        f"- GFS source: `{GFS_ZARR}`",
        "",
        "## PNG Panels",
        "",
        *(f"- `{path}`" for path in png_paths),
        "",
        "## Notes",
        "",
        "- This is an operational smoke adapter, not a separately trained GFS model.",
        "- GFS U10/V10/T2M replace ERA5 U10/V10/T2M at inference time.",
        "- SST still comes from ERA5 at the source SIC date because the MVP model expects an SST channel.",
        "- No future target SIC is required for this forecast output.",
        "",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-date", default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config = load_model(device)
    sic_history_days = int(config.get("sic_history_days", DEFAULT_SIC_HISTORY_DAYS))

    sic_ds = xr.open_zarr(SIC_ZARR, consolidated=True)
    gfs_ds = xr.open_zarr(GFS_ZARR, consolidated=True)
    try:
        source_date = args.source_date or date_string(gfs_ds.time.values[0])
        sic_index = find_time_index(sic_ds, source_date)
        gfs_index = find_time_index(gfs_ds, source_date)
        if sic_index < sic_history_days - 1:
            raise ValueError(f"source date {source_date} does not have {sic_history_days} SIC history days")

        preds = []
        with torch.no_grad():
            for horizon in HORIZONS:
                x = build_feature_tensor(sic_ds, gfs_ds, sic_index, gfs_index, horizon, sic_history_days).to(device)
                pred_all = model(x).cpu().numpy()[0] * 100.0
                preds.append(pred_all[horizon - 1])
        pred = np.stack(preds).astype("float32")

        out_dir = OUT_DIR / source_date
        out_dir.mkdir(parents=True, exist_ok=True)
        nc_path = save_netcdf(source_date, sic_ds, gfs_ds, sic_index, gfs_index, pred, out_dir)

        mask = sic_ds["VALID_ICE_MASK"].values.astype(bool)
        source = sic_ds["SIC"].values[sic_index].astype("float32")
        png_paths = []
        for horizon in HORIZONS:
            valid_date = date_string(gfs_ds["valid_time"].values[gfs_index, horizon - 1])
            path = out_dir / f"gfs_adapter_{source_date}_plus_{horizon}.png"
            draw_png(source, pred[horizon - 1], source, mask, source_date, valid_date, horizon, path)
            png_paths.append(path)
        write_summary(source_date, nc_path, png_paths, out_dir)
    finally:
        sic_ds.close()
        gfs_ds.close()

    print(f"wrote {nc_path}", flush=True)
    print(f"summary={out_dir / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
