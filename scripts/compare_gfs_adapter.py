from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

ROOT = Path(".")
MPL_CONFIG_DIR = ROOT / "data" / "reports" / "gfs_adapter_compatibility" / ".matplotlib"
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR.resolve()))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import xarray as xr

from predict_mvp_cnn_gfs_adapter import build_feature_tensor as build_gfs_feature_tensor
from train_mvp_cnn import DEFAULT_SIC_HISTORY_DAYS, HORIZONS, build_model


SIC_ZARR = ROOT / "data" / "processed" / "mvp_barents_kara.zarr"
GFS_ZARR = ROOT / "data" / "processed" / "gfs_barents_kara_forecasts.zarr"
MODEL_PATH = ROOT / "data" / "reports" / "mvp_cnn" / "model.pt"
OUT_DIR = ROOT / "data" / "reports" / "gfs_adapter_compatibility"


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


def build_era5_feature_tensor(ds: xr.Dataset, index: int, sic_history_days: int) -> torch.Tensor:
    sic = ds["SIC"].values.astype("float32")
    features = [
        np.nan_to_num(sic[index - offset] / 100.0, nan=0.0, posinf=0.0, neginf=0.0)
        for offset in reversed(range(sic_history_days))
    ]
    features.extend(
        [
            np.nan_to_num(ds["U10_ERA5"].values[index].astype("float32") / 20.0, nan=0.0, posinf=0.0, neginf=0.0),
            np.nan_to_num(ds["V10_ERA5"].values[index].astype("float32") / 20.0, nan=0.0, posinf=0.0, neginf=0.0),
            np.nan_to_num((ds["T2M_ERA5"].values[index].astype("float32") - 273.15) / 30.0, nan=0.0, posinf=0.0, neginf=0.0),
            np.nan_to_num((ds["SST_ERA5"].values[index].astype("float32") - 273.15) / 10.0, nan=0.0, posinf=0.0, neginf=0.0),
        ]
    )
    return torch.from_numpy(np.stack(features).astype("float32"))[None, :, :, :]


def masked(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = arr.astype("float32").copy()
    out[~mask] = np.nan
    return out


def compute_rows(era5_pred: np.ndarray, gfs_pred: np.ndarray, persistence: np.ndarray, mask: np.ndarray) -> list[dict[str, float]]:
    rows = []
    for horizon in HORIZONS:
        e = era5_pred[horizon - 1][mask]
        g = gfs_pred[horizon - 1][mask]
        p = persistence[horizon - 1][mask]
        valid = np.isfinite(e) & np.isfinite(g) & np.isfinite(p)
        diff = g[valid] - e[valid]
        gfs_delta = g[valid] - p[valid]
        era5_delta = e[valid] - p[valid]
        rows.append(
            {
                "horizon_days": horizon,
                "gfs_minus_era5_mae": float(np.abs(diff).mean()),
                "gfs_minus_era5_rmse": float(np.sqrt((diff * diff).mean())),
                "gfs_minus_era5_bias": float(diff.mean()),
                "gfs_minus_persistence_mean": float(gfs_delta.mean()),
                "era5_minus_persistence_mean": float(era5_delta.mean()),
            }
        )
    return rows


def draw_panel(source: np.ndarray, era5_pred: np.ndarray, gfs_pred: np.ndarray, mask: np.ndarray, source_date: str, horizon: int, path: Path) -> None:
    arrays = [
        ("SIC source", masked(source, mask), "sic"),
        ("ERA5-style prediction", masked(era5_pred, mask), "sic"),
        ("GFS-adapter prediction", masked(gfs_pred, mask), "sic"),
        ("GFS - ERA5", masked(gfs_pred - era5_pred, mask), "err"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), constrained_layout=True)
    fig.suptitle(f"GFS adapter compatibility: {source_date} (+{horizon}d)", fontsize=13)
    for ax, (title, arr, kind) in zip(axes.flat, arrays):
        if kind == "sic":
            im = ax.imshow(arr, origin="lower", vmin=0, vmax=100, cmap="Blues")
        else:
            im = ax.imshow(arr, origin="lower", vmin=-30, vmax=30, cmap="RdBu_r")
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def write_csv(path: Path, rows: list[dict[str, float]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_netcdf(
    source_date: str,
    sic_ds: xr.Dataset,
    gfs_ds: xr.Dataset,
    sic_index: int,
    gfs_index: int,
    era5_pred: np.ndarray,
    gfs_pred: np.ndarray,
    out_dir: Path,
) -> Path:
    mask = sic_ds["VALID_ICE_MASK"].values.astype(bool)
    source = sic_ds["SIC"].values[sic_index].astype("float32")
    persistence = np.stack([source.copy() for _ in HORIZONS])
    out = xr.Dataset(
        data_vars={
            "sic_prediction_era5_style": (("horizon", "y", "x"), np.stack([masked(row, mask) for row in era5_pred])),
            "sic_prediction_gfs_adapter": (("horizon", "y", "x"), np.stack([masked(row, mask) for row in gfs_pred])),
            "sic_prediction_difference": (("horizon", "y", "x"), np.stack([masked(row, mask) for row in gfs_pred - era5_pred])),
            "sic_persistence": (("horizon", "y", "x"), np.stack([masked(row, mask) for row in persistence])),
            "sic_source": (("y", "x"), masked(source, mask)),
        },
        coords={
            "horizon": np.array(list(HORIZONS), dtype="int16"),
            "time": np.datetime64(source_date),
            "valid_time": ("horizon", gfs_ds["valid_time"].values[gfs_index]),
            "y": sic_ds.y.values,
            "x": sic_ds.x.values,
            "lat": (("y", "x"), sic_ds.lat.values),
            "lon": (("y", "x"), sic_ds.lon.values),
        },
        attrs={
            "model_path": str(MODEL_PATH),
            "note": "Compatibility comparison only; no future target SIC is available for this source date in the current dataset.",
        },
    )
    path = out_dir / f"compatibility_{source_date}.nc"
    out.to_netcdf(path)
    return path


def write_summary(source_date: str, rows: list[dict[str, float]], nc_path: Path, png_paths: list[Path], out_dir: Path, attempted_target_date: str | None) -> None:
    lines = [
        "# GFS Adapter Compatibility",
        "",
        f"- Source date: `{source_date}`",
        f"- NetCDF: `{nc_path}`",
        f"- Metrics: `{out_dir / 'metrics.csv'}`",
        "",
        "## Metrics",
        "",
        "| Horizon | GFS-ERA5 MAE | GFS-ERA5 RMSE | GFS-ERA5 Bias |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| +{row['horizon_days']} | {row['gfs_minus_era5_mae']:.4f} | "
            f"{row['gfs_minus_era5_rmse']:.4f} | {row['gfs_minus_era5_bias']:.4f} |"
        )
    lines.extend(["", "## PNG Panels", ""])
    lines.extend(f"- `{path}`" for path in png_paths)
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- This compares predictions, not forecast skill against target SIC.",
            "- NOMADS returned HTTP 403 for `2026-04-15`, so a target-available GFS backtest was not possible through current operational access.",
            f"- Attempted target-available date: `{attempted_target_date}`." if attempted_target_date else "- No target-available date was attempted in this run.",
            "- Lower GFS-ERA5 MAE/RMSE means smaller feature-source shift.",
            "",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-date", default=None)
    parser.add_argument("--attempted-target-date", default="2026-04-15")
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
        source = sic_ds["SIC"].values[sic_index].astype("float32")
        persistence = np.stack([source.copy() for _ in HORIZONS])

        with torch.no_grad():
            era5_input = build_era5_feature_tensor(sic_ds, sic_index, sic_history_days).to(device)
            era5_pred = model(era5_input).cpu().numpy()[0] * 100.0
            gfs_preds = []
            for horizon in HORIZONS:
                gfs_input = build_gfs_feature_tensor(sic_ds, gfs_ds, sic_index, gfs_index, horizon, sic_history_days).to(device)
                pred_all = model(gfs_input).cpu().numpy()[0] * 100.0
                gfs_preds.append(pred_all[horizon - 1])
            gfs_pred = np.stack(gfs_preds).astype("float32")

        mask = sic_ds["VALID_ICE_MASK"].values.astype(bool)
        rows = compute_rows(era5_pred, gfs_pred, persistence, mask)
        out_dir = OUT_DIR / source_date
        out_dir.mkdir(parents=True, exist_ok=True)
        write_csv(out_dir / "metrics.csv", rows)
        nc_path = save_netcdf(source_date, sic_ds, gfs_ds, sic_index, gfs_index, era5_pred, gfs_pred, out_dir)

        png_paths = []
        for horizon in HORIZONS:
            path = out_dir / f"compatibility_{source_date}_plus_{horizon}.png"
            draw_panel(source, era5_pred[horizon - 1], gfs_pred[horizon - 1], mask, source_date, horizon, path)
            png_paths.append(path)
        write_summary(source_date, rows, nc_path, png_paths, out_dir, args.attempted_target_date)
    finally:
        sic_ds.close()
        gfs_ds.close()

    print(f"summary={out_dir / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
