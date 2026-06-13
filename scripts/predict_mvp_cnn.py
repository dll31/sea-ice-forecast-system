from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

ROOT = Path(".")
MPL_CONFIG_DIR = ROOT / "data" / "reports" / "mvp_cnn" / ".matplotlib"
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR.resolve()))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import xarray as xr

from train_mvp_cnn import DEFAULT_SIC_HISTORY_DAYS, HORIZONS, build_model


ZARR = ROOT / "data" / "processed" / "mvp_barents_kara.zarr"
MODEL_PATH = ROOT / "data" / "reports" / "mvp_cnn" / "model.pt"
OUT_DIR = ROOT / "data" / "reports" / "mvp_cnn" / "predictions"
ICE_THRESHOLD = 15.0


def parse_date(value: np.datetime64 | str) -> str:
    return str(value)[:10]


def build_features(ds: xr.Dataset, index: int, sic_history_days: int) -> torch.Tensor:
    sic = ds["SIC"].values.astype("float32")
    features = [
            np.nan_to_num(sic[index - offset] / 100.0, nan=0.0, posinf=0.0, neginf=0.0)
            for offset in reversed(range(sic_history_days))
    ]
    features.extend(
        [
            np.nan_to_num(ds["U10_ERA5"].values[index].astype("float32") / 20.0, nan=0.0, posinf=0.0, neginf=0.0),
            np.nan_to_num(ds["V10_ERA5"].values[index].astype("float32") / 20.0, nan=0.0, posinf=0.0, neginf=0.0),
            np.nan_to_num(
                (ds["T2M_ERA5"].values[index].astype("float32") - 273.15) / 30.0,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ),
            np.nan_to_num(
                (ds["SST_ERA5"].values[index].astype("float32") - 273.15) / 10.0,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ),
        ]
    )
    return torch.from_numpy(np.stack(features).astype("float32"))[None, :, :, :]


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


def find_index(ds: xr.Dataset, date: str, sic_history_days: int) -> int:
    dates = np.array([parse_date(value) for value in ds.time.values])
    matches = np.where(dates == date)[0]
    if len(matches) != 1:
        raise ValueError(f"date {date} not found in {ZARR}")
    index = int(matches[0])
    if index < sic_history_days - 1:
        raise ValueError(f"date {date} is too early: need {sic_history_days} SIC history days")
    if index + max(HORIZONS) >= len(dates):
        raise ValueError(f"date {date} is too late: need targets up to +{max(HORIZONS)} days")
    return index


def masked(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = arr.astype("float32").copy()
    out[~mask] = np.nan
    return out


def compute_metrics(pred: np.ndarray, target: np.ndarray, persistence: np.ndarray, mask: np.ndarray) -> list[dict[str, float]]:
    rows = []
    for h in HORIZONS:
        p = pred[h - 1][mask]
        t = target[h - 1][mask]
        base = persistence[h - 1][mask]
        valid = np.isfinite(p) & np.isfinite(t) & np.isfinite(base)
        err = p[valid] - t[valid]
        base_err = base[valid] - t[valid]
        pred_ice = p[valid] >= ICE_THRESHOLD
        target_ice = t[valid] >= ICE_THRESHOLD
        base_ice = base[valid] >= ICE_THRESHOLD
        pred_union = np.logical_or(pred_ice, target_ice).sum()
        base_union = np.logical_or(base_ice, target_ice).sum()
        rows.append(
            {
                "horizon_days": h,
                "cnn_mae": float(np.abs(err).mean()),
                "persistence_mae": float(np.abs(base_err).mean()),
                "cnn_rmse": float(np.sqrt((err * err).mean())),
                "persistence_rmse": float(np.sqrt((base_err * base_err).mean())),
                "cnn_iou_ice_15": float(np.logical_and(pred_ice, target_ice).sum() / pred_union) if pred_union else np.nan,
                "persistence_iou_ice_15": float(np.logical_and(base_ice, target_ice).sum() / base_union)
                if base_union
                else np.nan,
            }
        )
    return rows


def save_netcdf(
    ds: xr.Dataset,
    date: str,
    index: int,
    pred: np.ndarray,
    target: np.ndarray,
    persistence: np.ndarray,
    mask: np.ndarray,
    out_dir: Path,
) -> Path:
    horizons = np.array(list(HORIZONS), dtype="int16")
    valid_times = ds.time.values[index + horizons]
    out = xr.Dataset(
        data_vars={
            "sic_prediction": (("horizon_days", "y", "x"), np.stack([masked(row, mask) for row in pred])),
            "sic_target": (("horizon_days", "y", "x"), np.stack([masked(row, mask) for row in target])),
            "sic_persistence": (("horizon_days", "y", "x"), np.stack([masked(row, mask) for row in persistence])),
            "sic_error": (("horizon_days", "y", "x"), np.stack([masked(row, mask) for row in pred - target])),
        },
        coords={
            "horizon_days": horizons,
            "valid_time": ("horizon_days", valid_times),
            "y": ds.y.values,
            "x": ds.x.values,
            "lat": (("y", "x"), ds.lat.values),
            "lon": (("y", "x"), ds.lon.values),
        },
        attrs={
            "source_date": date,
            "model_path": str(MODEL_PATH),
            "units": "sea ice concentration percent",
        },
    )
    path = out_dir / f"forecast_{date}.nc"
    out.to_netcdf(path)
    return path


def draw_panel(
    source: np.ndarray,
    target: np.ndarray,
    pred: np.ndarray,
    persistence: np.ndarray,
    mask: np.ndarray,
    date: str,
    valid_date: str,
    horizon: int,
    out_path: Path,
) -> None:
    arrays = [
        ("SIC source", masked(source, mask), "sic"),
        ("Target", masked(target, mask), "sic"),
        ("CNN prediction", masked(pred, mask), "sic"),
        ("Persistence", masked(persistence, mask), "sic"),
        ("CNN error", masked(pred - target, mask), "err"),
        ("CNN - persistence", masked(pred - persistence, mask), "err"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), constrained_layout=True)
    fig.suptitle(f"MVP CNN forecast: {date} -> {valid_date} (+{horizon}d)", fontsize=14)
    for ax, (title, arr, kind) in zip(axes.flat, arrays):
        if kind == "sic":
            im = ax.imshow(arr, origin="lower", vmin=0, vmax=100, cmap="Blues")
        else:
            im = ax.imshow(arr, origin="lower", vmin=-50, vmax=50, cmap="RdBu_r")
        ax.contour(masked(target, mask), levels=[ICE_THRESHOLD], colors="black", linewidths=0.7, origin="lower")
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def write_metrics(date: str, rows: list[dict[str, float]], out_dir: Path) -> Path:
    path = out_dir / f"metrics_{date}.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "horizon_days",
                "cnn_mae",
                "persistence_mae",
                "cnn_rmse",
                "persistence_rmse",
                "cnn_iou_ice_15",
                "persistence_iou_ice_15",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    return path


def predict_date(
    ds: xr.Dataset,
    model: torch.nn.Module,
    device: torch.device,
    date: str,
    out_dir: Path,
    sic_history_days: int,
) -> list[dict[str, float | str]]:
    index = find_index(ds, date, sic_history_days)
    mask = ds["VALID_ICE_MASK"].values.astype(bool)
    with torch.no_grad():
        x = build_features(ds, index, sic_history_days).to(device)
        pred = model(x).cpu().numpy()[0] * 100.0
    target = np.stack([ds["SIC"].values[index + h].astype("float32") for h in HORIZONS])
    source = ds["SIC"].values[index].astype("float32")
    persistence = np.stack([source.copy() for _ in HORIZONS])

    date_dir = out_dir / date
    date_dir.mkdir(parents=True, exist_ok=True)
    nc_path = save_netcdf(ds, date, index, pred, target, persistence, mask, date_dir)
    rows = compute_metrics(pred, target, persistence, mask)
    metrics_path = write_metrics(date, rows, date_dir)
    for h in HORIZONS:
        draw_panel(
            source,
            target[h - 1],
            pred[h - 1],
            persistence[h - 1],
            mask,
            date,
            parse_date(ds.time.values[index + h]),
            h,
            date_dir / f"forecast_{date}_plus_{h}.png",
        )
    print(f"{date}: wrote {nc_path} and {metrics_path}", flush=True)
    return [{"source_date": date, **row} for row in rows]


def write_summary(rows: list[dict[str, float | str]], dates: list[str], out_dir: Path) -> None:
    lines = [
        "# MVP CNN Prediction Samples",
        "",
        "Generated inference samples for selected test dates.",
        "",
        "## Outputs",
        "",
    ]
    for date in dates:
        lines.extend(
            [
                f"- `{date}`:",
                f"  - `forecast_{date}.nc`",
                f"  - `metrics_{date}.csv`",
                "  - `forecast_<date>_plus_<horizon>.png`, horizons `1..7`",
            ]
        )
    lines.extend(
        [
            "",
            "## Metrics",
            "",
            "| Source Date | Horizon | CNN MAE | Persistence MAE | CNN RMSE | Persistence RMSE | CNN IoU | Persistence IoU |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['source_date']} | +{row['horizon_days']} | {row['cnn_mae']:.4f} | "
            f"{row['persistence_mae']:.4f} | {row['cnn_rmse']:.4f} | {row['persistence_rmse']:.4f} | "
            f"{row['cnn_iou_ice_15']:.4f} | {row['persistence_iou_ice_15']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- `nan` IoU can appear when there is no ice above the 15% threshold in the valid comparison area.",
            "- PNG panels show source SIC, target, CNN prediction, persistence, CNN error, and CNN minus persistence.",
            "",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dates", nargs="+", default=["2025-06-15", "2025-09-15", "2026-03-15"])
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config = load_model(device)
    sic_history_days = int(config.get("sic_history_days", DEFAULT_SIC_HISTORY_DAYS))
    ds = xr.open_zarr(ZARR, consolidated=True)
    all_rows = []
    try:
        for date in args.dates:
            all_rows.extend(predict_date(ds, model, device, date, OUT_DIR, sic_history_days))
    finally:
        ds.close()
    write_summary(all_rows, args.dates, OUT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
