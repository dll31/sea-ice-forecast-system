from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import numpy as np

try:
    import ecmwflibs

    lib_dir = Path(ecmwflibs.__file__).parent
    os.environ.setdefault("ECCODES_PYTHON_USE_FINDLIBS", "1")
    os.environ["PATH"] = str(lib_dir) + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(lib_dir))
except ImportError:
    pass

import xarray as xr


ROOT = Path(".")
SIC_ZARR = ROOT / "data" / "processed" / "mvp_barents_kara.zarr"
FORECAST_ROOT = ROOT / "data" / "reports" / "mvp_cnn_gfs_adapter"
OUT_ROOT = ROOT / "data" / "reports" / "gfs_adapter_backtest"


def date_string(value: np.datetime64 | str) -> str:
    return str(value)[:10]


def find_time_index(ds: xr.Dataset, source_date: str) -> int:
    dates = np.array([date_string(value) for value in ds.time.values])
    matches = np.where(dates == source_date)[0]
    if len(matches) != 1:
        raise ValueError(f"date {source_date} not found")
    return int(matches[0])


def metrics(pred: np.ndarray, target: np.ndarray, persistence: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    valid = mask & np.isfinite(pred) & np.isfinite(target) & np.isfinite(persistence)
    if not np.any(valid):
        raise ValueError("no valid cells for metric calculation")

    p = pred[valid].astype("float32")
    t = target[valid].astype("float32")
    base = persistence[valid].astype("float32")

    err = p - t
    base_err = base - t
    pred_ice = p >= 15.0
    target_ice = t >= 15.0
    base_ice = base >= 15.0

    intersection = np.logical_and(pred_ice, target_ice).sum()
    union = np.logical_or(pred_ice, target_ice).sum()
    base_intersection = np.logical_and(base_ice, target_ice).sum()
    base_union = np.logical_or(base_ice, target_ice).sum()
    iou = float(intersection / union) if union else np.nan
    base_iou = float(base_intersection / base_union) if base_union else np.nan

    return {
        "gfs_adapter_mae": float(np.abs(err).mean()),
        "gfs_adapter_rmse": float(np.sqrt((err * err).mean())),
        "gfs_adapter_bias": float(err.mean()),
        "gfs_adapter_iou15": iou,
        "persistence_mae": float(np.abs(base_err).mean()),
        "persistence_rmse": float(np.sqrt((base_err * base_err).mean())),
        "persistence_bias": float(base_err.mean()),
        "persistence_iou15": base_iou,
        "delta_mae_vs_persistence": float(np.abs(err).mean() - np.abs(base_err).mean()),
        "delta_rmse_vs_persistence": float(np.sqrt((err * err).mean()) - np.sqrt((base_err * base_err).mean())),
        "delta_iou15_vs_persistence": float(iou - base_iou),
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_summary(source_date: str, rows: list[dict[str, object]], out_dir: Path, forecast_path: Path) -> None:
    lines = [
        "# GFS Adapter Backtest Against SIC",
        "",
        f"- Source date: `{source_date}`",
        f"- Forecast: `{forecast_path}`",
        f"- Metrics: `{out_dir / 'metrics.csv'}`",
        "",
        "## Skill vs Persistence",
        "",
        "| Horizon | Valid date | GFS MAE | Persistence MAE | dMAE | GFS RMSE | Persistence RMSE | dRMSE | GFS IoU15 | Persistence IoU15 | dIoU |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| +{row['horizon_days']} | {row['valid_date']} | "
            f"{row['gfs_adapter_mae']:.4f} | {row['persistence_mae']:.4f} | {row['delta_mae_vs_persistence']:.4f} | "
            f"{row['gfs_adapter_rmse']:.4f} | {row['persistence_rmse']:.4f} | {row['delta_rmse_vs_persistence']:.4f} | "
            f"{row['gfs_adapter_iou15']:.4f} | {row['persistence_iou15']:.4f} | {row['delta_iou15_vs_persistence']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Negative dMAE/dRMSE means the GFS-adapter forecast beats persistence.",
            "- Positive dIoU means the forecast improves the 15% ice-edge overlap.",
            "- This is a single-date backtest; it validates pipeline compatibility, not production-level skill.",
            "",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-date", required=True)
    parser.add_argument("--forecast", type=Path, default=None)
    args = parser.parse_args()

    source_date = args.source_date
    forecast_path = args.forecast or FORECAST_ROOT / source_date / f"gfs_adapter_forecast_{source_date}.nc"
    if not forecast_path.exists():
        raise FileNotFoundError(forecast_path)

    sic_ds = xr.open_zarr(SIC_ZARR, consolidated=True)
    forecast = xr.open_dataset(forecast_path)
    try:
        source_index = find_time_index(sic_ds, source_date)
        mask = sic_ds["VALID_ICE_MASK"].values.astype(bool)
        persistence = sic_ds["SIC"].values[source_index].astype("float32")
        rows = []
        for h_idx, horizon in enumerate(forecast.horizon.values.astype("int16")):
            valid_date = date_string(forecast.valid_time.values[h_idx])
            target_index = find_time_index(sic_ds, valid_date)
            pred = forecast["sic_prediction_gfs_adapter"].values[h_idx].astype("float32")
            target = sic_ds["SIC"].values[target_index].astype("float32")
            row = {
                "source_date": source_date,
                "horizon_days": int(horizon),
                "valid_date": valid_date,
            }
            row.update(metrics(pred, target, persistence, mask))
            rows.append(row)

        out_dir = OUT_ROOT / source_date
        write_csv(out_dir / "metrics.csv", rows)
        write_summary(source_date, rows, out_dir, forecast_path)
    finally:
        sic_ds.close()
        forecast.close()

    print(f"summary={out_dir / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
