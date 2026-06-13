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
SIC_ZARR = ROOT / "data" / "processed" / "barents_kara_full.zarr"
FORECAST_ROOT = ROOT / "data" / "reports" / "gfs_style_full_region" / "selector_forecasts"
OUT_ROOT = ROOT / "data" / "reports" / "gfs_style_full_region" / "selector_forecast_backtest"
ICE_THRESHOLD = 15.0


def date_string(value: np.datetime64 | str) -> str:
    return str(value)[:10]


def find_time_index(ds: xr.Dataset, date: str) -> int | None:
    dates = np.array([date_string(value) for value in ds.time.values])
    matches = np.where(dates == date)[0]
    if len(matches) == 0:
        return None
    if len(matches) > 1:
        raise ValueError(f"date {date} is not unique")
    return int(matches[0])


def binary_scores(pred: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    pred_ice = pred >= ICE_THRESHOLD
    target_ice = target >= ICE_THRESHOLD
    intersection = np.logical_and(pred_ice, target_ice).sum()
    union = np.logical_or(pred_ice, target_ice).sum()
    dice_den = pred_ice.sum() + target_ice.sum()
    iou = float(intersection / union) if union else np.nan
    dice = float(2 * intersection / dice_den) if dice_den else np.nan
    return iou, dice


def metrics(pred: np.ndarray, target: np.ndarray, persistence: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    valid = mask & np.isfinite(pred) & np.isfinite(target) & np.isfinite(persistence)
    if not np.any(valid):
        raise ValueError("no valid cells for metric calculation")

    p = pred[valid].astype("float32")
    t = target[valid].astype("float32")
    base = persistence[valid].astype("float32")

    err = p - t
    base_err = base - t
    selector_iou, selector_dice = binary_scores(p, t)
    persistence_iou, persistence_dice = binary_scores(base, t)

    selector_mae = float(np.abs(err).mean())
    selector_rmse = float(np.sqrt((err * err).mean()))
    persistence_mae = float(np.abs(base_err).mean())
    persistence_rmse = float(np.sqrt((base_err * base_err).mean()))
    return {
        "selector_mae": selector_mae,
        "selector_rmse": selector_rmse,
        "selector_bias": float(err.mean()),
        "selector_iou15": selector_iou,
        "selector_dice15": selector_dice,
        "persistence_mae": persistence_mae,
        "persistence_rmse": persistence_rmse,
        "persistence_bias": float(base_err.mean()),
        "persistence_iou15": persistence_iou,
        "persistence_dice15": persistence_dice,
        "delta_mae_vs_persistence": selector_mae - persistence_mae,
        "delta_rmse_vs_persistence": selector_rmse - persistence_rmse,
        "delta_iou15_vs_persistence": selector_iou - persistence_iou,
        "delta_dice15_vs_persistence": selector_dice - persistence_dice,
        "n_pixels": int(valid.sum()),
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def mean_row(rows: list[dict[str, object]]) -> dict[str, float]:
    fields = [
        "selector_mae",
        "selector_rmse",
        "selector_iou15",
        "selector_dice15",
        "persistence_mae",
        "persistence_rmse",
        "persistence_iou15",
        "persistence_dice15",
        "delta_mae_vs_persistence",
        "delta_rmse_vs_persistence",
        "delta_iou15_vs_persistence",
        "delta_dice15_vs_persistence",
    ]
    return {field: float(np.nanmean([float(row[field]) for row in rows])) for field in fields}


def write_summary(
    source_date: str,
    rows: list[dict[str, object]],
    skipped: list[str],
    out_dir: Path,
    forecast_path: Path,
    selected_run: str,
    prediction_variable: str,
) -> None:
    lines = [
        "# Full-Region Selector Forecast Backtest",
        "",
        f"- Source date: `{source_date}`",
        f"- Forecast: `{forecast_path}`",
        f"- Selected run: `{selected_run}`",
        f"- Prediction variable: `{prediction_variable}`",
        f"- Metrics: `{out_dir / 'metrics.csv'}`",
        f"- Available horizons: `{len(rows)}`",
        f"- Skipped horizons: `{len(skipped)}`",
        "",
    ]
    if rows:
        mean = mean_row(rows)
        lines.extend(
            [
                "## Mean Metrics",
                "",
                "| Selector MAE | Persistence MAE | dMAE | Selector RMSE | Persistence RMSE | dRMSE | Selector IoU15 | Persistence IoU15 | dIoU |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                (
                    f"| {mean['selector_mae']:.4f} | {mean['persistence_mae']:.4f} | "
                    f"{mean['delta_mae_vs_persistence']:.4f} | {mean['selector_rmse']:.4f} | "
                    f"{mean['persistence_rmse']:.4f} | {mean['delta_rmse_vs_persistence']:.4f} | "
                    f"{mean['selector_iou15']:.4f} | {mean['persistence_iou15']:.4f} | "
                    f"{mean['delta_iou15_vs_persistence']:.4f} |"
                ),
                "",
                "## Horizon Metrics",
                "",
                "| Horizon | Valid date | Selector MAE | Persistence MAE | dMAE | Selector RMSE | Persistence RMSE | dRMSE | Selector IoU15 | Persistence IoU15 | dIoU | Dice15 |",
                "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in rows:
            lines.append(
                f"| +{row['horizon_days']} | {row['valid_date']} | "
                f"{row['selector_mae']:.4f} | {row['persistence_mae']:.4f} | {row['delta_mae_vs_persistence']:.4f} | "
                f"{row['selector_rmse']:.4f} | {row['persistence_rmse']:.4f} | {row['delta_rmse_vs_persistence']:.4f} | "
                f"{row['selector_iou15']:.4f} | {row['persistence_iou15']:.4f} | {row['delta_iou15_vs_persistence']:.4f} | "
                f"{row['selector_dice15']:.4f} |"
            )
    if skipped:
        lines.extend(["", "## Skipped Horizons", ""])
        lines.extend(f"- {item}" for item in skipped)
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Negative dMAE/dRMSE means the selector forecast beats persistence.",
            "- Positive dIoU/dDice means the selector improves 15% ice-edge overlap.",
            "- This evaluates the exported NetCDF forecast path, not the in-memory validation pipeline.",
            "",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-date", required=True)
    parser.add_argument("--sic-zarr", type=Path, default=SIC_ZARR)
    parser.add_argument("--forecast", type=Path, default=None)
    parser.add_argument("--forecast-root", type=Path, default=FORECAST_ROOT)
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    parser.add_argument("--prediction-variable", default="sic_prediction_selector")
    args = parser.parse_args()

    source_date = args.source_date
    forecast_path = args.forecast or args.forecast_root / source_date / f"learned_selector_forecast_{source_date}.nc"
    if not forecast_path.exists():
        raise FileNotFoundError(forecast_path)

    sic_ds = xr.open_zarr(args.sic_zarr, consolidated=True)
    forecast = xr.open_dataset(forecast_path)
    try:
        source_index = find_time_index(sic_ds, source_date)
        if source_index is None:
            raise ValueError(f"source date {source_date} not found in {args.sic_zarr}")
        mask = sic_ds["VALID_ICE_MASK"].values.astype(bool)
        persistence = forecast["sic_persistence"].values
        if args.prediction_variable not in forecast:
            raise ValueError(f"{args.prediction_variable} not found in {forecast_path}")
        pred = forecast[args.prediction_variable].values.astype("float32")
        selected_run = str(forecast.attrs.get("selected_run", "unknown"))

        rows = []
        skipped = []
        for h_idx, horizon in enumerate(forecast.horizon.values.astype("int16")):
            valid_date = date_string(forecast.valid_time.values[h_idx])
            target_index = find_time_index(sic_ds, valid_date)
            if target_index is None:
                skipped.append(f"+{int(horizon)} valid_date={valid_date}: target SIC is missing")
                continue
            target = sic_ds["SIC"].values[target_index].astype("float32")
            row = {
                "source_date": source_date,
                "selected_run": selected_run,
                "horizon_days": int(horizon),
                "valid_date": valid_date,
            }
            row.update(metrics(pred[h_idx], target, persistence[h_idx], mask))
            rows.append(row)

        out_dir = args.out_root / source_date
        write_csv(out_dir / "metrics.csv", rows)
        if skipped:
            (out_dir / "skipped_horizons.txt").write_text("\n".join(skipped) + "\n", encoding="utf-8")
        write_summary(source_date, rows, skipped, out_dir, forecast_path, selected_run, args.prediction_variable)
    finally:
        sic_ds.close()
        forecast.close()

    print(f"selected_run={selected_run}", flush=True)
    print(f"evaluated_horizons={len(rows)} skipped_horizons={len(skipped)}", flush=True)
    print(f"summary={out_dir / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
