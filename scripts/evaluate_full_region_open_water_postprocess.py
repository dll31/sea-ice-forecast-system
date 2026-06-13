from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import xarray as xr


ROOT = Path(".")
SIC_ZARR = ROOT / "data" / "processed" / "barents_kara_full.zarr"
FORECAST_ROOT = ROOT / "data" / "reports" / "gfs_style_full_region" / "selector_forecasts"
BATCH_CSV = ROOT / "data" / "reports" / "gfs_style_full_region" / "selector_forecast_backtest_batch" / "batch_metrics.csv"
OUT_DIR = ROOT / "data" / "reports" / "gfs_style_full_region" / "open_water_postprocess"
ICE_THRESHOLD = 15.0


def date_string(value: np.datetime64 | str) -> str:
    return str(value)[:10]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def find_time_index(ds: xr.Dataset, date: str) -> int:
    dates = np.array([date_string(value) for value in ds.time.values])
    matches = np.where(dates == date)[0]
    if len(matches) != 1:
        raise ValueError(f"date {date} not found or not unique")
    return int(matches[0])


def local_max(arr: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return np.nan_to_num(arr.astype("float32"), nan=0.0)
    padded = np.pad(np.nan_to_num(arr.astype("float32"), nan=0.0), radius, mode="edge")
    out = np.zeros_like(arr, dtype="float32")
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            out = np.maximum(out, padded[dy : dy + arr.shape[0], dx : dx + arr.shape[1]])
    return out


def apply_config(pred: np.ndarray, source: np.ndarray, config: dict[str, float | int]) -> np.ndarray:
    radius = int(config["radius"])
    local_source = local_max(source, radius)
    suppress = (
        (source <= float(config["source_thr"]))
        & (local_source <= float(config["local_thr"]))
        & (pred <= float(config["pred_thr"]))
    )
    out = pred.copy()
    out[suppress] *= float(config["factor"])
    return out


def binary_scores(pred: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    pred_ice = pred >= ICE_THRESHOLD
    target_ice = target >= ICE_THRESHOLD
    intersection = np.logical_and(pred_ice, target_ice).sum()
    union = np.logical_or(pred_ice, target_ice).sum()
    dice_den = pred_ice.sum() + target_ice.sum()
    iou = float(intersection / union) if union else np.nan
    dice = float(2 * intersection / dice_den) if dice_den else np.nan
    return iou, dice


def metrics(pred: np.ndarray, target: np.ndarray, persistence: np.ndarray, mask: np.ndarray) -> dict[str, float | int]:
    valid = mask & np.isfinite(pred) & np.isfinite(target) & np.isfinite(persistence)
    p = pred[valid].astype("float32")
    t = target[valid].astype("float32")
    base = persistence[valid].astype("float32")
    err = p - t
    base_err = base - t
    iou, dice = binary_scores(p, t)
    base_iou, base_dice = binary_scores(base, t)
    mae = float(np.abs(err).mean())
    rmse = float(np.sqrt((err * err).mean()))
    base_mae = float(np.abs(base_err).mean())
    base_rmse = float(np.sqrt((base_err * base_err).mean()))
    return {
        "mae": mae,
        "rmse": rmse,
        "bias": float(err.mean()),
        "iou15": iou,
        "dice15": dice,
        "persistence_mae": base_mae,
        "persistence_rmse": base_rmse,
        "persistence_iou15": base_iou,
        "persistence_dice15": base_dice,
        "delta_mae_vs_persistence": mae - base_mae,
        "delta_rmse_vs_persistence": rmse - base_rmse,
        "delta_iou15_vs_persistence": iou - base_iou,
        "n_pixels": int(valid.sum()),
    }


def configs() -> list[dict[str, float | int | str]]:
    out: list[dict[str, float | int | str]] = [
        {"name": "base_no_postprocess", "radius": 0, "source_thr": -1.0, "local_thr": -1.0, "pred_thr": -1.0, "factor": 1.0}
    ]
    for radius in (1, 2, 4, 6):
        for source_thr in (0.5, 1.0, 2.0, 5.0):
            for local_thr in (1.0, 2.0, 5.0, 10.0):
                for pred_thr in (0.5, 1.0, 2.0, 5.0, 10.0):
                    for factor in (0.0, 0.25, 0.5):
                        out.append(
                            {
                                "name": (
                                    f"ow_r{radius}_src{source_thr:g}_loc{local_thr:g}_"
                                    f"pred{pred_thr:g}_x{factor:g}"
                                ),
                                "radius": radius,
                                "source_thr": source_thr,
                                "local_thr": local_thr,
                                "pred_thr": pred_thr,
                                "factor": factor,
                            }
                        )
    return out


def aggregate(rows: list[dict[str, object]], group_keys: list[str]) -> list[dict[str, object]]:
    metric_keys = [
        "mae",
        "rmse",
        "bias",
        "iou15",
        "dice15",
        "persistence_mae",
        "persistence_rmse",
        "persistence_iou15",
        "persistence_dice15",
        "delta_mae_vs_persistence",
        "delta_rmse_vs_persistence",
        "delta_iou15_vs_persistence",
    ]
    groups: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in group_keys), []).append(row)
    out = []
    for key, group in sorted(groups.items()):
        summary = {group_key: value for group_key, value in zip(group_keys, key)}
        summary["rows"] = len(group)
        summary["dates"] = len({row["source_date"] for row in group})
        for metric in metric_keys:
            summary[metric] = float(np.nanmean([float(row[metric]) for row in group]))
        out.append(summary)
    return out


def score_row(row: dict[str, object]) -> float:
    # Lower is better. Keep the main objective RMSE-first while discouraging large IoU degradation.
    return float(row["delta_rmse_vs_persistence"]) - 0.5 * float(row["delta_iou15_vs_persistence"])


def write_report(out_dir: Path, best_rows: list[dict[str, object]]) -> None:
    lines = [
        "# Full-Region Open-Water Postprocess Sweep",
        "",
        "Postprocessing is applied only to exported weak Sep-Oct selector forecasts.",
        "",
        "## Top Configurations",
        "",
        "| Rank | Config | MAE | RMSE | IoU15 | dMAE | dRMSE | dIoU | Bias |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for idx, row in enumerate(best_rows, start=1):
        lines.append(
            f"| {idx} | {row['config']} | {row['mae']:.4f} | {row['rmse']:.4f} | {row['iou15']:.4f} | "
            f"{row['delta_mae_vs_persistence']:.4f} | {row['delta_rmse_vs_persistence']:.4f} | "
            f"{row['delta_iou15_vs_persistence']:.4f} | {row['bias']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Negative dMAE/dRMSE means the postprocessed selector beats persistence.",
            "- Positive dIoU means the postprocessed selector improves 15% ice-edge overlap.",
            "- The ranking score is RMSE-first with a small IoU term; inspect CSV outputs before promoting a configuration.",
            "",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sic-zarr", type=Path, default=SIC_ZARR)
    parser.add_argument("--forecast-root", type=Path, default=FORECAST_ROOT)
    parser.add_argument("--batch-csv", type=Path, default=BATCH_CSV)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()

    batch_rows = [row for row in read_csv(args.batch_csv) if row["split"] == "test_weak_sep_oct"]
    if args.max_rows:
        batch_rows = batch_rows[: args.max_rows]
    cfgs = configs()
    rows = []
    sic_ds = xr.open_zarr(args.sic_zarr, consolidated=True)
    try:
        mask = sic_ds["VALID_ICE_MASK"].values.astype(bool)
        for position, batch_row in enumerate(batch_rows, start=1):
            source_date = batch_row["source_date"]
            valid_date = batch_row["valid_date"]
            horizon = int(batch_row["horizon_days"])
            source_index = find_time_index(sic_ds, source_date)
            target_index = find_time_index(sic_ds, valid_date)
            source = sic_ds["SIC"].values[source_index].astype("float32")
            target = sic_ds["SIC"].values[target_index].astype("float32")
            forecast_path = args.forecast_root / source_date / f"learned_selector_forecast_{source_date}.nc"
            forecast = xr.open_dataset(forecast_path)
            try:
                pred = forecast["sic_prediction_selector"].sel(horizon=horizon).values.astype("float32")
                persistence = forecast["sic_persistence"].sel(horizon=horizon).values.astype("float32")
            finally:
                forecast.close()
            for cfg in cfgs:
                adjusted = pred if cfg["name"] == "base_no_postprocess" else apply_config(pred, source, cfg)
                row = {
                    "config": cfg["name"],
                    "source_date": source_date,
                    "valid_date": valid_date,
                    "horizon_days": horizon,
                }
                row.update(metrics(adjusted, target, persistence, mask))
                rows.append(row)
            if position % 25 == 0:
                print(f"processed={position}/{len(batch_rows)}", flush=True)
    finally:
        sic_ds.close()

    by_config = aggregate(rows, ["config"])
    by_config_horizon = aggregate(rows, ["config", "horizon_days"])
    ranked = sorted(by_config, key=score_row)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "config_metrics.csv", rows)
    write_csv(args.out_dir / "summary_by_config.csv", by_config)
    write_csv(args.out_dir / "summary_by_config_horizon.csv", by_config_horizon)
    write_csv(args.out_dir / "top_configs.csv", ranked[:25])
    write_report(args.out_dir, ranked[:10])

    print(f"rows={len(rows)} configs={len(cfgs)}", flush=True)
    print(f"best={ranked[0]['config']}", flush=True)
    print(f"summary={args.out_dir / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
