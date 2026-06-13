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
OUT_DIR = ROOT / "data" / "reports" / "gfs_style_full_region" / "weak_error_diagnostics"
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


def zone_masks(source: np.ndarray, target: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
    finite = mask & np.isfinite(source) & np.isfinite(target)
    return {
        "all_valid": finite,
        "open_water_target_lt15": finite & (target < 15.0),
        "ice_edge_target_15_80": finite & (target >= 15.0) & (target < 80.0),
        "consolidated_ice_target_ge80": finite & (target >= 80.0),
        "source_open_target_open": finite & (source < 15.0) & (target < 15.0),
        "source_open_target_ice": finite & (source < 15.0) & (target >= 15.0),
        "source_ice_target_open": finite & (source >= 15.0) & (target < 15.0),
    }


def binary_scores(pred: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    pred_ice = pred >= ICE_THRESHOLD
    target_ice = target >= ICE_THRESHOLD
    intersection = np.logical_and(pred_ice, target_ice).sum()
    union = np.logical_or(pred_ice, target_ice).sum()
    dice_den = pred_ice.sum() + target_ice.sum()
    iou = float(intersection / union) if union else np.nan
    dice = float(2 * intersection / dice_den) if dice_den else np.nan
    return iou, dice


def metrics_for_zone(
    pred: np.ndarray,
    target: np.ndarray,
    persistence: np.ndarray,
    zone: np.ndarray,
) -> dict[str, float | int]:
    valid = zone & np.isfinite(pred) & np.isfinite(target) & np.isfinite(persistence)
    n = int(valid.sum())
    if n == 0:
        return {
            "n_pixels": 0,
            "selector_mae": np.nan,
            "selector_rmse": np.nan,
            "selector_bias": np.nan,
            "selector_iou15": np.nan,
            "selector_dice15": np.nan,
            "persistence_mae": np.nan,
            "persistence_rmse": np.nan,
            "persistence_bias": np.nan,
            "persistence_iou15": np.nan,
            "persistence_dice15": np.nan,
            "delta_mae_vs_persistence": np.nan,
            "delta_rmse_vs_persistence": np.nan,
            "delta_iou15_vs_persistence": np.nan,
        }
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
        "n_pixels": n,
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
    }


def weighted_mean(rows: list[dict[str, object]], value_key: str, weight_key: str = "n_pixels") -> float:
    vals = []
    weights = []
    for row in rows:
        value = float(row[value_key])
        weight = float(row[weight_key])
        if np.isfinite(value) and weight > 0:
            vals.append(value)
            weights.append(weight)
    if not vals:
        return np.nan
    return float(np.average(vals, weights=weights))


def summarize_zone_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, int, str], list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault((str(row["split"]), int(row["horizon_days"]), str(row["zone"])), []).append(row)
    out = []
    metric_keys = [
        "selector_mae",
        "selector_rmse",
        "selector_bias",
        "selector_iou15",
        "selector_dice15",
        "persistence_mae",
        "persistence_rmse",
        "persistence_bias",
        "persistence_iou15",
        "persistence_dice15",
        "delta_mae_vs_persistence",
        "delta_rmse_vs_persistence",
        "delta_iou15_vs_persistence",
    ]
    for (split, horizon, zone), group in sorted(groups.items()):
        row = {
            "split": split,
            "horizon_days": horizon,
            "zone": zone,
            "rows": len(group),
            "dates": len({item["source_date"] for item in group}),
            "n_pixels": int(sum(int(item["n_pixels"]) for item in group)),
        }
        for key in metric_keys:
            row[key] = weighted_mean(group, key)
        out.append(row)
    return out


def summarize_zone_overall(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault((str(row["split"]), str(row["zone"])), []).append(row)
    out = []
    metric_keys = [
        "selector_mae",
        "selector_rmse",
        "selector_bias",
        "selector_iou15",
        "selector_dice15",
        "persistence_mae",
        "persistence_rmse",
        "persistence_bias",
        "persistence_iou15",
        "persistence_dice15",
        "delta_mae_vs_persistence",
        "delta_rmse_vs_persistence",
        "delta_iou15_vs_persistence",
    ]
    for (split, zone), group in sorted(groups.items()):
        row = {
            "split": split,
            "zone": zone,
            "rows": len(group),
            "dates": len({item["source_date"] for item in group}),
            "n_pixels": int(sum(int(item["n_pixels"]) for item in group)),
        }
        for key in metric_keys:
            row[key] = weighted_mean(group, key)
        out.append(row)
    return out


def date_scores(batch_rows: list[dict[str, str]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in batch_rows:
        if row["split"] != "test_weak_sep_oct":
            continue
        groups.setdefault((row["split"], row["source_date"]), []).append(row)
    out = []
    for (split, source_date), group in sorted(groups.items()):
        out.append(
            {
                "split": split,
                "source_date": source_date,
                "rows": len(group),
                "selector_mae": float(np.mean([float(row["selector_mae"]) for row in group])),
                "selector_rmse": float(np.mean([float(row["selector_rmse"]) for row in group])),
                "selector_iou15": float(np.nanmean([float(row["selector_iou15"]) for row in group])),
                "persistence_mae": float(np.mean([float(row["persistence_mae"]) for row in group])),
                "persistence_rmse": float(np.mean([float(row["persistence_rmse"]) for row in group])),
                "persistence_iou15": float(np.nanmean([float(row["persistence_iou15"]) for row in group])),
                "delta_mae_vs_persistence": float(
                    np.mean([float(row["delta_mae_vs_persistence"]) for row in group])
                ),
                "delta_rmse_vs_persistence": float(
                    np.mean([float(row["delta_rmse_vs_persistence"]) for row in group])
                ),
                "delta_iou15_vs_persistence": float(
                    np.nanmean([float(row["delta_iou15_vs_persistence"]) for row in group])
                ),
            }
        )
    return out


def top_rows(rows: list[dict[str, object]], key: str, reverse: bool, n: int) -> list[dict[str, object]]:
    finite = [row for row in rows if np.isfinite(float(row[key]))]
    return sorted(finite, key=lambda row: float(row[key]), reverse=reverse)[:n]


def write_report(
    out_dir: Path,
    zone_overall: list[dict[str, object]],
    date_summary: list[dict[str, object]],
    top_n: int,
) -> None:
    weak_zones = [row for row in zone_overall if row["split"] == "test_weak_sep_oct"]
    best_rmse = top_rows(date_summary, "delta_rmse_vs_persistence", reverse=False, n=top_n)
    worst_rmse = top_rows(date_summary, "delta_rmse_vs_persistence", reverse=True, n=top_n)
    worst_iou = top_rows(date_summary, "delta_iou15_vs_persistence", reverse=False, n=top_n)
    lines = [
        "# Weak Sep-Oct Error Diagnostics",
        "",
        "This report analyzes exported learned-selector forecasts in the weak September-October regime.",
        "",
        "## Zone Summary",
        "",
        "| Zone | Pixels | Selector MAE | Persistence MAE | dMAE | Selector RMSE | Persistence RMSE | dRMSE | Selector IoU15 | Persistence IoU15 | dIoU | Selector Bias | Persistence Bias |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in weak_zones:
        lines.append(
            f"| {row['zone']} | {row['n_pixels']} | "
            f"{row['selector_mae']:.4f} | {row['persistence_mae']:.4f} | {row['delta_mae_vs_persistence']:.4f} | "
            f"{row['selector_rmse']:.4f} | {row['persistence_rmse']:.4f} | {row['delta_rmse_vs_persistence']:.4f} | "
            f"{row['selector_iou15']:.4f} | {row['persistence_iou15']:.4f} | {row['delta_iou15_vs_persistence']:.4f} | "
            f"{row['selector_bias']:.4f} | {row['persistence_bias']:.4f} |"
        )
    lines.extend(["", "## Best Dates By RMSE Delta", ""])
    lines.extend(date_table(best_rmse))
    lines.extend(["", "## Worst Dates By RMSE Delta", ""])
    lines.extend(date_table(worst_rmse))
    lines.extend(["", "## Worst Dates By IoU Delta", ""])
    lines.extend(date_table(worst_iou))
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Negative dMAE/dRMSE means the learned selector beats persistence.",
            "- Positive dIoU means the selector improves 15% ice-edge overlap.",
            "- Zone rows are weighted by valid pixel count.",
            "",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def date_table(rows: list[dict[str, object]]) -> list[str]:
    lines = [
        "| Date | Selector RMSE | Persistence RMSE | dRMSE | Selector MAE | Persistence MAE | dMAE | Selector IoU15 | Persistence IoU15 | dIoU |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['source_date']} | {row['selector_rmse']:.4f} | {row['persistence_rmse']:.4f} | "
            f"{row['delta_rmse_vs_persistence']:.4f} | {row['selector_mae']:.4f} | "
            f"{row['persistence_mae']:.4f} | {row['delta_mae_vs_persistence']:.4f} | "
            f"{row['selector_iou15']:.4f} | {row['persistence_iou15']:.4f} | "
            f"{row['delta_iou15_vs_persistence']:.4f} |"
        )
    return lines


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sic-zarr", type=Path, default=SIC_ZARR)
    parser.add_argument("--forecast-root", type=Path, default=FORECAST_ROOT)
    parser.add_argument("--batch-csv", type=Path, default=BATCH_CSV)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--top-n", type=int, default=10)
    args = parser.parse_args()

    batch_rows = read_csv(args.batch_csv)
    weak_rows = [row for row in batch_rows if row["split"] == "test_weak_sep_oct"]
    sic_ds = xr.open_zarr(args.sic_zarr, consolidated=True)
    zone_rows = []
    try:
        mask = sic_ds["VALID_ICE_MASK"].values.astype(bool)
        for batch_row in weak_rows:
            source_date = batch_row["source_date"]
            valid_date = batch_row["valid_date"]
            horizon = int(batch_row["horizon_days"])
            forecast_path = args.forecast_root / source_date / f"learned_selector_forecast_{source_date}.nc"
            forecast = xr.open_dataset(forecast_path)
            try:
                source_index = find_time_index(sic_ds, source_date)
                target_index = find_time_index(sic_ds, valid_date)
                source = sic_ds["SIC"].values[source_index].astype("float32")
                target = sic_ds["SIC"].values[target_index].astype("float32")
                pred = forecast["sic_prediction_selector"].sel(horizon=horizon).values.astype("float32")
                persistence = forecast["sic_persistence"].sel(horizon=horizon).values.astype("float32")
                for zone, zone_mask in zone_masks(source, target, mask).items():
                    row = {
                        "split": batch_row["split"],
                        "source_date": source_date,
                        "valid_date": valid_date,
                        "horizon_days": horizon,
                        "zone": zone,
                    }
                    row.update(metrics_for_zone(pred, target, persistence, zone_mask))
                    zone_rows.append(row)
            finally:
                forecast.close()
    finally:
        sic_ds.close()

    zone_by_horizon = summarize_zone_rows(zone_rows)
    zone_overall = summarize_zone_overall(zone_rows)
    date_summary = date_scores(batch_rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "zone_metrics.csv", zone_rows)
    write_csv(args.out_dir / "zone_summary_by_horizon.csv", zone_by_horizon)
    write_csv(args.out_dir / "zone_summary_overall.csv", zone_overall)
    write_csv(args.out_dir / "date_summary.csv", date_summary)
    write_csv(args.out_dir / "best_dates_by_rmse.csv", top_rows(date_summary, "delta_rmse_vs_persistence", False, args.top_n))
    write_csv(args.out_dir / "worst_dates_by_rmse.csv", top_rows(date_summary, "delta_rmse_vs_persistence", True, args.top_n))
    write_csv(args.out_dir / "worst_dates_by_iou.csv", top_rows(date_summary, "delta_iou15_vs_persistence", False, args.top_n))
    write_report(args.out_dir, zone_overall, date_summary, args.top_n)

    print(f"zone_rows={len(zone_rows)}", flush=True)
    print(f"summary={args.out_dir / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
