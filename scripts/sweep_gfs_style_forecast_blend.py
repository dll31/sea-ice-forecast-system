from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import xarray as xr


ROOT = Path(".")
SIC_ZARR = ROOT / "data" / "processed" / "mvp_barents_kara.zarr"


def date_string(value: np.datetime64 | str) -> str:
    return str(value)[:10]


def forecast_path(root: Path, source_date: str) -> Path:
    return root / source_date / f"gfs_style_forecast_{source_date}.nc"


def find_time_index(ds: xr.Dataset, source_date: str) -> int:
    dates = np.array([date_string(value) for value in ds.time.values])
    matches = np.where(dates == source_date)[0]
    if len(matches) != 1:
        raise ValueError(f"date {source_date} not found")
    return int(matches[0])


def metric_row(
    pred: np.ndarray,
    target: np.ndarray,
    persistence: np.ndarray,
    adapter: dict[str, str],
    mask: np.ndarray,
    source_date: str,
    horizon: int,
    weight: float,
) -> dict[str, object]:
    valid = mask & np.isfinite(pred) & np.isfinite(target) & np.isfinite(persistence)
    p = pred[valid].astype("float32")
    t = target[valid].astype("float32")
    s = persistence[valid].astype("float32")
    err = p - t
    perr = s - t
    pred_ice = p >= 15.0
    target_ice = t >= 15.0
    inter = np.logical_and(pred_ice, target_ice).sum()
    union = np.logical_or(pred_ice, target_ice).sum()
    mae = float(np.abs(err).mean())
    rmse = float(np.sqrt((err * err).mean()))
    iou = float(inter / union) if union else np.nan
    adapter_mae = float(adapter.get("adapter_mae", adapter.get("gfs_adapter_mae")))
    adapter_rmse = float(adapter.get("adapter_rmse", adapter.get("gfs_adapter_rmse")))
    adapter_iou = float(adapter.get("adapter_iou15", adapter.get("gfs_adapter_iou15")))
    return {
        "weight_primary": weight,
        "source_date": source_date,
        "horizon_days": horizon,
        "mae": mae,
        "rmse": rmse,
        "iou15": iou,
        "persistence_mae": float(np.abs(perr).mean()),
        "persistence_rmse": float(np.sqrt((perr * perr).mean())),
        "delta_mae_vs_adapter": mae - adapter_mae,
        "delta_rmse_vs_adapter": rmse - adapter_rmse,
        "delta_iou15_vs_adapter": iou - adapter_iou,
    }


def mean(values: list[float]) -> float:
    finite = [value for value in values if value == value]
    return float(sum(finite) / len(finite)) if finite else float("nan")


def read_adapter_rows(path: Path) -> dict[tuple[str, int], dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {(row["source_date"], int(row["horizon_days"])): row for row in rows}


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_summary(path: Path, rows: list[dict[str, object]], primary_root: Path, secondary_root: Path) -> None:
    by_weight: dict[float, list[dict[str, object]]] = {}
    for row in rows:
        by_weight.setdefault(float(row["weight_primary"]), []).append(row)
    lines = [
        "# GFS-Style Forecast Blend Sweep",
        "",
        f"- Primary root: `{primary_root}`",
        f"- Secondary root: `{secondary_root}`",
        f"- Metrics: `{path.parent / 'blend_sweep_metrics.csv'}`",
        "",
        "Negative dMAE/dRMSE and positive dIoU15 are better than the adapter.",
        "",
        "| Primary weight | dMAE | dRMSE | dIoU15 | MAE wins | RMSE wins | IoU wins |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    best_key = None
    best_score = None
    for weight in sorted(by_weight):
        group = by_weight[weight]
        dmae = [float(row["delta_mae_vs_adapter"]) for row in group]
        drmse = [float(row["delta_rmse_vs_adapter"]) for row in group]
        diou = [float(row["delta_iou15_vs_adapter"]) for row in group]
        score = mean(dmae) + 0.5 * mean(drmse) - 10.0 * mean(diou)
        if best_score is None or score < best_score:
            best_score = score
            best_key = weight
        lines.append(
            f"| {weight:.2f} | {mean(dmae):.4f} | {mean(drmse):.4f} | {mean(diou):.4f} | "
            f"{sum(1 for value in dmae if value < 0)}/{len(group)} | "
            f"{sum(1 for value in drmse if value < 0)}/{len(group)} | "
            f"{sum(1 for value in diou if value > 0)}/{len(group)} |"
        )
    lines.extend(["", f"Best balanced weight by internal score: `{best_key:.2f}`", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary-root", type=Path, required=True)
    parser.add_argument("--secondary-root", type=Path, required=True)
    parser.add_argument("--adapter-csv", type=Path, default=ROOT / "data" / "reports" / "gfs_adapter_backtest_full_test" / "batch_metrics.csv")
    parser.add_argument("--dates", nargs="+", required=True)
    parser.add_argument("--weights", nargs="+", type=float, default=[round(i / 20.0, 2) for i in range(0, 21)])
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    adapter_rows = read_adapter_rows(args.adapter_csv)
    sic_ds = xr.open_zarr(SIC_ZARR, consolidated=True)
    all_rows = []
    try:
        mask = sic_ds["VALID_ICE_MASK"].values.astype(bool)
        for source_date in args.dates:
            primary_ds = xr.open_dataset(forecast_path(args.primary_root, source_date))
            secondary_ds = xr.open_dataset(forecast_path(args.secondary_root, source_date))
            try:
                source_index = find_time_index(sic_ds, source_date)
                persistence = sic_ds["SIC"].values[source_index].astype("float32")
                primary = primary_ds["sic_prediction_gfs_style"].values.astype("float32")
                secondary = secondary_ds["sic_prediction_gfs_style"].values.astype("float32")
                for h_idx, horizon in enumerate(primary_ds.horizon.values.astype("int16")):
                    valid_date = date_string(primary_ds.valid_time.values[h_idx])
                    target_index = find_time_index(sic_ds, valid_date)
                    target = sic_ds["SIC"].values[target_index].astype("float32")
                    adapter = adapter_rows[(source_date, int(horizon))]
                    for weight in args.weights:
                        pred = primary[h_idx] * weight + secondary[h_idx] * (1.0 - weight)
                        all_rows.append(metric_row(pred, target, persistence, adapter, mask, source_date, int(horizon), weight))
            finally:
                primary_ds.close()
                secondary_ds.close()
    finally:
        sic_ds.close()

    write_csv(args.out_dir / "blend_sweep_metrics.csv", all_rows)
    write_summary(args.out_dir / "summary.md", all_rows, args.primary_root, args.secondary_root)
    print(f"summary={args.out_dir / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
