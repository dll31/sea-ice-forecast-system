from __future__ import annotations

import argparse
import csv
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.ndimage import binary_erosion, distance_transform_edt


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FORECAST_DIR = ROOT / "data" / "reports" / "gfs_style_full_region" / "selector_forecasts_calibrated"
DEFAULT_SIC_ZARR = ROOT / "data" / "processed" / "barents_kara_full.zarr"
DEFAULT_OUT_DIR = ROOT / "data" / "reports" / "operational_validation"
ICE_THRESHOLD = 15.0
GRID_CELL_KM = 10.0


def date_text(value: object) -> str:
    return str(value)[:10]


def find_forecasts(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(root.glob("*/learned_selector_forecast_*.nc"))


def edge_mask(mask: np.ndarray, valid: np.ndarray) -> np.ndarray:
    cleaned = np.asarray(mask & valid, dtype=bool)
    if not cleaned.any():
        return np.zeros_like(cleaned, dtype=bool)
    eroded = binary_erosion(cleaned, structure=np.ones((3, 3), dtype=bool), border_value=0)
    return (cleaned ^ eroded) & valid


def edge_distance_km(pred_ice: np.ndarray, obs_ice: np.ndarray, valid: np.ndarray) -> float | None:
    pred_edge = edge_mask(pred_ice, valid)
    obs_edge = edge_mask(obs_ice, valid)
    if not pred_edge.any() or not obs_edge.any():
        return None
    dist_to_obs = distance_transform_edt(~obs_edge) * GRID_CELL_KM
    dist_to_pred = distance_transform_edt(~pred_edge) * GRID_CELL_KM
    forward = float(dist_to_obs[pred_edge].mean())
    backward = float(dist_to_pred[obs_edge].mean())
    return (forward + backward) / 2.0


def binary_scores(pred_ice: np.ndarray, obs_ice: np.ndarray, valid: np.ndarray) -> dict[str, float | int]:
    pred = pred_ice & valid
    obs = obs_ice & valid
    intersection = int(np.logical_and(pred, obs).sum())
    union = int(np.logical_or(pred, obs).sum())
    pred_count = int(pred.sum())
    obs_count = int(obs.sum())
    iou = float(intersection / union) if union else 1.0
    dice = float((2 * intersection) / (pred_count + obs_count)) if (pred_count + obs_count) else 1.0
    over_cells = int(np.logical_and(pred, ~obs).sum())
    under_cells = int(np.logical_and(~pred, obs).sum())
    return {
        "iou15": iou,
        "dice15": dice,
        "pred_ice_cells": pred_count,
        "obs_ice_cells": obs_count,
        "overestimate_cells": over_cells,
        "underestimate_cells": under_cells,
        "overestimate_area_km2": float(over_cells * GRID_CELL_KM * GRID_CELL_KM),
        "underestimate_area_km2": float(under_cells * GRID_CELL_KM * GRID_CELL_KM),
    }


def score_arrays(pred: np.ndarray, obs: np.ndarray, valid: np.ndarray) -> dict[str, float | int | None]:
    mask = valid & np.isfinite(pred) & np.isfinite(obs)
    if not mask.any():
        return {
            "status": "no_valid_pixels",
            "n_pixels": 0,
            "mae": None,
            "rmse": None,
            "bias": None,
            "iou15": None,
            "dice15": None,
            "edge_distance_km": None,
            "overestimate_area_km2": None,
            "underestimate_area_km2": None,
        }
    err = pred[mask] - obs[mask]
    pred_ice = pred >= ICE_THRESHOLD
    obs_ice = obs >= ICE_THRESHOLD
    scores = binary_scores(pred_ice, obs_ice, mask)
    return {
        "status": "evaluated",
        "n_pixels": int(mask.sum()),
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt(np.mean(err * err))),
        "bias": float(err.mean()),
        "edge_distance_km": edge_distance_km(pred_ice, obs_ice, mask),
        **scores,
    }


def evaluate_forecast(path: Path, sic_ds: xr.Dataset) -> list[dict[str, object]]:
    source_date = path.parent.name
    forecast = xr.open_dataset(path)
    rows: list[dict[str, object]] = []
    try:
        pred_name = "sic_prediction_selector_calibrated"
        if pred_name not in forecast:
            pred_name = "sic_prediction_selector"
        valid_mask = np.asarray(sic_ds["VALID_ICE_MASK"].values, dtype=bool) & np.asarray(sic_ds["REGION_MASK"].values, dtype=bool)
        available_dates = {date_text(value) for value in sic_ds.time.values}
        for horizon in [int(value) for value in forecast.horizon.values]:
            valid_date = (datetime.strptime(source_date, "%Y-%m-%d").date() + timedelta(days=horizon)).isoformat()
            base = {
                "source_date": source_date,
                "valid_date": valid_date,
                "horizon": horizon,
                "model": "full_region_selector_calibrated",
                "forecast_path": str(path.relative_to(ROOT)),
            }
            if valid_date not in available_dates:
                rows.append({**base, "status": "pending_observation"})
                continue
            pred = np.asarray(forecast[pred_name].sel(horizon=horizon).values, dtype=np.float32)
            obs = np.asarray(sic_ds["SIC"].sel(time=valid_date).values, dtype=np.float32)
            rows.append({**base, **score_arrays(pred, obs, valid_mask)})
    finally:
        forecast.close()
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "source_date",
        "valid_date",
        "horizon",
        "model",
        "status",
        "mae",
        "rmse",
        "bias",
        "iou15",
        "dice15",
        "edge_distance_km",
        "overestimate_area_km2",
        "underestimate_area_km2",
        "n_pixels",
        "pred_ice_cells",
        "obs_ice_cells",
        "overestimate_cells",
        "underestimate_cells",
        "forecast_path",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def mean_metric(rows: list[dict[str, object]], key: str) -> float | None:
    values = [float(row[key]) for row in rows if row.get(key) not in (None, "")]
    return float(np.mean(values)) if values else None


def build_summary(rows: list[dict[str, object]]) -> dict[str, object]:
    evaluated = [row for row in rows if row.get("status") == "evaluated"]
    pending = [row for row in rows if row.get("status") == "pending_observation"]
    by_horizon = []
    for horizon in sorted({int(row["horizon"]) for row in evaluated}):
        group = [row for row in evaluated if int(row["horizon"]) == horizon]
        by_horizon.append(
            {
                "horizon": horizon,
                "rows": len(group),
                "mean_mae": mean_metric(group, "mae"),
                "mean_rmse": mean_metric(group, "rmse"),
                "mean_bias": mean_metric(group, "bias"),
                "mean_iou15": mean_metric(group, "iou15"),
                "mean_edge_distance_km": mean_metric(group, "edge_distance_km"),
            }
        )
    return {
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "rows": len(rows),
        "evaluated_rows": len(evaluated),
        "pending_rows": len(pending),
        "source_dates": sorted({str(row["source_date"]) for row in rows}),
        "latest_evaluated_valid_date": max((str(row["valid_date"]) for row in evaluated), default=None),
        "mean_mae": mean_metric(evaluated, "mae"),
        "mean_rmse": mean_metric(evaluated, "rmse"),
        "mean_bias": mean_metric(evaluated, "bias"),
        "mean_iou15": mean_metric(evaluated, "iou15"),
        "mean_edge_distance_km": mean_metric(evaluated, "edge_distance_km"),
        "by_horizon": by_horizon,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate operational forecasts against available OSI SAF SIC observations.")
    parser.add_argument("--forecast-dir", type=Path, default=DEFAULT_FORECAST_DIR)
    parser.add_argument("--sic-zarr", type=Path, default=DEFAULT_SIC_ZARR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    forecasts = find_forecasts(args.forecast_dir)
    if not forecasts:
        print(f"no forecasts found in {args.forecast_dir}", flush=True)
        return 0

    sic_ds = xr.open_zarr(args.sic_zarr, consolidated=True)
    try:
        rows: list[dict[str, object]] = []
        for forecast_path in forecasts:
            rows.extend(evaluate_forecast(forecast_path, sic_ds))
    finally:
        sic_ds.close()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "metrics.csv", rows)
    summary = build_summary(rows)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Operational forecast validation",
        "",
        f"- generated_at_utc: {summary['generated_at_utc']}",
        f"- rows: {summary['rows']}",
        f"- evaluated_rows: {summary['evaluated_rows']}",
        f"- pending_rows: {summary['pending_rows']}",
        f"- mean_mae: {summary['mean_mae']}",
        f"- mean_rmse: {summary['mean_rmse']}",
        f"- mean_iou15: {summary['mean_iou15']}",
        "",
    ]
    (args.out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"operational validation rows={len(rows)} evaluated={summary['evaluated_rows']} pending={summary['pending_rows']}", flush=True)
    print(f"summary={args.out_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
