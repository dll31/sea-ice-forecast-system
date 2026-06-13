from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import xarray as xr

from predict_gfs_style_cnn import build_feature_tensor as build_gfs_style_features
from predict_gfs_style_cnn import canonical_feature_set, load_model as load_gfs_style_model
from predict_mvp_cnn_gfs_adapter import build_feature_tensor as build_adapter_features
from predict_mvp_cnn_gfs_adapter import load_model as load_adapter_model
from train_gfs_style_cnn import load_data
from train_mvp_cnn import DEFAULT_SIC_HISTORY_DAYS, HORIZONS


ROOT = Path(".")
SIC_ZARR = ROOT / "data" / "processed" / "mvp_barents_kara.zarr"
GFS_ZARR = ROOT / "data" / "processed" / "gfs_barents_kara_forecasts.zarr"
OUT_DIR = ROOT / "data" / "reports" / "edge_preserving_calibrator_full_period"
SELECTED_CONFIG = ROOT / "data" / "reports" / "edge_preserving_open_water_calibrator" / "selected_config.json"

MODEL_PATHS = {
    "convgru": ROOT
    / "data"
    / "reports"
    / "gfs_style_temporal"
    / "horizon_conv_gru_short_focus_delta035_60ep"
    / "model.pt",
    "dilated": ROOT
    / "data"
    / "reports"
    / "gfs_style_cnn_experiments"
    / "dilated_short_focus_delta035_60ep"
    / "model.pt",
    "unet": ROOT
    / "data"
    / "reports"
    / "gfs_style_cnn_experiments"
    / "unet_front_loaded_delta035_60ep"
    / "model.pt",
    "edge_dilated": ROOT
    / "data"
    / "reports"
    / "gfs_style_cnn_experiments"
    / "dilated_edge_weighted_delta035_60ep"
    / "model.pt",
    "edge_unet": ROOT
    / "data"
    / "reports"
    / "gfs_style_cnn_experiments"
    / "unet_edge_weighted_front_loaded_delta035_60ep"
    / "model.pt",
}


def date_string(value: np.datetime64 | str) -> str:
    return str(value)[:10]


def season(date: str) -> str:
    month = int(date[5:7])
    if month in (12, 1, 2, 3, 4):
        return "winter_growth"
    if month in (5, 6, 7):
        return "melt"
    if month in (8, 9):
        return "minimum"
    return "freeze_up"


def split_sample_indices(samples: list[dict[str, object]]) -> dict[int, str]:
    ordered = sorted(enumerate(samples), key=lambda pair: str(pair[1]["date"]))
    n = len(ordered)
    train_end = max(1, int(round(n * 0.70)))
    val_end = max(train_end + 1, int(round(n * 0.85)))
    if val_end >= n:
        val_end = n - 1
    out = {}
    for idx, _sample in ordered[:train_end]:
        out[idx] = "train"
    for idx, _sample in ordered[train_end:val_end]:
        out[idx] = "val"
    for idx, _sample in ordered[val_end:]:
        out[idx] = "test"
    return out


def local_max(arr: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return arr.astype("float32")
    x = torch.from_numpy(np.nan_to_num(arr.astype("float32"), nan=0.0))[None, None]
    pooled = F.max_pool2d(x, kernel_size=2 * radius + 1, stride=1, padding=radius)
    return pooled.numpy()[0, 0].astype("float32")


def is_active_month(source_date: str, active_months: list[int]) -> bool:
    return int(source_date[5:7]) in active_months


def apply_calibrator(pred: np.ndarray, source: np.ndarray, source_local_max: np.ndarray, source_date: str, config: dict) -> np.ndarray:
    if not config.get("accepted", False) or not is_active_month(source_date, list(config["active_months"])):
        return pred
    out = pred.copy()
    suppress = (
        np.isfinite(source)
        & np.isfinite(out)
        & (source < float(config["source_sic_lt"]))
        & (source_local_max < float(config["local_source_max_sic_lt"]))
        & (out < float(config["prediction_sic_lt"]))
    )
    out[suppress] = out[suppress] * float(config["multiply_prediction_by"])
    return out


def metric_values(pred: np.ndarray, target: np.ndarray, adapter: np.ndarray, persistence: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    valid = mask & np.isfinite(pred) & np.isfinite(target) & np.isfinite(adapter) & np.isfinite(persistence)
    if not np.any(valid):
        return {key: float("nan") for key in (
            "mae", "rmse", "bias", "iou15", "adapter_mae", "adapter_rmse", "adapter_bias", "adapter_iou15",
            "persistence_mae", "persistence_rmse", "persistence_bias", "persistence_iou15",
            "delta_mae_vs_adapter", "delta_rmse_vs_adapter", "delta_iou15_vs_adapter",
            "delta_mae_vs_persistence", "delta_rmse_vs_persistence", "delta_iou15_vs_persistence",
        )}
    p = pred[valid].astype("float32")
    t = target[valid].astype("float32")
    a = adapter[valid].astype("float32")
    s = persistence[valid].astype("float32")

    def base_metrics(x: np.ndarray) -> tuple[float, float, float, float]:
        err = x - t
        x_ice = x >= 15.0
        t_ice = t >= 15.0
        union = np.logical_or(x_ice, t_ice).sum()
        iou = float(np.logical_and(x_ice, t_ice).sum() / union) if union else np.nan
        return float(np.abs(err).mean()), float(np.sqrt((err * err).mean())), float(err.mean()), iou

    mae, rmse, bias, iou = base_metrics(p)
    adapter_mae, adapter_rmse, adapter_bias, adapter_iou = base_metrics(a)
    persistence_mae, persistence_rmse, persistence_bias, persistence_iou = base_metrics(s)
    return {
        "mae": mae,
        "rmse": rmse,
        "bias": bias,
        "iou15": iou,
        "adapter_mae": adapter_mae,
        "adapter_rmse": adapter_rmse,
        "adapter_bias": adapter_bias,
        "adapter_iou15": adapter_iou,
        "persistence_mae": persistence_mae,
        "persistence_rmse": persistence_rmse,
        "persistence_bias": persistence_bias,
        "persistence_iou15": persistence_iou,
        "delta_mae_vs_adapter": mae - adapter_mae,
        "delta_rmse_vs_adapter": rmse - adapter_rmse,
        "delta_iou15_vs_adapter": iou - adapter_iou,
        "delta_mae_vs_persistence": mae - persistence_mae,
        "delta_rmse_vs_persistence": rmse - persistence_rmse,
        "delta_iou15_vs_persistence": iou - persistence_iou,
    }


def zone_masks(target: np.ndarray, valid_mask: np.ndarray) -> dict[str, np.ndarray]:
    finite = valid_mask & np.isfinite(target)
    return {
        "open_water_target_lt15": finite & (target < 15.0),
        "ice_edge_target_15_80": finite & (target >= 15.0) & (target < 80.0),
        "consolidated_ice_target_ge80": finite & (target >= 80.0),
    }


def finite_mean(series: pd.Series) -> float:
    finite = series.replace([np.inf, -np.inf], np.nan).dropna()
    return float(finite.mean()) if len(finite) else float("nan")


def fmt(value: float) -> str:
    return "nan" if not np.isfinite(value) else f"{value:.4f}"


def evaluate(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {}
    configs = {}
    for name, path in MODEL_PATHS.items():
        models[name], configs[name] = load_gfs_style_model(device, path)
    adapter_model, adapter_config = load_adapter_model(device)
    adapter_history = int(adapter_config.get("sic_history_days", DEFAULT_SIC_HISTORY_DAYS))

    sic, _gfs, _static, mask, samples, _skipped = load_data(SIC_ZARR, GFS_ZARR, DEFAULT_SIC_HISTORY_DAYS)
    samples = sorted(samples, key=lambda sample: str(sample["date"]))
    split_by_index = split_sample_indices(samples)
    sic_ds = xr.open_zarr(SIC_ZARR, consolidated=True)
    gfs_ds = xr.open_zarr(GFS_ZARR, consolidated=True)
    metric_rows = []
    zone_rows = []
    try:
        for sample_index, sample in enumerate(samples):
            source_date = str(sample["date"])
            sic_index = int(sample["sic_index"])
            gfs_index = int(sample["gfs_index"])
            target_indices = list(sample["target_indices"])
            with torch.no_grad():
                pred_by_model = {}
                for name, model in models.items():
                    model_config = configs[name]
                    history = int(model_config.get("sic_history_days", DEFAULT_SIC_HISTORY_DAYS))
                    feature_set = canonical_feature_set(model_config)
                    x = build_gfs_style_features(
                        sic_ds,
                        gfs_ds,
                        sic_index,
                        gfs_index,
                        history,
                        feature_set,
                        source_date,
                    ).to(device)
                    pred_by_model[name] = model(x).cpu().numpy()[0].astype("float32") * 100.0
                adapter_pred = []
                for horizon in HORIZONS:
                    x = build_adapter_features(sic_ds, gfs_ds, sic_index, gfs_index, horizon, adapter_history).to(device)
                    pred_all = adapter_model(x).cpu().numpy()[0].astype("float32") * 100.0
                    adapter_pred.append(pred_all[horizon - 1])
            current_mean = (pred_by_model["dilated"] + pred_by_model["unet"]) * 0.5
            edge_mean = (pred_by_model["edge_dilated"] + pred_by_model["edge_unet"]) * 0.5
            hybrid = current_mean * 0.65 + edge_mean * 0.35
            base = hybrid.copy()
            base[0] = pred_by_model["convgru"][0]
            source = sic[sic_index].astype("float32")
            source_local = local_max(source, int(config["local_source_radius_cells"]))
            calibrated = np.stack(
                [apply_calibrator(row, source, source_local, source_date, config) for row in base]
            ).astype("float32")
            adapter = np.stack(adapter_pred).astype("float32")
            persistence = source
            common_base = {
                "source_date": source_date,
                "split": split_by_index[sample_index],
                "season": season(source_date),
                "month": source_date[:7],
            }
            for h_idx, horizon in enumerate(HORIZONS):
                target = sic[target_indices[h_idx]].astype("float32")
                common = {
                    **common_base,
                    "valid_date": date_string(gfs_ds["valid_time"].values[gfs_index, h_idx]),
                    "horizon_days": int(horizon),
                }
                for model_name, pred in (("base", base[h_idx]), ("calibrated", calibrated[h_idx])):
                    metrics = metric_values(pred, target, adapter[h_idx], persistence, mask)
                    metric_rows.append({"model": model_name, **common, **metrics})
                    for zone, zone_mask in zone_masks(target, mask).items():
                        z = metric_values(pred, target, adapter[h_idx], persistence, zone_mask)
                        zone_rows.append({"model": model_name, **common, "zone": zone, **z})
            if (sample_index + 1) % 25 == 0 or sample_index + 1 == len(samples):
                print(f"evaluated={sample_index + 1}/{len(samples)}", flush=True)
    finally:
        sic_ds.close()
        gfs_ds.close()
    return pd.DataFrame(metric_rows), pd.DataFrame(zone_rows)


def summarize(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    for keys, group in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: dict[str, object] = {"rows": len(group)}
        for col, value in zip(group_cols, keys):
            row[col] = value
        for metric in (
            "delta_mae_vs_adapter",
            "delta_rmse_vs_adapter",
            "delta_iou15_vs_adapter",
            "delta_mae_vs_persistence",
            "delta_rmse_vs_persistence",
            "delta_iou15_vs_persistence",
            "bias",
        ):
            row[f"mean_{metric}"] = finite_mean(group[metric])
        row["mae_wins_vs_adapter"] = int((group["delta_mae_vs_adapter"] < 0).sum())
        row["rmse_wins_vs_adapter"] = int((group["delta_rmse_vs_adapter"] < 0).sum())
        row["iou_wins_vs_adapter"] = int((group["delta_iou15_vs_adapter"] > 0).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def compare_base_calibrated(summary: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    pivot = summary.pivot_table(
        index=keys,
        columns="model",
        values=[
            "mean_delta_mae_vs_adapter",
            "mean_delta_rmse_vs_adapter",
            "mean_delta_iou15_vs_adapter",
            "mean_bias",
        ],
        aggfunc="first",
    )
    pivot.columns = [f"{model}_{metric}" for metric, model in pivot.columns]
    out = pivot.reset_index()
    out["calibration_dmae_change"] = out["calibrated_mean_delta_mae_vs_adapter"] - out["base_mean_delta_mae_vs_adapter"]
    out["calibration_drmse_change"] = out["calibrated_mean_delta_rmse_vs_adapter"] - out["base_mean_delta_rmse_vs_adapter"]
    out["calibration_diou15_change"] = out["calibrated_mean_delta_iou15_vs_adapter"] - out["base_mean_delta_iou15_vs_adapter"]
    out["calibration_bias_change"] = out["calibrated_mean_bias"] - out["base_mean_bias"]
    return out


def markdown_table(rows: list[dict[str, object]], columns: list[tuple[str, str]]) -> list[str]:
    lines = [
        "| " + " | ".join(title for title, _key in columns) + " |",
        "| " + " | ".join("---" if i == 0 else "---:" for i in range(len(columns))) + " |",
    ]
    for row in rows:
        values = []
        for _title, key in columns:
            value = row.get(key, "")
            values.append(fmt(value) if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(values) + " |")
    return lines


def write_summary(out_dir: Path, config: dict, overall: pd.DataFrame, by_split: pd.DataFrame, by_month: pd.DataFrame, zone_compare: pd.DataFrame) -> None:
    overall_rows = overall.sort_values("model").to_dict("records")
    split_rows = by_split.sort_values(["split", "model"]).to_dict("records")
    month_change = compare_base_calibrated(by_month, ["month"]).sort_values("month").to_dict("records")
    zone_change = zone_compare.sort_values(["season", "zone"]).to_dict("records")
    lines = [
        "# Edge-Preserving Calibrator Full-Period Evaluation",
        "",
        "- Base model: `hybrid065_h1_convgru`",
        f"- Calibrator: `{config['name']}`",
        "- Period: `2025-09-01..2026-04-18` supervised source dates",
        "- Negative dMAE/dRMSE and positive dIoU15 are better.",
        "",
        "## Overall",
        "",
    ]
    lines.extend(
        markdown_table(
            overall_rows,
            [
                ("Model", "model"),
                ("Rows", "rows"),
                ("dMAE", "mean_delta_mae_vs_adapter"),
                ("dRMSE", "mean_delta_rmse_vs_adapter"),
                ("dIoU15", "mean_delta_iou15_vs_adapter"),
                ("Bias", "mean_bias"),
                ("MAE Wins", "mae_wins_vs_adapter"),
            ],
        )
    )
    lines.extend(["", "## By Split", ""])
    lines.extend(
        markdown_table(
            split_rows,
            [
                ("Split", "split"),
                ("Model", "model"),
                ("Rows", "rows"),
                ("dMAE", "mean_delta_mae_vs_adapter"),
                ("dRMSE", "mean_delta_rmse_vs_adapter"),
                ("dIoU15", "mean_delta_iou15_vs_adapter"),
                ("Bias", "mean_bias"),
            ],
        )
    )
    lines.extend(["", "## Monthly Calibration Change", ""])
    lines.extend(
        markdown_table(
            month_change,
            [
                ("Month", "month"),
                ("dMAE Change", "calibration_dmae_change"),
                ("dRMSE Change", "calibration_drmse_change"),
                ("dIoU15 Change", "calibration_diou15_change"),
                ("Bias Change", "calibration_bias_change"),
            ],
        )
    )
    lines.extend(["", "## Seasonal Zone Calibration Change", ""])
    lines.extend(
        markdown_table(
            zone_change,
            [
                ("Season", "season"),
                ("Zone", "zone"),
                ("dMAE Change", "calibration_dmae_change"),
                ("dRMSE Change", "calibration_drmse_change"),
                ("dIoU15 Change", "calibration_diou15_change"),
                ("Bias Change", "calibration_bias_change"),
            ],
        )
    )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- The calibrator is active only in September-October; therefore, all changes should be limited to `2025-09` and `2025-10`.",
            "- The strict March-April test split should remain numerically unchanged.",
            "- This report checks whether the operational calibration has hidden side effects across the full supervised period.",
            "",
            "## Artifacts",
            "",
            "```text",
            "data/reports/edge_preserving_calibrator_full_period/metrics.csv",
            "data/reports/edge_preserving_calibrator_full_period/zone_metrics.csv",
            "data/reports/edge_preserving_calibrator_full_period/summary_by_month.csv",
            "data/reports/edge_preserving_calibrator_full_period/zone_compare_by_season.csv",
            "```",
            "",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--config", type=Path, default=SELECTED_CONFIG)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    metrics, zones = evaluate(config)
    metrics.to_csv(args.out_dir / "metrics.csv", index=False)
    zones.to_csv(args.out_dir / "zone_metrics.csv", index=False)

    overall = summarize(metrics, ["model"])
    by_split = summarize(metrics, ["split", "model"])
    by_season = summarize(metrics, ["season", "model"])
    by_month = summarize(metrics, ["month", "model"])
    by_horizon = summarize(metrics, ["horizon_days", "model"])
    zone_by_season = summarize(zones, ["season", "zone", "model"])
    zone_by_month = summarize(zones, ["month", "zone", "model"])
    zone_compare_by_season = compare_base_calibrated(zone_by_season, ["season", "zone"])
    zone_compare_by_month = compare_base_calibrated(zone_by_month, ["month", "zone"])

    overall.to_csv(args.out_dir / "summary_overall.csv", index=False)
    by_split.to_csv(args.out_dir / "summary_by_split.csv", index=False)
    by_season.to_csv(args.out_dir / "summary_by_season.csv", index=False)
    by_month.to_csv(args.out_dir / "summary_by_month.csv", index=False)
    by_horizon.to_csv(args.out_dir / "summary_by_horizon.csv", index=False)
    zone_by_season.to_csv(args.out_dir / "zone_summary_by_season.csv", index=False)
    zone_by_month.to_csv(args.out_dir / "zone_summary_by_month.csv", index=False)
    zone_compare_by_season.to_csv(args.out_dir / "zone_compare_by_season.csv", index=False)
    zone_compare_by_month.to_csv(args.out_dir / "zone_compare_by_month.csv", index=False)
    write_summary(args.out_dir, config, overall, by_split, by_month, zone_compare_by_season)
    print(f"summary={args.out_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
