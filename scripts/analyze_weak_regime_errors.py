from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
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
ROBUSTNESS_CSV = ROOT / "data" / "reports" / "gfs_style_robustness" / "hybrid065_h1_convgru" / "metrics.csv"
OUT_DIR = ROOT / "data" / "reports" / "weak_regime_error_analysis"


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


def weak_period(source_date: str) -> bool:
    return "2025-09-01" <= source_date <= "2025-10-31"


def finite_mean(values: pd.Series) -> float:
    finite = values.replace([np.inf, -np.inf], np.nan).dropna()
    return float(finite.mean()) if len(finite) else float("nan")


def fmt(value: float) -> str:
    return "nan" if not np.isfinite(value) else f"{value:.4f}"


def win_count(values: pd.Series, direction: str) -> int:
    finite = values.replace([np.inf, -np.inf], np.nan).dropna()
    if direction == "lower":
        return int((finite < 0).sum())
    if direction == "higher":
        return int((finite > 0).sum())
    raise ValueError(direction)


def summarize_existing_metrics(out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(ROBUSTNESS_CSV)
    weak = df[df["source_date"].astype(str).map(weak_period)].copy()
    weak["source_date"] = weak["source_date"].astype(str)
    weak["valid_date"] = weak["valid_date"].astype(str)

    group_rows = []
    for group_name, group_cols in {
        "month": ["month"],
        "horizon": ["horizon_days"],
        "split": ["split"],
        "month_horizon": ["month", "horizon_days"],
    }.items():
        for keys, group in weak.groupby(group_cols, dropna=False):
            if not isinstance(keys, tuple):
                keys = (keys,)
            row: dict[str, object] = {"group_type": group_name, "rows": len(group)}
            for col, value in zip(group_cols, keys):
                row[col] = value
            row.update(
                {
                    "mean_dmae_vs_adapter": finite_mean(group["delta_mae_vs_adapter"]),
                    "mean_drmse_vs_adapter": finite_mean(group["delta_rmse_vs_adapter"]),
                    "mean_diou15_vs_adapter": finite_mean(group["delta_iou15_vs_adapter"]),
                    "mean_candidate_bias": finite_mean(group["candidate_bias"]),
                    "mean_adapter_bias": finite_mean(group["adapter_bias"]),
                    "mae_wins_vs_adapter": win_count(group["delta_mae_vs_adapter"], "lower"),
                    "rmse_wins_vs_adapter": win_count(group["delta_rmse_vs_adapter"], "lower"),
                    "iou_wins_vs_adapter": win_count(group["delta_iou15_vs_adapter"], "higher"),
                }
            )
            group_rows.append(row)
    grouped = pd.DataFrame(group_rows)

    by_date = (
        weak.groupby("source_date")
        .agg(
            rows=("source_date", "size"),
            mean_dmae_vs_adapter=("delta_mae_vs_adapter", finite_mean),
            mean_drmse_vs_adapter=("delta_rmse_vs_adapter", finite_mean),
            mean_diou15_vs_adapter=("delta_iou15_vs_adapter", finite_mean),
            mean_candidate_bias=("candidate_bias", finite_mean),
            mean_adapter_bias=("adapter_bias", finite_mean),
        )
        .reset_index()
    )
    worst_dates = by_date.sort_values("mean_dmae_vs_adapter", ascending=False).head(15)
    worst_rows = weak.sort_values("delta_mae_vs_adapter", ascending=False).head(25)

    out_dir.mkdir(parents=True, exist_ok=True)
    weak.to_csv(out_dir / "weak_regime_rows.csv", index=False)
    grouped.to_csv(out_dir / "weak_regime_group_summary.csv", index=False)
    worst_dates.to_csv(out_dir / "weak_regime_worst_dates.csv", index=False)
    worst_rows.to_csv(out_dir / "weak_regime_worst_rows.csv", index=False)
    return weak, grouped, worst_dates, worst_rows


def zone_masks(target: np.ndarray, valid_mask: np.ndarray) -> dict[str, np.ndarray]:
    finite = valid_mask & np.isfinite(target)
    return {
        "open_water_target_lt15": finite & (target < 15.0),
        "ice_edge_target_15_80": finite & (target >= 15.0) & (target < 80.0),
        "consolidated_ice_target_ge80": finite & (target >= 80.0),
    }


def zone_metrics(pred: np.ndarray, adapter: np.ndarray, target: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    valid = mask & np.isfinite(pred) & np.isfinite(adapter) & np.isfinite(target)
    if not np.any(valid):
        return {
            "cells": 0,
            "target_mean": float("nan"),
            "candidate_mae": float("nan"),
            "adapter_mae": float("nan"),
            "delta_mae_vs_adapter": float("nan"),
            "candidate_rmse": float("nan"),
            "adapter_rmse": float("nan"),
            "delta_rmse_vs_adapter": float("nan"),
            "candidate_bias": float("nan"),
            "adapter_bias": float("nan"),
            "candidate_ice_rate": float("nan"),
            "adapter_ice_rate": float("nan"),
            "target_ice_rate": float("nan"),
        }
    p = pred[valid].astype("float32")
    a = adapter[valid].astype("float32")
    t = target[valid].astype("float32")
    candidate_err = p - t
    adapter_err = a - t
    candidate_mae = float(np.abs(candidate_err).mean())
    adapter_mae = float(np.abs(adapter_err).mean())
    candidate_rmse = float(np.sqrt((candidate_err * candidate_err).mean()))
    adapter_rmse = float(np.sqrt((adapter_err * adapter_err).mean()))
    return {
        "cells": int(valid.sum()),
        "target_mean": float(t.mean()),
        "candidate_mae": candidate_mae,
        "adapter_mae": adapter_mae,
        "delta_mae_vs_adapter": candidate_mae - adapter_mae,
        "candidate_rmse": candidate_rmse,
        "adapter_rmse": adapter_rmse,
        "delta_rmse_vs_adapter": candidate_rmse - adapter_rmse,
        "candidate_bias": float(candidate_err.mean()),
        "adapter_bias": float(adapter_err.mean()),
        "candidate_ice_rate": float((p >= 15.0).mean()),
        "adapter_ice_rate": float((a >= 15.0).mean()),
        "target_ice_rate": float((t >= 15.0).mean()),
    }


def compute_zone_metrics(out_dir: Path, overwrite: bool) -> pd.DataFrame:
    out_path = out_dir / "weak_regime_zone_metrics.csv"
    if out_path.exists() and not overwrite:
        return pd.read_csv(out_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {}
    configs = {}
    for name, path in MODEL_PATHS.items():
        models[name], configs[name] = load_gfs_style_model(device, path)
    adapter_model, adapter_config = load_adapter_model(device)
    adapter_history = int(adapter_config.get("sic_history_days", DEFAULT_SIC_HISTORY_DAYS))

    sic, _gfs, _static, valid_mask, samples, _skipped = load_data(SIC_ZARR, GFS_ZARR, DEFAULT_SIC_HISTORY_DAYS)
    samples = sorted(samples, key=lambda sample: str(sample["date"]))
    split_by_index = split_sample_indices(samples)
    sic_ds = xr.open_zarr(SIC_ZARR, consolidated=True)
    gfs_ds = xr.open_zarr(GFS_ZARR, consolidated=True)
    rows = []
    try:
        weak_samples = [(idx, sample) for idx, sample in enumerate(samples) if weak_period(str(sample["date"]))]
        for position, (sample_index, sample) in enumerate(weak_samples, start=1):
            source_date = str(sample["date"])
            sic_index = int(sample["sic_index"])
            gfs_index = int(sample["gfs_index"])
            target_indices = list(sample["target_indices"])
            with torch.no_grad():
                pred_by_model = {}
                for name, model in models.items():
                    config = configs[name]
                    history = int(config.get("sic_history_days", DEFAULT_SIC_HISTORY_DAYS))
                    feature_set = canonical_feature_set(config)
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
            candidate = hybrid.copy()
            candidate[0] = pred_by_model["convgru"][0]
            adapter = np.stack(adapter_pred).astype("float32")
            for h_idx, horizon in enumerate(HORIZONS):
                target = sic[target_indices[h_idx]].astype("float32")
                valid_date = date_string(gfs_ds["valid_time"].values[gfs_index, h_idx])
                for zone, zone_mask in zone_masks(target, valid_mask).items():
                    metrics = zone_metrics(candidate[h_idx], adapter[h_idx], target, zone_mask)
                    rows.append(
                        {
                            "source_date": source_date,
                            "valid_date": valid_date,
                            "split": split_by_index[sample_index],
                            "month": source_date[:7],
                            "horizon_days": int(horizon),
                            "zone": zone,
                            **metrics,
                        }
                    )
            if position % 10 == 0 or position == len(weak_samples):
                print(f"zone_analysis={position}/{len(weak_samples)}", flush=True)
    finally:
        sic_ds.close()
        gfs_ds.close()

    out = pd.DataFrame(rows)
    out.to_csv(out_path, index=False)
    return out


def summarize_zone_metrics(zone_df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    rows = []
    for group_cols in (["zone"], ["month", "zone"], ["horizon_days", "zone"]):
        group_type = "_".join(group_cols)
        for keys, group in zone_df.groupby(group_cols, dropna=False):
            if not isinstance(keys, tuple):
                keys = (keys,)
            row: dict[str, object] = {"group_type": group_type, "rows": len(group)}
            for col, value in zip(group_cols, keys):
                row[col] = value
            row.update(
                {
                    "mean_cells": finite_mean(group["cells"]),
                    "mean_target": finite_mean(group["target_mean"]),
                    "mean_candidate_mae": finite_mean(group["candidate_mae"]),
                    "mean_adapter_mae": finite_mean(group["adapter_mae"]),
                    "mean_dmae_vs_adapter": finite_mean(group["delta_mae_vs_adapter"]),
                    "mean_candidate_rmse": finite_mean(group["candidate_rmse"]),
                    "mean_adapter_rmse": finite_mean(group["adapter_rmse"]),
                    "mean_drmse_vs_adapter": finite_mean(group["delta_rmse_vs_adapter"]),
                    "mean_candidate_bias": finite_mean(group["candidate_bias"]),
                    "mean_adapter_bias": finite_mean(group["adapter_bias"]),
                    "mean_candidate_ice_rate": finite_mean(group["candidate_ice_rate"]),
                    "mean_adapter_ice_rate": finite_mean(group["adapter_ice_rate"]),
                    "mean_target_ice_rate": finite_mean(group["target_ice_rate"]),
                    "mae_wins_vs_adapter": win_count(group["delta_mae_vs_adapter"], "lower"),
                    "rmse_wins_vs_adapter": win_count(group["delta_rmse_vs_adapter"], "lower"),
                }
            )
            rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "weak_regime_zone_summary.csv", index=False)
    return summary


def markdown_table(rows: list[dict[str, object]], columns: list[tuple[str, str]]) -> list[str]:
    lines = [
        "| " + " | ".join(title for title, _key in columns) + " |",
        "| " + " | ".join("---" if i == 0 else "---:" for i in range(len(columns))) + " |",
    ]
    for row in rows:
        values = []
        for _title, key in columns:
            value = row.get(key, "")
            if isinstance(value, float):
                values.append(fmt(value))
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return lines


def write_summary(
    out_dir: Path,
    weak: pd.DataFrame,
    grouped: pd.DataFrame,
    worst_dates: pd.DataFrame,
    worst_rows: pd.DataFrame,
    zone_summary: pd.DataFrame,
) -> None:
    month_rows = grouped[grouped["group_type"] == "month"].sort_values("month").to_dict("records")
    horizon_rows = grouped[grouped["group_type"] == "horizon"].sort_values("horizon_days").to_dict("records")
    zone_rows = zone_summary[zone_summary["group_type"] == "zone"].sort_values("zone").to_dict("records")

    lines = [
        "# Weak Regime Error Analysis",
        "",
        "- Model: `hybrid065_h1_convgru`",
        "- Baseline: legacy `gfs_adapter`",
        "- Weak regime: source dates `2025-09-01..2025-10-31`",
        f"- Rows: `{len(weak)}` date/horizon samples",
        "",
        "Important: this period belongs to the train/validation part of the current chronological split, so the results are diagnostic. It is used to understand the weak physical regime and design the next model, not as the final holdout quality claim.",
        "",
        "Negative dMAE/dRMSE and positive dIoU15 are better.",
        "",
        "## Month Summary",
        "",
    ]
    lines.extend(
        markdown_table(
            month_rows,
            [
                ("Month", "month"),
                ("Rows", "rows"),
                ("dMAE", "mean_dmae_vs_adapter"),
                ("dRMSE", "mean_drmse_vs_adapter"),
                ("dIoU15", "mean_diou15_vs_adapter"),
                ("Candidate Bias", "mean_candidate_bias"),
                ("Adapter Bias", "mean_adapter_bias"),
            ],
        )
    )
    lines.extend(["", "## Horizon Summary", ""])
    lines.extend(
        markdown_table(
            horizon_rows,
            [
                ("Horizon", "horizon_days"),
                ("Rows", "rows"),
                ("dMAE", "mean_dmae_vs_adapter"),
                ("dRMSE", "mean_drmse_vs_adapter"),
                ("dIoU15", "mean_diou15_vs_adapter"),
                ("MAE Wins", "mae_wins_vs_adapter"),
                ("RMSE Wins", "rmse_wins_vs_adapter"),
            ],
        )
    )
    lines.extend(["", "## Spatial Zone Summary", ""])
    lines.extend(
        markdown_table(
            zone_rows,
            [
                ("Zone", "zone"),
                ("Rows", "rows"),
                ("Mean Cells", "mean_cells"),
                ("dMAE", "mean_dmae_vs_adapter"),
                ("dRMSE", "mean_drmse_vs_adapter"),
                ("Cand Bias", "mean_candidate_bias"),
                ("Adapter Bias", "mean_adapter_bias"),
                ("Cand Ice Rate", "mean_candidate_ice_rate"),
                ("Adapter Ice Rate", "mean_adapter_ice_rate"),
                ("Target Ice Rate", "mean_target_ice_rate"),
            ],
        )
    )
    lines.extend(
        [
            "",
            "## Worst Source Dates By MAE Delta",
            "",
        ]
    )
    lines.extend(
        markdown_table(
            worst_dates.head(10).to_dict("records"),
            [
                ("Source Date", "source_date"),
                ("dMAE", "mean_dmae_vs_adapter"),
                ("dRMSE", "mean_drmse_vs_adapter"),
                ("dIoU15", "mean_diou15_vs_adapter"),
                ("Cand Bias", "mean_candidate_bias"),
                ("Adapter Bias", "mean_adapter_bias"),
            ],
        )
    )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- The weak-regime analysis separates two questions: temporal degradation by date/horizon and spatial degradation by SIC regime.",
            "- September is mostly open water in this region, so very small absolute errors can dominate MAE comparisons while IoU15 may be undefined for some rows.",
            "- The spatial-zone table should be used to decide whether the next model should target false ice in open water, missed ice in the edge zone, or bias in consolidated ice.",
            "- The next model improvement should be evaluated against this diagnostic period and then rechecked on the strict March-April holdout to avoid overfitting the weak regime.",
            "",
            "## Artifacts",
            "",
            "```text",
            "data/reports/weak_regime_error_analysis/weak_regime_rows.csv",
            "data/reports/weak_regime_error_analysis/weak_regime_group_summary.csv",
            "data/reports/weak_regime_error_analysis/weak_regime_worst_dates.csv",
            "data/reports/weak_regime_error_analysis/weak_regime_worst_rows.csv",
            "data/reports/weak_regime_error_analysis/weak_regime_zone_metrics.csv",
            "data/reports/weak_regime_error_analysis/weak_regime_zone_summary.csv",
            "```",
            "",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--skip-spatial", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    weak, grouped, worst_dates, worst_rows = summarize_existing_metrics(args.out_dir)
    if args.skip_spatial:
        zone_summary = pd.DataFrame()
    else:
        zone_df = compute_zone_metrics(args.out_dir, args.overwrite)
        zone_summary = summarize_zone_metrics(zone_df, args.out_dir)
    if not zone_summary.empty:
        write_summary(args.out_dir, weak, grouped, worst_dates, worst_rows, zone_summary)
    print(f"summary={args.out_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
