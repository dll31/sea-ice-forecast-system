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
OUT_DIR = ROOT / "data" / "reports" / "open_water_calibrated_hybrid"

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


def period_name(source_date: str) -> str:
    if "2025-09-01" <= source_date <= "2025-10-31":
        return "weak_sep_oct"
    if "2026-03-16" <= source_date <= "2026-04-18":
        return "strict_test_mar_apr"
    return "other"


def is_calibration_season(source_date: str) -> bool:
    month = int(source_date[5:7])
    return month in (9, 10)


def metric_values(pred: np.ndarray, target: np.ndarray, adapter: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    valid = mask & np.isfinite(pred) & np.isfinite(target) & np.isfinite(adapter)
    if not np.any(valid):
        return {
            "mae": float("nan"),
            "rmse": float("nan"),
            "bias": float("nan"),
            "iou15": float("nan"),
            "adapter_mae": float("nan"),
            "adapter_rmse": float("nan"),
            "adapter_bias": float("nan"),
            "adapter_iou15": float("nan"),
            "delta_mae_vs_adapter": float("nan"),
            "delta_rmse_vs_adapter": float("nan"),
            "delta_iou15_vs_adapter": float("nan"),
        }
    p = pred[valid].astype("float32")
    t = target[valid].astype("float32")
    a = adapter[valid].astype("float32")
    err = p - t
    adapter_err = a - t
    pred_ice = p >= 15.0
    target_ice = t >= 15.0
    adapter_ice = a >= 15.0
    pred_union = np.logical_or(pred_ice, target_ice).sum()
    adapter_union = np.logical_or(adapter_ice, target_ice).sum()
    pred_iou = float(np.logical_and(pred_ice, target_ice).sum() / pred_union) if pred_union else np.nan
    adapter_iou = float(np.logical_and(adapter_ice, target_ice).sum() / adapter_union) if adapter_union else np.nan
    mae = float(np.abs(err).mean())
    rmse = float(np.sqrt((err * err).mean()))
    adapter_mae = float(np.abs(adapter_err).mean())
    adapter_rmse = float(np.sqrt((adapter_err * adapter_err).mean()))
    return {
        "mae": mae,
        "rmse": rmse,
        "bias": float(err.mean()),
        "iou15": pred_iou,
        "adapter_mae": adapter_mae,
        "adapter_rmse": adapter_rmse,
        "adapter_bias": float(adapter_err.mean()),
        "adapter_iou15": adapter_iou,
        "delta_mae_vs_adapter": mae - adapter_mae,
        "delta_rmse_vs_adapter": rmse - adapter_rmse,
        "delta_iou15_vs_adapter": pred_iou - adapter_iou,
    }


def zone_masks(target: np.ndarray, valid_mask: np.ndarray) -> dict[str, np.ndarray]:
    finite = valid_mask & np.isfinite(target)
    return {
        "open_water_target_lt15": finite & (target < 15.0),
        "ice_edge_target_15_80": finite & (target >= 15.0) & (target < 80.0),
        "consolidated_ice_target_ge80": finite & (target >= 80.0),
    }


def calibration_configs() -> list[dict[str, object]]:
    configs: list[dict[str, object]] = [{"name": "base_no_calibration", "source_thr": 0.0, "pred_thr": 0.0, "factor": 1.0}]
    for source_thr in (1.0, 2.0, 5.0, 10.0, 15.0):
        for pred_thr in (1.0, 2.0, 5.0, 10.0, 15.0):
            for factor in (0.0, 0.25, 0.5):
                configs.append(
                    {
                        "name": f"ow_src{source_thr:g}_pred{pred_thr:g}_x{factor:g}",
                        "source_thr": source_thr,
                        "pred_thr": pred_thr,
                        "factor": factor,
                    }
                )
    return configs


def apply_calibration(
    pred: np.ndarray,
    source: np.ndarray,
    source_date: str,
    config: dict[str, object],
) -> np.ndarray:
    if config["name"] == "base_no_calibration" or not is_calibration_season(source_date):
        return pred
    source_thr = float(config["source_thr"])
    pred_thr = float(config["pred_thr"])
    factor = float(config["factor"])
    out = pred.copy()
    low_open_water_risk = np.isfinite(source) & np.isfinite(out) & (source < source_thr) & (out < pred_thr)
    out[low_open_water_risk] = out[low_open_water_risk] * factor
    return out


def finite_mean(series: pd.Series) -> float:
    finite = series.replace([np.inf, -np.inf], np.nan).dropna()
    return float(finite.mean()) if len(finite) else float("nan")


def fmt(value: float) -> str:
    return "nan" if not np.isfinite(value) else f"{value:.4f}"


def build_predictions_for_periods() -> list[dict[str, object]]:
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
    selected = [(idx, sample) for idx, sample in enumerate(samples) if period_name(str(sample["date"])) != "other"]
    sic_ds = xr.open_zarr(SIC_ZARR, consolidated=True)
    gfs_ds = xr.open_zarr(GFS_ZARR, consolidated=True)
    items: list[dict[str, object]] = []
    try:
        for position, (sample_index, sample) in enumerate(selected, start=1):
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
            source = sic[sic_index].astype("float32")
            for h_idx, horizon in enumerate(HORIZONS):
                target = sic[target_indices[h_idx]].astype("float32")
                items.append(
                    {
                        "source_date": source_date,
                        "valid_date": date_string(gfs_ds["valid_time"].values[gfs_index, h_idx]),
                        "period": period_name(source_date),
                        "split": split_by_index[sample_index],
                        "horizon_days": int(horizon),
                        "source": source,
                        "target": target,
                        "candidate": candidate[h_idx],
                        "adapter": adapter[h_idx],
                        "mask": mask,
                    }
                )
            if position % 15 == 0 or position == len(selected):
                print(f"predictions={position}/{len(selected)}", flush=True)
    finally:
        sic_ds.close()
        gfs_ds.close()
    return items


def evaluate_configs(items: list[dict[str, object]], configs: list[dict[str, object]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_rows = []
    zone_rows = []
    for config in configs:
        for item in items:
            pred = apply_calibration(
                item["candidate"],  # type: ignore[arg-type]
                item["source"],  # type: ignore[arg-type]
                str(item["source_date"]),
                config,
            )
            target = item["target"]  # type: ignore[assignment]
            adapter = item["adapter"]  # type: ignore[assignment]
            mask = item["mask"]  # type: ignore[assignment]
            metrics = metric_values(pred, target, adapter, mask)
            metric_rows.append(
                {
                    "config": config["name"],
                    "source_thr": config["source_thr"],
                    "pred_thr": config["pred_thr"],
                    "factor": config["factor"],
                    "source_date": item["source_date"],
                    "valid_date": item["valid_date"],
                    "period": item["period"],
                    "split": item["split"],
                    "horizon_days": item["horizon_days"],
                    **metrics,
                }
            )
            for zone, zone_mask in zone_masks(target, mask).items():
                z = metric_values(pred, target, adapter, zone_mask)
                zone_rows.append(
                    {
                        "config": config["name"],
                        "source_thr": config["source_thr"],
                        "pred_thr": config["pred_thr"],
                        "factor": config["factor"],
                        "source_date": item["source_date"],
                        "valid_date": item["valid_date"],
                        "period": item["period"],
                        "horizon_days": item["horizon_days"],
                        "zone": zone,
                        **z,
                    }
                )
    return pd.DataFrame(metric_rows), pd.DataFrame(zone_rows)


def summarize(metric_df: pd.DataFrame, zone_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for (config, period), group in metric_df.groupby(["config", "period"], dropna=False):
        rows.append(
            {
                "config": config,
                "period": period,
                "rows": len(group),
                "mean_dmae_vs_adapter": finite_mean(group["delta_mae_vs_adapter"]),
                "mean_drmse_vs_adapter": finite_mean(group["delta_rmse_vs_adapter"]),
                "mean_diou15_vs_adapter": finite_mean(group["delta_iou15_vs_adapter"]),
                "mean_bias": finite_mean(group["bias"]),
                "mae_wins_vs_adapter": int((group["delta_mae_vs_adapter"] < 0).sum()),
                "rmse_wins_vs_adapter": int((group["delta_rmse_vs_adapter"] < 0).sum()),
                "iou_wins_vs_adapter": int((group["delta_iou15_vs_adapter"] > 0).sum()),
            }
        )
    summary = pd.DataFrame(rows)

    zone_rows = []
    for (config, period, zone), group in zone_df.groupby(["config", "period", "zone"], dropna=False):
        zone_rows.append(
            {
                "config": config,
                "period": period,
                "zone": zone,
                "rows": len(group),
                "mean_dmae_vs_adapter": finite_mean(group["delta_mae_vs_adapter"]),
                "mean_drmse_vs_adapter": finite_mean(group["delta_rmse_vs_adapter"]),
                "mean_diou15_vs_adapter": finite_mean(group["delta_iou15_vs_adapter"]),
                "mean_bias": finite_mean(group["bias"]),
            }
        )
    zone_summary = pd.DataFrame(zone_rows)
    return summary, zone_summary


def score_configs(summary: pd.DataFrame, zone_summary: pd.DataFrame) -> pd.DataFrame:
    weak = summary[summary["period"] == "weak_sep_oct"].set_index("config")
    strict = summary[summary["period"] == "strict_test_mar_apr"].set_index("config")
    open_water = zone_summary[
        (zone_summary["period"] == "weak_sep_oct") & (zone_summary["zone"] == "open_water_target_lt15")
    ].set_index("config")
    edge = zone_summary[
        (zone_summary["period"] == "weak_sep_oct") & (zone_summary["zone"] == "ice_edge_target_15_80")
    ].set_index("config")
    rows = []
    for config in sorted(set(weak.index) & set(strict.index) & set(open_water.index) & set(edge.index)):
        rows.append(
            {
                "config": config,
                "weak_dmae": float(weak.loc[config, "mean_dmae_vs_adapter"]),
                "weak_drmse": float(weak.loc[config, "mean_drmse_vs_adapter"]),
                "weak_diou15": float(weak.loc[config, "mean_diou15_vs_adapter"]),
                "strict_dmae": float(strict.loc[config, "mean_dmae_vs_adapter"]),
                "strict_drmse": float(strict.loc[config, "mean_drmse_vs_adapter"]),
                "strict_diou15": float(strict.loc[config, "mean_diou15_vs_adapter"]),
                "open_water_dmae": float(open_water.loc[config, "mean_dmae_vs_adapter"]),
                "ice_edge_dmae": float(edge.loc[config, "mean_dmae_vs_adapter"]),
                "ice_edge_drmse": float(edge.loc[config, "mean_drmse_vs_adapter"]),
            }
        )
    scored = pd.DataFrame(rows)
    base = scored[scored["config"] == "base_no_calibration"].iloc[0]
    scored["weak_dmae_gain_vs_base"] = scored["weak_dmae"] - float(base["weak_dmae"])
    scored["open_water_dmae_gain_vs_base"] = scored["open_water_dmae"] - float(base["open_water_dmae"])
    scored["ice_edge_dmae_damage_vs_base"] = scored["ice_edge_dmae"] - float(base["ice_edge_dmae"])
    scored["strict_dmae_damage_vs_base"] = scored["strict_dmae"] - float(base["strict_dmae"])
    scored["score"] = (
        scored["weak_dmae_gain_vs_base"]
        + 0.5 * scored["open_water_dmae_gain_vs_base"]
        + 0.25 * np.maximum(scored["ice_edge_dmae_damage_vs_base"], 0.0)
        + 0.25 * np.maximum(scored["strict_dmae_damage_vs_base"], 0.0)
    )
    scored["accepted"] = (
        (scored["config"] != "base_no_calibration")
        & (scored["weak_dmae_gain_vs_base"] < 0.0)
        & (scored["open_water_dmae_gain_vs_base"] < 0.0)
        & (scored["ice_edge_dmae"] < 0.0)
        & (scored["strict_dmae_damage_vs_base"] <= 1e-8)
    )
    return scored.sort_values(["accepted", "weak_dmae", "open_water_dmae"], ascending=[False, True, True])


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


def write_summary(out_dir: Path, scored: pd.DataFrame, summary: pd.DataFrame, zone_summary: pd.DataFrame) -> None:
    accepted = scored[scored["accepted"]]
    best = accepted.iloc[0] if len(accepted) else scored.iloc[0]
    base_name = "base_no_calibration"
    selected = [base_name, str(best["config"])]
    selected_summary = summary[summary["config"].isin(selected)].sort_values(["config", "period"]).to_dict("records")
    selected_zones = zone_summary[
        (zone_summary["config"].isin(selected)) & (zone_summary["period"] == "weak_sep_oct")
    ].sort_values(["config", "zone"]).to_dict("records")
    lines = [
        "# Open-Water Calibrated Hybrid",
        "",
        "- Base model: `hybrid065_h1_convgru`",
        "- Calibration target: suppress false low-concentration ice in September-October open water.",
        "- Calibration is date-gated to September-October, so the March-April strict holdout should remain unchanged unless this gate is changed.",
        "",
        "## Selected Configuration",
        "",
        "```text",
        f"config={best['config']}",
        f"weak_dmae_gain_vs_base={fmt(float(best['weak_dmae_gain_vs_base']))}",
        f"open_water_dmae_gain_vs_base={fmt(float(best['open_water_dmae_gain_vs_base']))}",
        f"ice_edge_dmae_damage_vs_base={fmt(float(best['ice_edge_dmae_damage_vs_base']))}",
        f"strict_dmae_damage_vs_base={fmt(float(best['strict_dmae_damage_vs_base']))}",
        f"accepted={best['accepted']}",
        "```",
        "",
        "Negative gains mean improvement over the uncalibrated base. The selected configuration is accepted only if it improves weak-period/open-water MAE, keeps ice-edge MAE better than the adapter, and leaves the strict March-April holdout unchanged.",
        "",
        "## Base vs Selected",
        "",
    ]
    lines.extend(
        markdown_table(
            selected_summary,
            [
                ("Config", "config"),
                ("Period", "period"),
                ("Rows", "rows"),
                ("dMAE", "mean_dmae_vs_adapter"),
                ("dRMSE", "mean_drmse_vs_adapter"),
                ("dIoU15", "mean_diou15_vs_adapter"),
                ("Bias", "mean_bias"),
            ],
        )
    )
    lines.extend(["", "## Weak Period Spatial Zones", ""])
    lines.extend(
        markdown_table(
            selected_zones,
            [
                ("Config", "config"),
                ("Zone", "zone"),
                ("dMAE", "mean_dmae_vs_adapter"),
                ("dRMSE", "mean_drmse_vs_adapter"),
                ("dIoU15", "mean_diou15_vs_adapter"),
                ("Bias", "mean_bias"),
            ],
        )
    )
    lines.extend(
        [
            "",
            "## Top Configurations",
            "",
        ]
    )
    lines.extend(
        markdown_table(
            scored.head(12).to_dict("records"),
            [
                ("Config", "config"),
                ("Accepted", "accepted"),
                ("Score", "score"),
                ("Weak dMAE", "weak_dmae"),
                ("Open Water dMAE", "open_water_dmae"),
                ("Ice Edge dMAE", "ice_edge_dmae"),
                ("Strict dMAE", "strict_dmae"),
            ],
        )
    )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- The experiment is a calibration probe, not a replacement for retraining.",
            "- A useful configuration must improve September-October open-water MAE while keeping the ice-edge zone better than the adapter. Some damage relative to the uncalibrated base is acceptable only if it is explicitly reported.",
            "- Because the calibration is season-gated, the current strict March-April holdout is expected to stay identical to the base model.",
            "- If this result is accepted, the next scientific step is to integrate the same idea into training as an open-water false-ice penalty and validate it on a future September-October holdout.",
            "",
            "## Artifacts",
            "",
            "```text",
            "data/reports/open_water_calibrated_hybrid/config_scores.csv",
            "data/reports/open_water_calibrated_hybrid/selected_config.json",
            "data/reports/open_water_calibrated_hybrid/summary_by_config_period.csv",
            "data/reports/open_water_calibrated_hybrid/zone_summary_by_config_period.csv",
            "```",
            "",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    items = build_predictions_for_periods()
    metrics, zones = evaluate_configs(items, calibration_configs())
    summary, zone_summary = summarize(metrics, zones)
    scored = score_configs(summary, zone_summary)

    metrics.to_csv(args.out_dir / "metrics_by_config.csv", index=False)
    zones.to_csv(args.out_dir / "zone_metrics_by_config.csv", index=False)
    summary.to_csv(args.out_dir / "summary_by_config_period.csv", index=False)
    zone_summary.to_csv(args.out_dir / "zone_summary_by_config_period.csv", index=False)
    scored.to_csv(args.out_dir / "config_scores.csv", index=False)
    write_summary(args.out_dir, scored, summary, zone_summary)
    print(f"summary={args.out_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
