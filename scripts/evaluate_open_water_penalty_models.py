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
OUT_DIR = ROOT / "data" / "reports" / "open_water_penalty_models"

DEFAULT_MODELS = {
    "dilated_base": ROOT
    / "data"
    / "reports"
    / "gfs_style_cnn_experiments"
    / "dilated_short_focus_delta035_60ep"
    / "model.pt",
    "dilated_ow005": ROOT
    / "data"
    / "reports"
    / "gfs_style_cnn_experiments"
    / "dilated_open_water_penalty005_delta035_60ep"
    / "model.pt",
    "dilated_ow010": ROOT
    / "data"
    / "reports"
    / "gfs_style_cnn_experiments"
    / "dilated_open_water_penalty010_delta035_60ep"
    / "model.pt",
    "dilated_ow020": ROOT
    / "data"
    / "reports"
    / "gfs_style_cnn_experiments"
    / "dilated_open_water_penalty020_delta035_60ep"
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


def finite_mean(series: pd.Series) -> float:
    finite = series.replace([np.inf, -np.inf], np.nan).dropna()
    return float(finite.mean()) if len(finite) else float("nan")


def fmt(value: float) -> str:
    return "nan" if not np.isfinite(value) else f"{value:.4f}"


def evaluate(model_paths: dict[str, Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {}
    configs = {}
    for name, path in model_paths.items():
        models[name], configs[name] = load_gfs_style_model(device, path)
    adapter_model, adapter_config = load_adapter_model(device)
    adapter_history = int(adapter_config.get("sic_history_days", DEFAULT_SIC_HISTORY_DAYS))

    sic, _gfs, _static, mask, samples, _skipped = load_data(SIC_ZARR, GFS_ZARR, DEFAULT_SIC_HISTORY_DAYS)
    samples = sorted(samples, key=lambda sample: str(sample["date"]))
    split_by_index = split_sample_indices(samples)
    selected = [(idx, sample) for idx, sample in enumerate(samples) if period_name(str(sample["date"])) != "other"]
    sic_ds = xr.open_zarr(SIC_ZARR, consolidated=True)
    gfs_ds = xr.open_zarr(GFS_ZARR, consolidated=True)
    metric_rows = []
    zone_rows = []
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
            adapter = np.stack(adapter_pred).astype("float32")
            for h_idx, horizon in enumerate(HORIZONS):
                target = sic[target_indices[h_idx]].astype("float32")
                common = {
                    "source_date": source_date,
                    "valid_date": date_string(gfs_ds["valid_time"].values[gfs_index, h_idx]),
                    "period": period_name(source_date),
                    "split": split_by_index[sample_index],
                    "horizon_days": int(horizon),
                }
                for model_name, pred in pred_by_model.items():
                    metrics = metric_values(pred[h_idx], target, adapter[h_idx], mask)
                    metric_rows.append({"model": model_name, **common, **metrics})
                    for zone, zone_mask in zone_masks(target, mask).items():
                        z = metric_values(pred[h_idx], target, adapter[h_idx], zone_mask)
                        zone_rows.append({"model": model_name, **common, "zone": zone, **z})
            if position % 15 == 0 or position == len(selected):
                print(f"evaluated={position}/{len(selected)}", flush=True)
    finally:
        sic_ds.close()
        gfs_ds.close()
    return pd.DataFrame(metric_rows), pd.DataFrame(zone_rows)


def summarize(metrics: pd.DataFrame, zones: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for (model, period), group in metrics.groupby(["model", "period"], dropna=False):
        rows.append(
            {
                "model": model,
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
    zone_rows = []
    for (model, period, zone), group in zones.groupby(["model", "period", "zone"], dropna=False):
        zone_rows.append(
            {
                "model": model,
                "period": period,
                "zone": zone,
                "rows": len(group),
                "mean_dmae_vs_adapter": finite_mean(group["delta_mae_vs_adapter"]),
                "mean_drmse_vs_adapter": finite_mean(group["delta_rmse_vs_adapter"]),
                "mean_diou15_vs_adapter": finite_mean(group["delta_iou15_vs_adapter"]),
                "mean_bias": finite_mean(group["bias"]),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(zone_rows)


def score(summary: pd.DataFrame, zone_summary: pd.DataFrame) -> pd.DataFrame:
    weak = summary[summary["period"] == "weak_sep_oct"].set_index("model")
    strict = summary[summary["period"] == "strict_test_mar_apr"].set_index("model")
    open_water = zone_summary[
        (zone_summary["period"] == "weak_sep_oct") & (zone_summary["zone"] == "open_water_target_lt15")
    ].set_index("model")
    edge = zone_summary[
        (zone_summary["period"] == "weak_sep_oct") & (zone_summary["zone"] == "ice_edge_target_15_80")
    ].set_index("model")
    rows = []
    base = "dilated_base"
    for model in sorted(set(weak.index) & set(strict.index) & set(open_water.index) & set(edge.index)):
        rows.append(
            {
                "model": model,
                "weak_dmae": float(weak.loc[model, "mean_dmae_vs_adapter"]),
                "weak_drmse": float(weak.loc[model, "mean_drmse_vs_adapter"]),
                "weak_diou15": float(weak.loc[model, "mean_diou15_vs_adapter"]),
                "strict_dmae": float(strict.loc[model, "mean_dmae_vs_adapter"]),
                "strict_drmse": float(strict.loc[model, "mean_drmse_vs_adapter"]),
                "strict_diou15": float(strict.loc[model, "mean_diou15_vs_adapter"]),
                "open_water_dmae": float(open_water.loc[model, "mean_dmae_vs_adapter"]),
                "ice_edge_dmae": float(edge.loc[model, "mean_dmae_vs_adapter"]),
                "weak_gain_vs_base": float(weak.loc[model, "mean_dmae_vs_adapter"] - weak.loc[base, "mean_dmae_vs_adapter"]),
                "open_water_gain_vs_base": float(
                    open_water.loc[model, "mean_dmae_vs_adapter"] - open_water.loc[base, "mean_dmae_vs_adapter"]
                ),
                "ice_edge_damage_vs_base": float(
                    edge.loc[model, "mean_dmae_vs_adapter"] - edge.loc[base, "mean_dmae_vs_adapter"]
                ),
                "strict_damage_vs_base": float(
                    strict.loc[model, "mean_dmae_vs_adapter"] - strict.loc[base, "mean_dmae_vs_adapter"]
                ),
            }
        )
    out = pd.DataFrame(rows)
    out["accepted_probe"] = (
        (out["model"] != base)
        & (out["weak_gain_vs_base"] < 0)
        & (out["open_water_gain_vs_base"] < 0)
        & (out["ice_edge_dmae"] < 0)
        & (out["strict_damage_vs_base"] <= 0.05)
    )
    return out.sort_values(["accepted_probe", "weak_dmae"], ascending=[False, True])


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


def write_summary(path: Path, scored: pd.DataFrame, summary: pd.DataFrame, zone_summary: pd.DataFrame) -> None:
    best = scored.iloc[0]
    selected = ["dilated_base", str(best["model"])]
    lines = [
        "# Open-Water False-Ice Penalty Models",
        "",
        "- Architecture family: `residual_dilated_cnn`",
        "- Training change: additional open-water false-ice loss term.",
        "- Baseline for gains: `dilated_base`.",
        "",
        "## Selected Probe",
        "",
        "```text",
        f"model={best['model']}",
        f"accepted_probe={best['accepted_probe']}",
        f"weak_gain_vs_base={fmt(float(best['weak_gain_vs_base']))}",
        f"open_water_gain_vs_base={fmt(float(best['open_water_gain_vs_base']))}",
        f"ice_edge_damage_vs_base={fmt(float(best['ice_edge_damage_vs_base']))}",
        f"strict_damage_vs_base={fmt(float(best['strict_damage_vs_base']))}",
        "```",
        "",
        "## Model Scores",
        "",
    ]
    lines.extend(
        markdown_table(
            scored.to_dict("records"),
            [
                ("Model", "model"),
                ("Accepted", "accepted_probe"),
                ("Weak dMAE", "weak_dmae"),
                ("Open Water dMAE", "open_water_dmae"),
                ("Ice Edge dMAE", "ice_edge_dmae"),
                ("Strict dMAE", "strict_dmae"),
            ],
        )
    )
    lines.extend(["", "## Base vs Selected Periods", ""])
    lines.extend(
        markdown_table(
            summary[summary["model"].isin(selected)].sort_values(["model", "period"]).to_dict("records"),
            [
                ("Model", "model"),
                ("Period", "period"),
                ("dMAE", "mean_dmae_vs_adapter"),
                ("dRMSE", "mean_drmse_vs_adapter"),
                ("dIoU15", "mean_diou15_vs_adapter"),
                ("Bias", "mean_bias"),
            ],
        )
    )
    lines.extend(["", "## Base vs Selected Weak Spatial Zones", ""])
    lines.extend(
        markdown_table(
            zone_summary[
                (zone_summary["model"].isin(selected)) & (zone_summary["period"] == "weak_sep_oct")
            ].sort_values(["model", "zone"]).to_dict("records"),
            [
                ("Model", "model"),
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
            "## Interpretation",
            "",
            "- This evaluates whether the open-water diagnosis can be moved from post-hoc calibration into the training objective.",
            "- A successful probe should improve weak-period and open-water MAE without losing the ice-edge advantage against the adapter or damaging the strict holdout materially.",
            "- If a probe is accepted, the next step is to train the matching U-Net variant and rebuild the ensemble.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics, zones = evaluate(DEFAULT_MODELS)
    summary, zone_summary = summarize(metrics, zones)
    scored = score(summary, zone_summary)
    metrics.to_csv(args.out_dir / "metrics.csv", index=False)
    zones.to_csv(args.out_dir / "zone_metrics.csv", index=False)
    summary.to_csv(args.out_dir / "summary_by_model_period.csv", index=False)
    zone_summary.to_csv(args.out_dir / "zone_summary_by_model_period.csv", index=False)
    scored.to_csv(args.out_dir / "model_scores.csv", index=False)
    write_summary(args.out_dir / "summary.md", scored, summary, zone_summary)
    print(f"summary={args.out_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
