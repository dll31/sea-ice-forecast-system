from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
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
OUT_DIR = ROOT / "data" / "reports" / "gfs_style_robustness" / "hybrid065_h1_convgru"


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


def metric_values(pred: np.ndarray, target: np.ndarray, persistence: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    valid = mask & np.isfinite(pred) & np.isfinite(target) & np.isfinite(persistence)
    if not np.any(valid):
        raise ValueError("no valid cells for metrics")
    p = pred[valid].astype("float32")
    t = target[valid].astype("float32")
    s = persistence[valid].astype("float32")
    err = p - t
    perr = s - t
    pred_ice = p >= 15.0
    target_ice = t >= 15.0
    persistence_ice = s >= 15.0
    inter = np.logical_and(pred_ice, target_ice).sum()
    union = np.logical_or(pred_ice, target_ice).sum()
    persistence_inter = np.logical_and(persistence_ice, target_ice).sum()
    persistence_union = np.logical_or(persistence_ice, target_ice).sum()
    iou = float(inter / union) if union else np.nan
    persistence_iou = float(persistence_inter / persistence_union) if persistence_union else np.nan
    return {
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err * err).mean())),
        "bias": float(err.mean()),
        "iou15": iou,
        "persistence_mae": float(np.abs(perr).mean()),
        "persistence_rmse": float(np.sqrt((perr * perr).mean())),
        "persistence_bias": float(perr.mean()),
        "persistence_iou15": persistence_iou,
    }


def add_prefixed(row: dict[str, object], prefix: str, values: dict[str, float]) -> None:
    for key, value in values.items():
        row[f"{prefix}_{key}"] = value


def mean(values: list[float]) -> float:
    finite = [value for value in values if value == value]
    return float(sum(finite) / len(finite)) if finite else float("nan")


def fmt(value: float) -> str:
    return "nan" if value != value else f"{value:.4f}"


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize_group(rows: list[dict[str, object]], key: str) -> list[str]:
    groups: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault(str(row[key]), []).append(row)
    lines = [
        f"## By {key}",
        "",
        "| Group | Rows | dMAE vs adapter | dRMSE vs adapter | dIoU15 vs adapter | MAE wins | RMSE wins | IoU wins | dMAE vs persistence | dRMSE vs persistence | dIoU15 vs persistence |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in sorted(groups):
        group = groups[name]
        dmae_adapter = [float(row["delta_mae_vs_adapter"]) for row in group]
        drmse_adapter = [float(row["delta_rmse_vs_adapter"]) for row in group]
        diou_adapter = [float(row["delta_iou15_vs_adapter"]) for row in group]
        dmae_persistence = [float(row["delta_mae_vs_persistence"]) for row in group]
        drmse_persistence = [float(row["delta_rmse_vs_persistence"]) for row in group]
        diou_persistence = [float(row["delta_iou15_vs_persistence"]) for row in group]
        lines.append(
            f"| {name} | {len(group)} | {fmt(mean(dmae_adapter))} | {fmt(mean(drmse_adapter))} | {fmt(mean(diou_adapter))} | "
            f"{sum(1 for value in dmae_adapter if value < 0)}/{len(group)} | "
            f"{sum(1 for value in drmse_adapter if value < 0)}/{len(group)} | "
            f"{sum(1 for value in diou_adapter if value > 0)}/{len(group)} | "
            f"{fmt(mean(dmae_persistence))} | {fmt(mean(drmse_persistence))} | {fmt(mean(diou_persistence))} |"
        )
    lines.append("")
    return lines


def write_summary(path: Path, rows: list[dict[str, object]], skipped: list[str]) -> None:
    lines = [
        "# GFS-Style Robustness Evaluation",
        "",
        "- Model: `hybrid065_h1_convgru`",
        "- Meaning: `+1 horizon_conv_gru`, `+2..+7 hybrid_current065_edge035`",
        f"- Metrics: `{path.parent / 'metrics.csv'}`",
        f"- Source dates: `{len(set(row['source_date'] for row in rows))}`",
        f"- Rows: `{len(rows)}`",
        "",
        "Negative dMAE/dRMSE and positive dIoU15 are better.",
        "",
        "Important: `train` and `val` groups are diagnostic only because the component models were trained on those periods. The `test` group is the strict chronological holdout.",
        "",
    ]
    for key in ("split", "season", "month", "horizon_days"):
        lines.extend(summarize_group(rows, key))
    if skipped:
        lines.extend(["## Skipped Dates", "", *(f"- {item}" for item in skipped), ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_paths = {
        "convgru": ROOT / "data" / "reports" / "gfs_style_temporal" / "horizon_conv_gru_short_focus_delta035_60ep" / "model.pt",
        "dilated": ROOT / "data" / "reports" / "gfs_style_cnn_experiments" / "dilated_short_focus_delta035_60ep" / "model.pt",
        "unet": ROOT / "data" / "reports" / "gfs_style_cnn_experiments" / "unet_front_loaded_delta035_60ep" / "model.pt",
        "edge_dilated": ROOT / "data" / "reports" / "gfs_style_cnn_experiments" / "dilated_edge_weighted_delta035_60ep" / "model.pt",
        "edge_unet": ROOT / "data" / "reports" / "gfs_style_cnn_experiments" / "unet_edge_weighted_front_loaded_delta035_60ep" / "model.pt",
    }
    models = {}
    configs = {}
    for name, path in model_paths.items():
        models[name], configs[name] = load_gfs_style_model(device, path)
    adapter_model, adapter_config = load_adapter_model(device)
    adapter_history = int(adapter_config.get("sic_history_days", DEFAULT_SIC_HISTORY_DAYS))

    sic, _gfs, _static, mask, samples, skipped = load_data(SIC_ZARR, GFS_ZARR, DEFAULT_SIC_HISTORY_DAYS)
    samples = sorted(samples, key=lambda sample: str(sample["date"]))
    split_by_index = split_sample_indices(samples)
    sic_ds = xr.open_zarr(SIC_ZARR, consolidated=True)
    gfs_ds = xr.open_zarr(GFS_ZARR, consolidated=True)
    rows = []
    try:
        for sample_index, sample in enumerate(samples):
            source_date = str(sample["date"])
            sic_index = int(sample["sic_index"])
            gfs_index = int(sample["gfs_index"])
            target_indices = list(sample["target_indices"])
            x_by_model = {}
            with torch.no_grad():
                for name, model in models.items():
                    config = configs[name]
                    history = int(config.get("sic_history_days", DEFAULT_SIC_HISTORY_DAYS))
                    feature_set = canonical_feature_set(config)
                    x = build_gfs_style_features(sic_ds, gfs_ds, sic_index, gfs_index, history, feature_set, source_date).to(device)
                    x_by_model[name] = model(x).cpu().numpy()[0].astype("float32") * 100.0
                adapter_pred = []
                for horizon in HORIZONS:
                    x = build_adapter_features(sic_ds, gfs_ds, sic_index, gfs_index, horizon, adapter_history).to(device)
                    pred_all = adapter_model(x).cpu().numpy()[0].astype("float32") * 100.0
                    adapter_pred.append(pred_all[horizon - 1])
            current_mean = (x_by_model["dilated"] + x_by_model["unet"]) * 0.5
            edge_mean = (x_by_model["edge_dilated"] + x_by_model["edge_unet"]) * 0.5
            hybrid = current_mean * 0.65 + edge_mean * 0.35
            candidate = hybrid.copy()
            candidate[0] = x_by_model["convgru"][0]
            adapter = np.stack(adapter_pred).astype("float32")
            persistence = sic[sic_index].astype("float32")
            for h_idx, horizon in enumerate(HORIZONS):
                target = sic[target_indices[h_idx]].astype("float32")
                candidate_metrics = metric_values(candidate[h_idx], target, persistence, mask)
                adapter_metrics = metric_values(adapter[h_idx], target, persistence, mask)
                row: dict[str, object] = {
                    "source_date": source_date,
                    "split": split_by_index[sample_index],
                    "season": season(source_date),
                    "month": source_date[:7],
                    "horizon_days": int(horizon),
                    "valid_date": date_string(gfs_ds["valid_time"].values[gfs_index, h_idx]),
                }
                add_prefixed(row, "candidate", candidate_metrics)
                add_prefixed(row, "adapter", adapter_metrics)
                row["delta_mae_vs_adapter"] = candidate_metrics["mae"] - adapter_metrics["mae"]
                row["delta_rmse_vs_adapter"] = candidate_metrics["rmse"] - adapter_metrics["rmse"]
                row["delta_iou15_vs_adapter"] = candidate_metrics["iou15"] - adapter_metrics["iou15"]
                row["delta_mae_vs_persistence"] = candidate_metrics["mae"] - candidate_metrics["persistence_mae"]
                row["delta_rmse_vs_persistence"] = candidate_metrics["rmse"] - candidate_metrics["persistence_rmse"]
                row["delta_iou15_vs_persistence"] = candidate_metrics["iou15"] - candidate_metrics["persistence_iou15"]
                rows.append(row)
            if (sample_index + 1) % 25 == 0 or sample_index + 1 == len(samples):
                print(f"evaluated={sample_index + 1}/{len(samples)}", flush=True)
    finally:
        sic_ds.close()
        gfs_ds.close()

    write_csv(args.out_dir / "metrics.csv", rows)
    write_summary(args.out_dir / "summary.md", rows, skipped)
    print(f"summary={args.out_dir / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
