from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import xarray as xr

from train_mvp_cnn import (
    DEFAULT_SIC_HISTORY_DAYS,
    HORIZONS,
    ICE_THRESHOLD_NORM,
    build_model,
    evaluate_model,
    evaluate_persistence,
    forecast_loss,
    masked_bce_loss,
    masked_mae,
    masked_mse,
    masked_soft_dice_loss,
    soft_ice_probability,
    weighted_denominator,
)


ROOT = Path(".")
SIC_ZARR = ROOT / "data" / "processed" / "mvp_barents_kara.zarr"
GFS_ZARR = ROOT / "data" / "processed" / "gfs_barents_kara_forecasts.zarr"
OUT_DIR = ROOT / "data" / "reports" / "gfs_style_cnn_smoke"


class SeaIceForecastDataset(Dataset):
    def __init__(
        self,
        sic: np.ndarray,
        gfs: dict[str, np.ndarray],
        static: dict[str, np.ndarray],
        samples: list[dict[str, object]],
        sic_history_days: int,
        horizon_weights: np.ndarray,
        feature_set: str,
        weak_months: set[int] | None = None,
        weak_month_weight: float = 1.0,
    ) -> None:
        self.sic = sic
        self.gfs = gfs
        self.static = static
        self.samples = samples
        self.sic_history_days = sic_history_days
        self.horizon_weights = horizon_weights.astype("float32")
        self.feature_set = feature_set
        self.weak_months = weak_months or set()
        self.weak_month_weight = float(weak_month_weight)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sample = self.samples[item]
        sic_index = int(sample["sic_index"])
        gfs_index = int(sample["gfs_index"])
        target_indices = list(sample["target_indices"])

        features = [
            np.nan_to_num(self.sic[sic_index - offset] / 100.0, nan=0.0, posinf=0.0, neginf=0.0)
            for offset in reversed(range(self.sic_history_days))
        ]
        features.extend(
            np.nan_to_num(self.gfs["GFS_U10"][gfs_index, h] / 20.0, nan=0.0, posinf=0.0, neginf=0.0)
            for h in range(len(HORIZONS))
        )
        features.extend(
            np.nan_to_num(self.gfs["GFS_V10"][gfs_index, h] / 20.0, nan=0.0, posinf=0.0, neginf=0.0)
            for h in range(len(HORIZONS))
        )
        features.extend(
            np.nan_to_num((self.gfs["GFS_T2M"][gfs_index, h] - 273.15) / 30.0, nan=0.0, posinf=0.0, neginf=0.0)
            for h in range(len(HORIZONS))
        )
        if self.feature_set == "gfs_static_time":
            features.extend(
                np.nan_to_num(
                    np.sqrt(self.gfs["GFS_U10"][gfs_index, h] ** 2 + self.gfs["GFS_V10"][gfs_index, h] ** 2) / 25.0,
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                for h in range(len(HORIZONS))
            )
            features.extend(
                [
                    self.static["lat_norm"],
                    self.static["lon_norm"],
                    self.static[str(sample["date"]) + "_doy_sin"],
                    self.static[str(sample["date"]) + "_doy_cos"],
                ]
            )

        x = np.stack(features).astype("float32")
        y = np.stack(
            [np.nan_to_num(self.sic[idx] / 100.0, nan=0.0, posinf=0.0, neginf=0.0) for idx in target_indices]
        ).astype("float32")
        weights = self.horizon_weights.copy()
        month = int(str(sample["date"])[5:7])
        if month in self.weak_months:
            weights *= self.weak_month_weight
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(weights)


def as_date_strings(values: np.ndarray) -> list[str]:
    return [str(value)[:10] for value in values]


def normalize_coord(values: np.ndarray) -> np.ndarray:
    arr = values.astype("float32")
    finite = np.isfinite(arr)
    low = float(np.nanmin(arr[finite]))
    high = float(np.nanmax(arr[finite]))
    if math.isclose(low, high):
        return np.zeros_like(arr, dtype="float32")
    return (((arr - low) / (high - low)) * 2.0 - 1.0).astype("float32")


def date_doy_channels(date: str, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    day = np.datetime64(date).astype("datetime64[D]")
    year_start = day.astype("datetime64[Y]").astype("datetime64[D]")
    doy = int((day - year_start).astype(int)) + 1
    angle = 2.0 * math.pi * (doy - 1) / 366.0
    sin_map = np.full(shape, math.sin(angle), dtype="float32")
    cos_map = np.full(shape, math.cos(angle), dtype="float32")
    return sin_map, cos_map


def build_static_features(lat: np.ndarray, lon: np.ndarray, sample_dates: list[str]) -> dict[str, np.ndarray]:
    static = {
        "lat_norm": np.nan_to_num(normalize_coord(lat), nan=0.0, posinf=0.0, neginf=0.0),
        "lon_norm": np.nan_to_num(normalize_coord(lon), nan=0.0, posinf=0.0, neginf=0.0),
    }
    shape = static["lat_norm"].shape
    for date in sorted(set(sample_dates)):
        sin_map, cos_map = date_doy_channels(date, shape)
        static[f"{date}_doy_sin"] = sin_map
        static[f"{date}_doy_cos"] = cos_map
    return static


def input_channels_for_feature_set(feature_set: str, sic_history_days: int) -> int:
    base = sic_history_days + 7 + 7 + 7
    if feature_set == "gfs_basic":
        return base
    if feature_set == "gfs_static_time":
        return base + 7 + 2 + 2
    raise ValueError(f"unknown feature set: {feature_set}")


def feature_description(feature_set: str) -> str:
    if feature_set == "gfs_basic":
        return "sic_history_plus_gfs_future_u10_v10_t2m"
    if feature_set == "gfs_static_time":
        return "sic_history_plus_gfs_future_u10_v10_t2m_wind_speed_lat_lon_doy"
    raise ValueError(f"unknown feature set: {feature_set}")


def load_data(
    sic_zarr: Path,
    gfs_zarr: Path,
    sic_history_days: int,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, list[dict[str, object]], list[str]]:
    sic_ds = xr.open_zarr(sic_zarr, consolidated=True)
    gfs_ds = xr.open_zarr(gfs_zarr, consolidated=True)
    try:
        sic = sic_ds["SIC"].values.astype("float32")
        mask = sic_ds["VALID_ICE_MASK"].values.astype(bool)
        sic_dates = as_date_strings(sic_ds.time.values)
        sic_date_to_index = {date: i for i, date in enumerate(sic_dates)}

        gfs = {
            "GFS_U10": gfs_ds["GFS_U10"].values.astype("float32"),
            "GFS_V10": gfs_ds["GFS_V10"].values.astype("float32"),
            "GFS_T2M": gfs_ds["GFS_T2M"].values.astype("float32"),
        }
        gfs_dates = as_date_strings(gfs_ds.time.values)
        valid_dates = [[str(value)[:10] for value in row] for row in gfs_ds["valid_time"].values]

        samples = []
        skipped = []
        for gfs_index, source_date in enumerate(gfs_dates):
            sic_index = sic_date_to_index.get(source_date)
            if sic_index is None:
                skipped.append(f"{source_date}: missing source SIC")
                continue
            if sic_index < sic_history_days - 1:
                skipped.append(f"{source_date}: not enough SIC history")
                continue
            target_indices = [sic_date_to_index.get(date) for date in valid_dates[gfs_index]]
            if any(idx is None for idx in target_indices):
                skipped.append(f"{source_date}: missing one or more target SIC dates")
                continue
            samples.append(
                {
                    "date": source_date,
                    "gfs_index": gfs_index,
                    "sic_index": sic_index,
                    "target_indices": target_indices,
                }
            )
        static = build_static_features(sic_ds.lat.values, sic_ds.lon.values, [str(sample["date"]) for sample in samples])
        return sic, gfs, static, mask, samples, skipped
    finally:
        sic_ds.close()
        gfs_ds.close()


def split_samples(
    samples: list[dict[str, object]],
    mode: str = "fraction",
) -> tuple[dict[str, list[dict[str, object]]], list[str]]:
    samples = sorted(samples, key=lambda sample: str(sample["date"]))
    n = len(samples)
    if n == 0:
        raise ValueError("no trainable GFS-style samples found")
    if n < 3:
        return {"train": samples, "val": samples, "test": samples}, []
    if mode == "thesis":
        splits = {
            "train": [],
            "val": [],
            "test_weak_sep_oct": [],
            "test_winter_mar_apr": [],
        }
        unused = []
        for sample in samples:
            date = str(sample["date"])
            if "2022-09-01" <= date <= "2024-12-31":
                splits["train"].append(sample)
            elif "2025-01-01" <= date <= "2025-08-31":
                splits["val"].append(sample)
            elif "2025-09-01" <= date <= "2025-10-31":
                splits["test_weak_sep_oct"].append(sample)
            elif "2026-03-16" <= date <= "2026-04-18":
                splits["test_winter_mar_apr"].append(sample)
            else:
                unused.append(date)
        if not splits["train"]:
            raise ValueError("thesis split produced no train samples")
        if not splits["val"]:
            raise ValueError("thesis split produced no validation samples")
        return {name: rows for name, rows in splits.items() if rows}, unused
    if mode != "fraction":
        raise ValueError(f"unknown split mode: {mode}")
    train_end = max(1, int(round(n * 0.70)))
    val_end = max(train_end + 1, int(round(n * 0.85)))
    if val_end >= n:
        val_end = n - 1
    return {
        "train": samples[:train_end],
        "val": samples[train_end:val_end],
        "test": samples[val_end:],
    }, []


def limit_samples_per_split(
    splits: dict[str, list[dict[str, object]]],
    max_samples: int | None,
) -> dict[str, list[dict[str, object]]]:
    if max_samples is None or max_samples <= 0:
        return splits
    return {name: rows[:max_samples] for name, rows in splits.items()}


def make_horizon_weights(mode: str) -> np.ndarray:
    if mode == "uniform":
        weights = np.ones(len(HORIZONS), dtype="float32")
    elif mode == "short_focus":
        weights = np.array([1.45, 1.30, 1.20, 1.10, 1.00, 0.95, 0.90], dtype="float32")
    elif mode == "front_loaded":
        weights = np.array([1.80, 1.55, 1.30, 1.10, 0.95, 0.80, 0.70], dtype="float32")
    elif mode == "long_focus":
        weights = np.array([0.80, 0.90, 1.00, 1.10, 1.25, 1.40, 1.55], dtype="float32")
    else:
        raise ValueError(f"unknown horizon weight mode: {mode}")
    return weights / float(weights.mean())


def parse_months(value: str) -> set[int]:
    months = set()
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        month = int(part)
        if month < 1 or month > 12:
            raise ValueError(f"invalid month: {month}")
        months.add(month)
    return months


def mean_rmse(metrics: dict[int, dict[str, float]]) -> float:
    return float(np.mean([row["rmse"] for row in metrics.values()]))


def target_gradient_weight(target: torch.Tensor, mask: torch.Tensor, strength: float) -> torch.Tensor:
    dx = F.pad(torch.abs(target[:, :, :, 1:] - target[:, :, :, :-1]), (0, 1, 0, 0))
    dy = F.pad(torch.abs(target[:, :, 1:, :] - target[:, :, :-1, :]), (0, 0, 0, 1))
    grad = torch.clamp((dx + dy) * 8.0, 0.0, 1.0)
    return 1.0 + strength * grad * mask


def threshold_band_weight(target: torch.Tensor, mask: torch.Tensor, strength: float, width: float) -> torch.Tensor:
    dist = torch.abs(target - ICE_THRESHOLD_NORM)
    band = torch.clamp(1.0 - dist / width, 0.0, 1.0)
    return 1.0 + strength * band * mask


def source_threshold_band_weight(
    source_sic: torch.Tensor | None,
    target: torch.Tensor,
    mask: torch.Tensor,
    strength: float,
    width: float,
) -> torch.Tensor:
    if source_sic is None or strength <= 0.0:
        return torch.ones_like(target)
    source = source_sic
    if source.ndim == 3:
        source = source[:, None, :, :]
    dist = torch.abs(source - ICE_THRESHOLD_NORM)
    band = torch.clamp(1.0 - dist / width, 0.0, 1.0)
    return 1.0 + strength * band * mask


def masked_weighted_mae(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    weights: torch.Tensor,
    pixel_weights: torch.Tensor,
) -> torch.Tensor:
    diff = torch.abs(pred - target) * mask * weights * pixel_weights
    return diff.sum() / (weighted_denominator(mask, weights, pred) * pixel_weights.mean().clamp_min(1e-6))


def masked_weighted_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    weights: torch.Tensor,
    pixel_weights: torch.Tensor,
) -> torch.Tensor:
    diff = (pred - target) * mask
    loss = diff * diff * weights * pixel_weights
    return loss.sum() / (weighted_denominator(mask, weights, pred) * pixel_weights.mean().clamp_min(1e-6))


def masked_weighted_huber(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    weights: torch.Tensor,
    pixel_weights: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    loss = F.smooth_l1_loss(pred, target, reduction="none", beta=beta) * mask * weights * pixel_weights
    return loss.sum() / (weighted_denominator(mask, weights, pred) * pixel_weights.mean().clamp_min(1e-6))


def masked_edge_bce_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    weights: torch.Tensor,
    pixel_weights: torch.Tensor,
) -> torch.Tensor:
    pred_ice = soft_ice_probability(pred).clamp(1e-4, 1.0 - 1e-4)
    target_ice = (target >= ICE_THRESHOLD_NORM).float()
    bce = F.binary_cross_entropy(pred_ice, target_ice, reduction="none") * mask * weights * pixel_weights
    return bce.sum() / (weighted_denominator(mask, weights, pred) * pixel_weights.mean().clamp_min(1e-6))


def aux_ice_edge_bce_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    weights: torch.Tensor,
    edge_strength: float,
    threshold_strength: float,
    threshold_width: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    target_ice = (target >= ICE_THRESHOLD_NORM).float()
    edge_weight = target_gradient_weight(target, mask, edge_strength)
    threshold_weight = threshold_band_weight(target, mask, threshold_strength, threshold_width)
    pixel_weights = edge_weight * threshold_weight
    bce = F.binary_cross_entropy_with_logits(logits, target_ice, reduction="none") * mask * weights * pixel_weights
    loss = bce.sum() / (weighted_denominator(mask, weights, logits) * pixel_weights.mean().clamp_min(1e-6))
    with torch.no_grad():
        pred_ice = torch.sigmoid(logits) >= 0.5
        true_ice = target_ice >= 0.5
        valid = mask > 0.0
        intersection = (pred_ice & true_ice & valid).sum().float()
        union = ((pred_ice | true_ice) & valid).sum().float().clamp_min(1.0)
    return loss, {
        "aux_edge_bce": float(loss.detach().cpu()),
        "aux_edge_iou": float((intersection / union).detach().cpu()),
        "aux_edge_pixel_weight_mean": float(pixel_weights.detach().mean().cpu()),
    }


def gfs_forecast_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    weights: torch.Tensor,
    mode: str,
    edge_strength: float,
    threshold_strength: float,
    threshold_width: float,
    source_threshold_strength: float = 0.0,
    huber_beta: float = 0.05,
    source_sic: torch.Tensor | None = None,
    open_water_penalty: float = 0.0,
    open_water_source_threshold: float = 0.02,
    open_water_target_threshold: float = 0.15,
    open_water_pred_threshold: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    if mode == "standard":
        loss, parts = forecast_loss(pred, target, mask, weights)
        if open_water_penalty > 0.0:
            ow_loss = open_water_false_ice_loss(
                pred,
                target,
                mask,
                weights,
                source_sic,
                open_water_source_threshold,
                open_water_target_threshold,
                open_water_pred_threshold,
            )
            loss = loss + open_water_penalty * ow_loss
            parts["open_water_false_ice"] = float(ow_loss.detach().cpu())
        return loss, parts
    if mode not in {"edge_weighted", "edge_huber"}:
        raise ValueError(f"unknown loss mode: {mode}")

    edge_weight = target_gradient_weight(target, mask, edge_strength)
    threshold_weight = threshold_band_weight(target, mask, threshold_strength, threshold_width)
    source_threshold_weight = source_threshold_band_weight(
        source_sic, target, mask, source_threshold_strength, threshold_width
    )
    pixel_weights = edge_weight * threshold_weight * source_threshold_weight

    mse = masked_mse(pred, target, mask, weights)
    mae = masked_mae(pred, target, mask, weights)
    edge_mse = masked_weighted_mse(pred, target, mask, weights, pixel_weights)
    edge_mae = masked_weighted_mae(pred, target, mask, weights, pixel_weights)
    edge_huber = masked_weighted_huber(pred, target, mask, weights, pixel_weights, huber_beta)
    dice = masked_soft_dice_loss(pred, target, mask, weights)
    bce = masked_bce_loss(pred, target, mask, weights)
    edge_bce = masked_edge_bce_loss(pred, target, mask, weights, pixel_weights)

    if mode == "edge_huber":
        loss = 0.55 * edge_huber + 0.15 * edge_mae + 0.10 * mae + 0.10 * dice + 0.10 * edge_bce
    else:
        loss = 0.25 * mse + 0.20 * mae + 0.20 * edge_mse + 0.20 * edge_mae + 0.10 * dice + 0.05 * edge_bce
    parts = {
        "mse": float(mse.detach().cpu()),
        "mae": float(mae.detach().cpu()),
        "dice": float(dice.detach().cpu()),
        "bce": float(bce.detach().cpu()),
        "edge_mse": float(edge_mse.detach().cpu()),
        "edge_mae": float(edge_mae.detach().cpu()),
        "edge_huber": float(edge_huber.detach().cpu()),
        "edge_bce": float(edge_bce.detach().cpu()),
        "pixel_weight_mean": float(pixel_weights.detach().mean().cpu()),
    }
    if open_water_penalty > 0.0:
        ow_loss = open_water_false_ice_loss(
            pred,
            target,
            mask,
            weights,
            source_sic,
            open_water_source_threshold,
            open_water_target_threshold,
            open_water_pred_threshold,
        )
        loss = loss + open_water_penalty * ow_loss
        parts["open_water_false_ice"] = float(ow_loss.detach().cpu())
    return loss, parts


def open_water_false_ice_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    weights: torch.Tensor,
    source_sic: torch.Tensor | None,
    source_threshold: float,
    target_threshold: float,
    pred_threshold: float,
) -> torch.Tensor:
    if source_sic is None:
        source_gate = torch.ones_like(pred)
    else:
        source_gate = (source_sic < source_threshold).float()
        if source_gate.ndim == 3:
            source_gate = source_gate[:, None, :, :]
    target_gate = (target < target_threshold).float()
    open_water = source_gate * target_gate * mask
    excess = torch.relu(pred - pred_threshold)
    loss = excess * excess * open_water * weights
    denom = (open_water * weights).sum().clamp_min(1.0)
    return loss.sum() / denom


def write_reports(
    history: list[dict[str, float]],
    metrics_by_split: dict[str, dict[int, dict[str, float]]],
    persistence_by_split: dict[str, dict[int, dict[str, float]]],
    config: dict[str, object],
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    rows = []
    comparison_rows = []
    for split_name, metrics in metrics_by_split.items():
        for h, row in metrics.items():
            rows.append({"split": split_name, "horizon_days": h, **row})
            base = persistence_by_split[split_name][h]
            comparison_rows.append(
                {
                    "split": split_name,
                    "horizon_days": h,
                    "cnn_mae": row["mae"],
                    "persistence_mae": base["mae"],
                    "mae_delta": row["mae"] - base["mae"],
                    "cnn_rmse": row["rmse"],
                    "persistence_rmse": base["rmse"],
                    "rmse_delta": row["rmse"] - base["rmse"],
                    "cnn_iou_ice_15": row["iou_ice_15"],
                    "persistence_iou_ice_15": base["iou_ice_15"],
                    "iou_delta": row["iou_ice_15"] - base["iou_ice_15"],
                }
            )

    with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["split", "horizon_days", "mae", "rmse", "iou_ice_15", "dice_ice_15", "n_pixels"],
        )
        writer.writeheader()
        writer.writerows(rows)

    with (out_dir / "comparison_vs_persistence.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "split",
                "horizon_days",
                "cnn_mae",
                "persistence_mae",
                "mae_delta",
                "cnn_rmse",
                "persistence_rmse",
                "rmse_delta",
                "cnn_iou_ice_15",
                "persistence_iou_ice_15",
                "iou_delta",
            ],
        )
        writer.writeheader()
        writer.writerows(comparison_rows)

    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    lines = [
        "# GFS-Style CNN Metrics",
        "",
        f"- Split mode: `{config.get('split_mode', 'fraction')}`",
        "",
        f"- Train samples: `{config['train_samples']}`",
        f"- Validation samples: `{config['val_samples']}`",
        f"- Test samples: `{config['test_samples']}`",
        f"- Weak-regime test samples: `{config.get('test_weak_sep_oct_samples', 0)}`",
        f"- Winter strict test samples: `{config.get('test_winter_mar_apr_samples', 0)}`",
        f"- Input channels: `{config['input_channels']}`",
        f"- Epochs run: `{len(history)}`",
        f"- Device: `{config['device']}`",
        "",
        "## Metrics",
        "",
        "| Split | Horizon | MAE | RMSE | IoU | Dice |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['split']} | +{row['horizon_days']} | {row['mae']:.4f} | {row['rmse']:.4f} | "
            f"{row['iou_ice_15']:.4f} | {row['dice_ice_15']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Comparison Vs Persistence",
            "",
            "Negative deltas mean the CNN is better.",
            "",
            "| Split | Horizon | MAE Delta | RMSE Delta | IoU Delta |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in comparison_rows:
        lines.append(
            f"| {row['split']} | +{row['horizon_days']} | {row['mae_delta']:.4f} | "
            f"{row['rmse_delta']:.4f} | {row['iou_delta']:.4f} |"
        )
    lines.extend(["", "## Skipped GFS Dates", "", *(f"- {item}" for item in config["skipped_dates"]), ""])
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sic-zarr", type=Path, default=SIC_ZARR)
    parser.add_argument("--gfs-zarr", type=Path, default=GFS_ZARR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--sic-history-days", type=int, default=DEFAULT_SIC_HISTORY_DAYS)
    parser.add_argument(
        "--model",
        choices=[
            "residual_cnn",
            "residual_dilated_cnn",
            "residual_unet",
            "horizon_conv_gru",
            "horizon_conv_gru_aux_edge",
            "horizon_conv_lstm",
        ],
        default="residual_cnn",
    )
    parser.add_argument("--max-delta", type=float, default=None)
    parser.add_argument(
        "--horizon-weight-mode",
        choices=["uniform", "short_focus", "front_loaded", "long_focus"],
        default="uniform",
    )
    parser.add_argument("--feature-set", choices=["gfs_basic", "gfs_static_time"], default="gfs_basic")
    parser.add_argument("--loss-mode", choices=["standard", "edge_weighted", "edge_huber"], default="standard")
    parser.add_argument("--split-mode", choices=["fraction", "thesis"], default="fraction")
    parser.add_argument("--edge-strength", type=float, default=1.5)
    parser.add_argument("--threshold-strength", type=float, default=1.5)
    parser.add_argument("--threshold-width", type=float, default=0.20)
    parser.add_argument("--source-threshold-strength", type=float, default=0.0)
    parser.add_argument("--huber-beta", type=float, default=0.05)
    parser.add_argument("--open-water-penalty", type=float, default=0.0)
    parser.add_argument("--open-water-source-threshold", type=float, default=0.02)
    parser.add_argument("--open-water-target-threshold", type=float, default=0.15)
    parser.add_argument("--open-water-pred-threshold", type=float, default=0.0)
    parser.add_argument("--train-weak-months", default="9,10")
    parser.add_argument("--train-weak-month-weight", type=float, default=1.0)
    parser.add_argument("--aux-edge-weight", type=float, default=0.0)
    parser.add_argument("--aux-edge-strength", type=float, default=0.8)
    parser.add_argument("--aux-edge-threshold-strength", type=float, default=1.5)
    parser.add_argument("--max-samples-per-split", type=int, default=None)
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sic, gfs, static, mask_np, samples, skipped = load_data(args.sic_zarr, args.gfs_zarr, args.sic_history_days)
    splits, unused_dates = split_samples(samples, args.split_mode)
    splits = limit_samples_per_split(splits, args.max_samples_per_split)
    horizon_weights = make_horizon_weights(args.horizon_weight_mode)
    train_weak_months = parse_months(args.train_weak_months)
    print(
        "samples: "
        + " ".join(f"{name}={len(rows)}" for name, rows in splits.items())
        + f" skipped={len(skipped)}",
        flush=True,
    )

    loaders = {
        name: DataLoader(
            SeaIceForecastDataset(
                sic,
                gfs,
                static,
                rows,
                args.sic_history_days,
                horizon_weights,
                args.feature_set,
                train_weak_months if name == "train" and args.train_weak_month_weight != 1.0 else set(),
                args.train_weak_month_weight if name == "train" else 1.0,
            ),
            batch_size=args.batch_size,
            shuffle=(name == "train"),
        )
        for name, rows in splits.items()
    }

    input_channels = input_channels_for_feature_set(args.feature_set, args.sic_history_days)
    model = build_model(args.model, input_channels, len(HORIZONS), args.sic_history_days).to(device)
    if args.max_delta is not None:
        model.max_delta = float(args.max_delta)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    mask = torch.from_numpy(mask_np.astype("float32")).to(device)[None, None, :, :]

    best_state = None
    best_val = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        part_sums: dict[str, float] = {}
        batches = 0
        for x, y, sample_weights in loaders["train"]:
            x = x.to(device)
            y = y.to(device)
            sample_weights = sample_weights.to(device)[:, :, None, None]
            optimizer.zero_grad(set_to_none=True)
            aux_logits = None
            if args.aux_edge_weight > 0.0:
                if not hasattr(model, "forward_with_aux"):
                    raise ValueError("--aux-edge-weight requires a model with forward_with_aux")
                pred, aux_logits = model.forward_with_aux(x)
            else:
                pred = model(x)
            loss, parts = gfs_forecast_loss(
                pred,
                y,
                mask,
                sample_weights,
                args.loss_mode,
                args.edge_strength,
                args.threshold_strength,
                args.threshold_width,
                args.source_threshold_strength,
                args.huber_beta,
                x[:, args.sic_history_days - 1, :, :],
                args.open_water_penalty,
                args.open_water_source_threshold,
                args.open_water_target_threshold,
                args.open_water_pred_threshold,
            )
            if aux_logits is not None:
                aux_loss, aux_parts = aux_ice_edge_bce_loss(
                    aux_logits,
                    y,
                    mask,
                    sample_weights,
                    args.aux_edge_strength,
                    args.aux_edge_threshold_strength,
                    args.threshold_width,
                )
                loss = loss + args.aux_edge_weight * aux_loss
                parts.update(aux_parts)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach().cpu())
            for key, value in parts.items():
                part_sums[key] = part_sums.get(key, 0.0) + value
            batches += 1

        val_metrics = evaluate_model(model, loaders["val"], mask_np, device)
        val_rmse_mean = mean_rmse(val_metrics)
        train_loss = loss_sum / max(batches, 1)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_mse": part_sums.get("mse", 0.0) / max(batches, 1),
            "train_mae": part_sums.get("mae", 0.0) / max(batches, 1),
            "train_dice": part_sums.get("dice", 0.0) / max(batches, 1),
            "train_bce": part_sums.get("bce", 0.0) / max(batches, 1),
            "train_edge_mse": part_sums.get("edge_mse", 0.0) / max(batches, 1),
            "train_edge_mae": part_sums.get("edge_mae", 0.0) / max(batches, 1),
            "train_edge_huber": part_sums.get("edge_huber", 0.0) / max(batches, 1),
            "train_edge_bce": part_sums.get("edge_bce", 0.0) / max(batches, 1),
            "train_open_water_false_ice": part_sums.get("open_water_false_ice", 0.0) / max(batches, 1),
            "train_pixel_weight_mean": part_sums.get("pixel_weight_mean", 0.0) / max(batches, 1),
            "train_aux_edge_bce": part_sums.get("aux_edge_bce", 0.0) / max(batches, 1),
            "train_aux_edge_iou": part_sums.get("aux_edge_iou", 0.0) / max(batches, 1),
            "train_aux_edge_pixel_weight_mean": part_sums.get("aux_edge_pixel_weight_mean", 0.0) / max(batches, 1),
            "val_rmse_mean": val_rmse_mean,
        }
        history.append(row)
        print(f"epoch={epoch} train_loss={train_loss:.6f} val_rmse_mean={val_rmse_mean:.4f}", flush=True)
        if val_rmse_mean < best_val:
            best_val = val_rmse_mean
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "model": args.model,
                "sic_history_days": args.sic_history_days,
                "horizons": list(HORIZONS),
                "input_channels": input_channels,
                "max_delta_normalized_sic": float(model.max_delta),
                "feature_set": args.feature_set,
                "feature_description": feature_description(args.feature_set),
                "loss_mode": args.loss_mode,
                "split_mode": args.split_mode,
                "edge_strength": args.edge_strength,
                "threshold_strength": args.threshold_strength,
                "threshold_width": args.threshold_width,
                "source_threshold_strength": args.source_threshold_strength,
                "huber_beta": args.huber_beta,
                "open_water_penalty": args.open_water_penalty,
                "open_water_source_threshold": args.open_water_source_threshold,
                "open_water_target_threshold": args.open_water_target_threshold,
                "open_water_pred_threshold": args.open_water_pred_threshold,
                "train_weak_months": sorted(train_weak_months),
                "train_weak_month_weight": args.train_weak_month_weight,
                "horizon_weight_mode": args.horizon_weight_mode,
                "horizon_weights": horizon_weights.tolist(),
                "aux_edge_weight": args.aux_edge_weight,
                "aux_edge_strength": args.aux_edge_strength,
                "aux_edge_threshold_strength": args.aux_edge_threshold_strength,
                "max_samples_per_split": args.max_samples_per_split,
            },
        },
        args.out_dir / "model.pt",
    )

    eval_split_names = [name for name in splits if name != "train"]
    metrics_by_split = {name: evaluate_model(model, loaders[name], mask_np, device) for name in eval_split_names}
    persistence_by_split = {
        name: evaluate_persistence(loaders[name], mask_np, args.sic_history_days) for name in eval_split_names
    }
    config = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "device": str(device),
        "model": args.model,
        "sic_history_days": args.sic_history_days,
        "input_channels": input_channels,
        "feature_set": args.feature_set,
        "feature_description": feature_description(args.feature_set),
        "loss_mode": args.loss_mode,
        "split_mode": args.split_mode,
        "edge_strength": args.edge_strength,
        "threshold_strength": args.threshold_strength,
        "threshold_width": args.threshold_width,
        "source_threshold_strength": args.source_threshold_strength,
        "huber_beta": args.huber_beta,
        "open_water_penalty": args.open_water_penalty,
        "open_water_source_threshold": args.open_water_source_threshold,
        "open_water_target_threshold": args.open_water_target_threshold,
        "open_water_pred_threshold": args.open_water_pred_threshold,
        "train_weak_months": sorted(train_weak_months),
        "train_weak_month_weight": args.train_weak_month_weight,
        "max_delta": float(model.max_delta),
        "horizon_weight_mode": args.horizon_weight_mode,
        "horizon_weights": horizon_weights.tolist(),
        "aux_edge_weight": args.aux_edge_weight,
        "aux_edge_strength": args.aux_edge_strength,
        "aux_edge_threshold_strength": args.aux_edge_threshold_strength,
        "max_samples_per_split": args.max_samples_per_split,
        "train_samples": len(splits["train"]),
        "val_samples": len(splits["val"]),
        "test_samples": len(splits.get("test", [])),
        "test_weak_sep_oct_samples": len(splits.get("test_weak_sep_oct", [])),
        "test_winter_mar_apr_samples": len(splits.get("test_winter_mar_apr", [])),
        "sample_dates": {name: [str(sample["date"]) for sample in rows] for name, rows in splits.items()},
        "skipped_dates": skipped,
        "unused_dates": unused_dates,
    }
    write_reports(history, metrics_by_split, persistence_by_split, config, args.out_dir)
    for split_name, metrics in metrics_by_split.items():
        for h, row in metrics.items():
            base = persistence_by_split[split_name][h]
            print(
                f"{split_name} +{h}: MAE={row['mae']:.4f} RMSE={row['rmse']:.4f} "
                f"IoU={row['iou_ice_15']:.4f} dRMSE={row['rmse'] - base['rmse']:.4f}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
