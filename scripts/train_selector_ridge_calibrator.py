from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from predict_gfs_style_cnn import load_model
from train_gfs_style_cnn import GFS_ZARR, SIC_ZARR, SeaIceForecastDataset, load_data, make_horizon_weights, split_samples
from train_mvp_cnn import DEFAULT_SIC_HISTORY_DAYS, HORIZONS, ICE_THRESHOLD, evaluate_persistence


ROOT = Path(".")
DEFAULT_WINTER_MODEL = (
    ROOT
    / "data"
    / "reports"
    / "gfs_style_expanded_thesis"
    / "horizon_conv_gru_short_focus_delta035_60ep"
    / "model.pt"
)
DEFAULT_WEAK_MODEL = (
    ROOT
    / "data"
    / "reports"
    / "gfs_style_expanded_thesis"
    / "dilated_short_focus_delta035_60ep"
    / "model.pt"
)
DEFAULT_OUT_DIR = ROOT / "data" / "reports" / "gfs_style_expanded_thesis" / "selector_ridge_calibrator"
FEATURE_NAMES = [
    "prediction",
    "source_sic",
    "source_local_mean_r2",
    "source_local_max_r2",
    "source_local_min_r2",
    "horizon_norm",
    "month_sin",
    "month_cos",
    "gfs_t2m_c_norm",
    "gfs_wind_norm",
]


def month_features(date: str) -> tuple[float, float]:
    month = int(date[5:7])
    angle = 2.0 * math.pi * (month - 1) / 12.0
    return math.sin(angle), math.cos(angle)


def is_weak_month(date: str) -> bool:
    return int(date[5:7]) in {9, 10}


def selector_uses_weak(date: str) -> bool:
    return is_weak_month(date)


def local_stats(source: np.ndarray, radius: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = torch.from_numpy(np.nan_to_num(source.astype("float32"), nan=0.0))[None, None]
    k = 2 * radius + 1
    local_max = F.max_pool2d(x, kernel_size=k, stride=1, padding=radius)
    local_min = -F.max_pool2d(-x, kernel_size=k, stride=1, padding=radius)
    local_mean = F.avg_pool2d(x, kernel_size=k, stride=1, padding=radius)
    return (
        local_mean.numpy()[0, 0].astype("float32"),
        local_max.numpy()[0, 0].astype("float32"),
        local_min.numpy()[0, 0].astype("float32"),
    )


def build_features(
    pred: np.ndarray,
    source: np.ndarray,
    source_mean: np.ndarray,
    source_max: np.ndarray,
    source_min: np.ndarray,
    gfs: dict[str, np.ndarray],
    gfs_index: int,
    h_idx: int,
    source_date: str,
    yy: np.ndarray,
    xx: np.ndarray,
) -> np.ndarray:
    month_sin, month_cos = month_features(source_date)
    u10 = gfs["GFS_U10"][gfs_index, h_idx][yy, xx]
    v10 = gfs["GFS_V10"][gfs_index, h_idx][yy, xx]
    t2m = gfs["GFS_T2M"][gfs_index, h_idx][yy, xx]
    wind = np.sqrt(u10 * u10 + v10 * v10)
    cols = [
        pred[yy, xx] / 100.0,
        source[yy, xx] / 100.0,
        source_mean[yy, xx] / 100.0,
        source_max[yy, xx] / 100.0,
        source_min[yy, xx] / 100.0,
        np.full(len(yy), (h_idx + 1) / 7.0, dtype="float32"),
        np.full(len(yy), month_sin, dtype="float32"),
        np.full(len(yy), month_cos, dtype="float32"),
        (t2m - 273.15) / 30.0,
        wind / 25.0,
    ]
    return np.column_stack(cols).astype("float32")


def init_sums() -> dict[int, dict[str, float]]:
    return {
        h: {"abs": 0.0, "sq": 0.0, "n": 0, "intersection": 0, "union": 0, "true_count": 0, "pred_count": 0}
        for h in HORIZONS
    }


def update_sums(sums: dict[int, dict[str, float]], pred: np.ndarray, true: np.ndarray, mask: np.ndarray) -> None:
    for h in HORIZONS:
        p = pred[h - 1][mask]
        t = true[h - 1][mask]
        valid = np.isfinite(p) & np.isfinite(t)
        err = p[valid] - t[valid]
        sums[h]["abs"] += float(np.abs(err).sum())
        sums[h]["sq"] += float((err * err).sum())
        sums[h]["n"] += int(valid.sum())
        pred_ice = (p >= ICE_THRESHOLD) & valid
        true_ice = (t >= ICE_THRESHOLD) & valid
        sums[h]["intersection"] += int(np.logical_and(pred_ice, true_ice).sum())
        sums[h]["union"] += int(np.logical_or(pred_ice, true_ice).sum())
        sums[h]["true_count"] += int(true_ice.sum())
        sums[h]["pred_count"] += int(pred_ice.sum())


def finalize_sums(sums: dict[int, dict[str, float]]) -> dict[int, dict[str, float]]:
    out = {}
    for h, row in sums.items():
        dice_den = row["true_count"] + row["pred_count"]
        out[h] = {
            "mae": row["abs"] / row["n"],
            "rmse": float(np.sqrt(row["sq"] / row["n"])),
            "iou_ice_15": row["intersection"] / row["union"] if row["union"] else float("nan"),
            "dice_ice_15": 2 * row["intersection"] / dice_den if dice_den else float("nan"),
            "n_pixels": int(row["n"]),
        }
    return out


def ridge_fit(x: np.ndarray, y: np.ndarray, alpha: float) -> dict[str, np.ndarray]:
    x_mean = x.mean(axis=0)
    x_std = x.std(axis=0)
    x_std[x_std < 1e-6] = 1.0
    xz = (x - x_mean) / x_std
    design = np.column_stack([np.ones(len(xz), dtype="float32"), xz]).astype("float64")
    reg = np.eye(design.shape[1], dtype="float64") * alpha
    reg[0, 0] = 0.0
    coef = np.linalg.solve(design.T @ design + reg, design.T @ y.astype("float64"))
    return {"coef": coef.astype("float32"), "x_mean": x_mean.astype("float32"), "x_std": x_std.astype("float32")}


def ridge_predict(model: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    xz = (x - model["x_mean"]) / model["x_std"]
    design = np.column_stack([np.ones(len(xz), dtype="float32"), xz])
    return (design @ model["coef"]).astype("float32")


@torch.no_grad()
def collect_predictions(
    winter_model: torch.nn.Module,
    weak_model: torch.nn.Module,
    loader: DataLoader,
    samples: list[dict[str, object]],
    device: torch.device,
) -> dict[str, np.ndarray]:
    pred_by_date = {}
    offset = 0
    for x, _y, _weights in loader:
        batch_samples = samples[offset : offset + len(x)]
        offset += len(x)
        x_device = x.to(device)
        winter_pred = winter_model(x_device).cpu().numpy() * 100.0
        weak_pred = weak_model(x_device).cpu().numpy() * 100.0
        for i, sample in enumerate(batch_samples):
            date = str(sample["date"])
            pred_by_date[date] = weak_pred[i] if selector_uses_weak(date) else winter_pred[i]
    return pred_by_date


def sample_training_rows(
    sic: np.ndarray,
    gfs: dict[str, np.ndarray],
    mask: np.ndarray,
    samples: list[dict[str, object]],
    pred_by_date: dict[str, np.ndarray],
    rng: np.random.Generator,
    pixels_per_horizon: int,
    weak_only: bool,
) -> tuple[np.ndarray, np.ndarray]:
    x_rows = []
    y_rows = []
    valid_y, valid_x = np.where(mask)
    for sample in samples:
        source_date = str(sample["date"])
        if weak_only and not is_weak_month(source_date):
            continue
        source = sic[int(sample["sic_index"])].astype("float32")
        source_mean, source_max, source_min = local_stats(source)
        pred = pred_by_date[source_date]
        for h_idx, target_idx in enumerate(sample["target_indices"]):
            n = min(pixels_per_horizon, len(valid_y))
            picked = rng.choice(len(valid_y), size=n, replace=False)
            yy = valid_y[picked]
            xx = valid_x[picked]
            target = sic[int(target_idx)].astype("float32")
            features = build_features(
                pred[h_idx],
                source,
                source_mean,
                source_max,
                source_min,
                gfs,
                int(sample["gfs_index"]),
                h_idx,
                source_date,
                yy,
                xx,
            )
            residual = (target[yy, xx] - pred[h_idx, yy, xx]).astype("float32") / 100.0
            finite = np.isfinite(features).all(axis=1) & np.isfinite(residual)
            x_rows.append(features[finite])
            y_rows.append(residual[finite])
    return np.vstack(x_rows), np.concatenate(y_rows)


def evaluate_calibrator(
    sic: np.ndarray,
    gfs: dict[str, np.ndarray],
    mask: np.ndarray,
    splits: dict[str, list[dict[str, object]]],
    pred_by_split: dict[str, dict[str, np.ndarray]],
    model: dict[str, np.ndarray],
    apply_weak_only: bool,
    max_correction: float,
) -> dict[str, dict[int, dict[str, float]]]:
    metrics_by_split = {}
    valid_y, valid_x = np.where(mask)
    for split_name, samples in splits.items():
        if split_name == "train":
            continue
        sums = init_sums()
        for sample in samples:
            source_date = str(sample["date"])
            pred = pred_by_split[split_name][source_date].copy()
            if (not apply_weak_only) or is_weak_month(source_date):
                source = sic[int(sample["sic_index"])].astype("float32")
                source_mean, source_max, source_min = local_stats(source)
                for h_idx, _target_idx in enumerate(sample["target_indices"]):
                    features = build_features(
                        pred[h_idx],
                        source,
                        source_mean,
                        source_max,
                        source_min,
                        gfs,
                        int(sample["gfs_index"]),
                        h_idx,
                        source_date,
                        valid_y,
                        valid_x,
                    )
                    correction = ridge_predict(model, features).reshape(-1) * 100.0
                    correction = np.clip(correction, -max_correction, max_correction)
                    calibrated = pred[h_idx].copy()
                    calibrated[valid_y, valid_x] = np.clip(calibrated[valid_y, valid_x] + correction, 0.0, 100.0)
                    pred[h_idx] = calibrated
            true = np.stack([sic[int(idx)].astype("float32") for idx in sample["target_indices"]])
            update_sums(sums, pred, true, mask)
        metrics_by_split[split_name] = finalize_sums(sums)
    return metrics_by_split


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def mean(values: list[float]) -> float:
    finite = [value for value in values if value == value]
    return sum(finite) / len(finite) if finite else float("nan")


def fmt(value: float) -> str:
    return "nan" if value != value else f"{value:.4f}"


def write_reports(
    metrics_by_variant: dict[str, dict[str, dict[int, dict[str, float]]]],
    persistence_by_split: dict[str, dict[int, dict[str, float]]],
    config: dict[str, object],
    out_dir: Path,
) -> None:
    metric_rows = []
    comparison_rows = []
    for variant, metrics_by_split in metrics_by_variant.items():
        for split_name, metrics in metrics_by_split.items():
            for h, row in metrics.items():
                metric_rows.append({"variant": variant, "split": split_name, "horizon_days": h, **row})
                base = persistence_by_split[split_name][h]
                comparison_rows.append(
                    {
                        "variant": variant,
                        "split": split_name,
                        "horizon_days": h,
                        "mae": row["mae"],
                        "rmse": row["rmse"],
                        "iou_ice_15": row["iou_ice_15"],
                        "mae_delta": row["mae"] - base["mae"],
                        "rmse_delta": row["rmse"] - base["rmse"],
                        "iou_delta": row["iou_ice_15"] - base["iou_ice_15"],
                    }
                )
    write_csv(out_dir / "metrics.csv", metric_rows)
    write_csv(out_dir / "comparison_vs_persistence.csv", comparison_rows)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    lines = [
        "# Selector Ridge Calibrator",
        "",
        "- Model type: ridge regression on residual `target - selector_prediction`.",
        "- Prediction correction is clipped before adding to the selector output.",
        f"- Metrics: `{out_dir / 'metrics.csv'}`",
        f"- Comparison: `{out_dir / 'comparison_vs_persistence.csv'}`",
        "",
        "## Mean Skill Vs Persistence",
        "",
        "| Variant | Split | dMAE | dRMSE | dIoU |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for variant in metrics_by_variant:
        for split_name in metrics_by_variant[variant]:
            group = [row for row in comparison_rows if row["variant"] == variant and row["split"] == split_name]
            lines.append(
                f"| {variant} | {split_name} | {fmt(mean([float(row['mae_delta']) for row in group]))} | "
                f"{fmt(mean([float(row['rmse_delta']) for row in group]))} | "
                f"{fmt(mean([float(row['iou_delta']) for row in group]))} |"
            )

    lines.extend(
        [
            "",
            "## Decision Notes",
            "",
            "- `weak_only` is the safer candidate if all-season calibration degrades winter validation.",
            "- A useful calibrator must improve weak Sep-Oct without materially degrading winter Mar-Apr.",
            "",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sic-zarr", type=Path, default=SIC_ZARR)
    parser.add_argument("--gfs-zarr", type=Path, default=GFS_ZARR)
    parser.add_argument("--winter-model-path", type=Path, default=DEFAULT_WINTER_MODEL)
    parser.add_argument("--weak-model-path", type=Path, default=DEFAULT_WEAK_MODEL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--pixels-per-horizon", type=int, default=250)
    parser.add_argument("--ridge-alpha", type=float, default=25.0)
    parser.add_argument("--max-correction", type=float, default=10.0)
    args = parser.parse_args()

    rng = np.random.default_rng(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    winter_model, winter_config = load_model(device, args.winter_model_path)
    weak_model, weak_config = load_model(device, args.weak_model_path)
    feature_set = str(winter_config.get("feature_set", "gfs_basic"))
    if feature_set != str(weak_config.get("feature_set", "gfs_basic")):
        raise ValueError("selector models must use the same feature_set")

    sic, gfs, static, mask_np, samples, skipped = load_data(args.sic_zarr, args.gfs_zarr, DEFAULT_SIC_HISTORY_DAYS)
    splits, unused_dates = split_samples(samples, "thesis")
    horizon_weights = make_horizon_weights("uniform")
    loaders = {
        name: DataLoader(
            SeaIceForecastDataset(sic, gfs, static, rows, DEFAULT_SIC_HISTORY_DAYS, horizon_weights, feature_set),
            batch_size=args.batch_size,
            shuffle=False,
        )
        for name, rows in splits.items()
    }
    pred_by_split = {
        name: collect_predictions(winter_model, weak_model, loader, splits[name], device) for name, loader in loaders.items()
    }

    print("fitting all-season ridge", flush=True)
    x_all, y_all = sample_training_rows(
        sic, gfs, mask_np, splits["train"], pred_by_split["train"], rng, args.pixels_per_horizon, weak_only=False
    )
    all_model = ridge_fit(x_all, y_all, args.ridge_alpha)

    print("fitting weak-only ridge", flush=True)
    x_weak, y_weak = sample_training_rows(
        sic, gfs, mask_np, splits["train"], pred_by_split["train"], rng, args.pixels_per_horizon, weak_only=True
    )
    weak_model_ridge = ridge_fit(x_weak, y_weak, args.ridge_alpha)

    metrics_by_variant = {
        "all_season": evaluate_calibrator(
            sic, gfs, mask_np, splits, pred_by_split, all_model, apply_weak_only=False, max_correction=args.max_correction
        ),
        "weak_only": evaluate_calibrator(
            sic,
            gfs,
            mask_np,
            splits,
            pred_by_split,
            weak_model_ridge,
            apply_weak_only=True,
            max_correction=args.max_correction,
        ),
    }
    persistence_by_split = {
        name: evaluate_persistence(loaders[name], mask_np, DEFAULT_SIC_HISTORY_DAYS) for name in loaders if name != "train"
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out_dir / "ridge_models.npz",
        all_coef=all_model["coef"],
        all_x_mean=all_model["x_mean"],
        all_x_std=all_model["x_std"],
        weak_coef=weak_model_ridge["coef"],
        weak_x_mean=weak_model_ridge["x_mean"],
        weak_x_std=weak_model_ridge["x_std"],
        feature_names=np.array(FEATURE_NAMES, dtype=object),
    )
    config = {
        "winter_model_path": str(args.winter_model_path),
        "weak_model_path": str(args.weak_model_path),
        "ridge_alpha": args.ridge_alpha,
        "max_correction": args.max_correction,
        "pixels_per_horizon": args.pixels_per_horizon,
        "feature_names": FEATURE_NAMES,
        "train_rows_all": int(len(y_all)),
        "train_rows_weak": int(len(y_weak)),
        "sample_counts": {name: len(rows) for name, rows in splits.items()},
        "skipped_dates": skipped,
        "unused_dates": unused_dates,
    }
    write_reports(metrics_by_variant, persistence_by_split, config, args.out_dir)
    print(f"summary={args.out_dir / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
