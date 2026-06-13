from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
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
DEFAULT_OUT_DIR = ROOT / "data" / "reports" / "gfs_style_expanded_thesis" / "regime_aware_selector"


def date_month(date: str) -> int:
    return int(date[5:7])


def selector_model_name(date: str) -> str:
    return "weak_model" if date_month(date) in {9, 10} else "winter_model"


def init_sums() -> dict[int, dict[str, float]]:
    return {
        h: {"abs": 0.0, "sq": 0.0, "n": 0, "intersection": 0, "union": 0, "true_count": 0, "pred_count": 0}
        for h in HORIZONS
    }


def update_sums(sums: dict[int, dict[str, float]], pred: np.ndarray, true: np.ndarray, mask: np.ndarray) -> None:
    for h in HORIZONS:
        p = pred[:, h - 1, :, :][:, mask]
        t = true[:, h - 1, :, :][:, mask]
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
    metrics = {}
    for h, row in sums.items():
        dice_den = row["true_count"] + row["pred_count"]
        metrics[h] = {
            "mae": row["abs"] / row["n"],
            "rmse": float(np.sqrt(row["sq"] / row["n"])),
            "iou_ice_15": row["intersection"] / row["union"] if row["union"] else float("nan"),
            "dice_ice_15": 2 * row["intersection"] / dice_den if dice_den else float("nan"),
            "n_pixels": int(row["n"]),
        }
    return metrics


@torch.no_grad()
def evaluate_selector(
    winter_model: torch.nn.Module,
    weak_model: torch.nn.Module,
    loader: DataLoader,
    samples: list[dict[str, object]],
    mask_np: np.ndarray,
    device: torch.device,
) -> tuple[dict[int, dict[str, float]], dict[str, int]]:
    winter_model.eval()
    weak_model.eval()
    mask = mask_np.astype(bool)
    sums = init_sums()
    counts = {"winter_model": 0, "weak_model": 0}
    offset = 0
    for x, y, _weights in loader:
        batch_samples = samples[offset : offset + len(x)]
        offset += len(x)
        x_device = x.to(device)
        winter_pred = winter_model(x_device).cpu().numpy() * 100.0
        weak_pred = weak_model(x_device).cpu().numpy() * 100.0
        pred = winter_pred.copy()
        for i, sample in enumerate(batch_samples):
            chosen = selector_model_name(str(sample["date"]))
            counts[chosen] += 1
            if chosen == "weak_model":
                pred[i] = weak_pred[i]
        update_sums(sums, pred, y.numpy() * 100.0, mask)
    return finalize_sums(sums), counts


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: float) -> str:
    return "nan" if value != value else f"{value:.4f}"


def mean(values: list[float]) -> float:
    finite = [value for value in values if value == value]
    return sum(finite) / len(finite) if finite else float("nan")


def write_reports(
    metrics_by_split: dict[str, dict[int, dict[str, float]]],
    persistence_by_split: dict[str, dict[int, dict[str, float]]],
    selection_counts: dict[str, dict[str, int]],
    config: dict[str, object],
    out_dir: Path,
) -> None:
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
                    "selector_mae": row["mae"],
                    "persistence_mae": base["mae"],
                    "mae_delta": row["mae"] - base["mae"],
                    "selector_rmse": row["rmse"],
                    "persistence_rmse": base["rmse"],
                    "rmse_delta": row["rmse"] - base["rmse"],
                    "selector_iou_ice_15": row["iou_ice_15"],
                    "persistence_iou_ice_15": base["iou_ice_15"],
                    "iou_delta": row["iou_ice_15"] - base["iou_ice_15"],
                }
            )

    write_csv(out_dir / "metrics.csv", rows)
    write_csv(out_dir / "comparison_vs_persistence.csv", comparison_rows)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    lines = [
        "# Regime-Aware GFS-Style Selector",
        "",
        f"- Winter/default model: `{config['winter_model_path']}`",
        f"- Weak-regime model: `{config['weak_model_path']}`",
        "- Rule: source months `09` and `10` use weak-regime model; all other months use winter/default model.",
        f"- Metrics: `{out_dir / 'metrics.csv'}`",
        f"- Comparison: `{out_dir / 'comparison_vs_persistence.csv'}`",
        "",
        "## Selection Counts",
        "",
        "| Split | Winter/default | Weak-regime |",
        "| --- | ---: | ---: |",
    ]
    for split_name, counts in selection_counts.items():
        lines.append(f"| {split_name} | {counts.get('winter_model', 0)} | {counts.get('weak_model', 0)} |")

    lines.extend(
        [
            "",
            "## Mean Skill Vs Persistence",
            "",
            "| Split | dMAE | dRMSE | dIoU |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for split_name in metrics_by_split:
        group = [row for row in comparison_rows if row["split"] == split_name]
        lines.append(
            f"| {split_name} | {fmt(mean([float(row['mae_delta']) for row in group]))} | "
            f"{fmt(mean([float(row['rmse_delta']) for row in group]))} | "
            f"{fmt(mean([float(row['iou_delta']) for row in group]))} |"
        )

    lines.extend(
        [
            "",
            "## Metrics",
            "",
            "| Split | Horizon | MAE | RMSE | IoU | Dice |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['split']} | +{row['horizon_days']} | {row['mae']:.4f} | {row['rmse']:.4f} | "
            f"{row['iou_ice_15']:.4f} | {row['dice_ice_15']:.4f} |"
        )
    lines.append("")
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sic-zarr", type=Path, default=SIC_ZARR)
    parser.add_argument("--gfs-zarr", type=Path, default=GFS_ZARR)
    parser.add_argument("--winter-model-path", type=Path, default=DEFAULT_WINTER_MODEL)
    parser.add_argument("--weak-model-path", type=Path, default=DEFAULT_WEAK_MODEL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sic-history-days", type=int, default=DEFAULT_SIC_HISTORY_DAYS)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    winter_model, winter_config = load_model(device, args.winter_model_path)
    weak_model, weak_config = load_model(device, args.weak_model_path)
    if winter_config.get("feature_set", "gfs_basic") != weak_config.get("feature_set", "gfs_basic"):
        raise ValueError("selector models must use the same feature_set")
    feature_set = str(winter_config.get("feature_set", "gfs_basic"))

    sic, gfs, static, mask_np, samples, skipped = load_data(args.sic_zarr, args.gfs_zarr, args.sic_history_days)
    splits, unused_dates = split_samples(samples, "thesis")
    horizon_weights = make_horizon_weights("uniform")

    loaders = {
        name: DataLoader(
            SeaIceForecastDataset(sic, gfs, static, rows, args.sic_history_days, horizon_weights, feature_set),
            batch_size=args.batch_size,
            shuffle=False,
        )
        for name, rows in splits.items()
        if name != "train"
    }

    metrics_by_split = {}
    persistence_by_split = {}
    selection_counts = {}
    for split_name, loader in loaders.items():
        rows = splits[split_name]
        metrics, counts = evaluate_selector(winter_model, weak_model, loader, rows, mask_np, device)
        metrics_by_split[split_name] = metrics
        persistence_by_split[split_name] = evaluate_persistence(loader, mask_np, args.sic_history_days)
        selection_counts[split_name] = counts

    args.out_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "winter_model_path": str(args.winter_model_path),
        "weak_model_path": str(args.weak_model_path),
        "sic_zarr": str(args.sic_zarr),
        "gfs_zarr": str(args.gfs_zarr),
        "split_mode": "thesis",
        "feature_set": feature_set,
        "selection_rule": "month in {9,10} -> weak_model else winter_model",
        "sample_counts": {name: len(rows) for name, rows in splits.items()},
        "skipped_dates": skipped,
        "unused_dates": unused_dates,
    }
    write_reports(metrics_by_split, persistence_by_split, selection_counts, config, args.out_dir)
    print(f"summary={args.out_dir / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
