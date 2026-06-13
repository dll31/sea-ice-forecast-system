from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from predict_gfs_style_cnn import load_model
from train_gfs_style_cnn import SeaIceForecastDataset, load_data, make_horizon_weights, split_samples
from train_mvp_cnn import DEFAULT_SIC_HISTORY_DAYS, HORIZONS, ICE_THRESHOLD


ROOT = Path(".")
DEFAULT_SIC_ZARR = ROOT / "data" / "processed" / "barents_kara_full.zarr"
DEFAULT_GFS_ZARR = ROOT / "data" / "processed" / "gfs_barents_kara_full_forecasts.zarr"
DEFAULT_OUT_DIR = ROOT / "data" / "reports" / "gfs_style_full_region" / "long_model_validation"
MODELS = {
    "dilated_short_focus_30ep": ROOT / "data" / "reports" / "gfs_style_full_region" / "dilated_short_focus_30ep" / "model.pt",
    "convgru_short_focus_30ep": ROOT / "data" / "reports" / "gfs_style_full_region" / "convgru_short_focus_30ep" / "model.pt",
    "convgru_aux_edge_short_focus_30ep": ROOT
    / "data"
    / "reports"
    / "gfs_style_full_region"
    / "convgru_aux_edge_short_focus_30ep"
    / "model.pt",
    "convgru_aux_edge_open_water_penalty_30ep": ROOT
    / "data"
    / "reports"
    / "gfs_style_full_region"
    / "convgru_aux_edge_open_water_penalty_30ep"
    / "model.pt",
    "convgru_aux_edge_weak_month_weight25_30ep": ROOT
    / "data"
    / "reports"
    / "gfs_style_full_region"
    / "convgru_aux_edge_weak_month_weight25_30ep"
    / "model.pt",
    "convgru_aux_edge_weak_month_weight15_30ep": ROOT
    / "data"
    / "reports"
    / "gfs_style_full_region"
    / "convgru_aux_edge_weak_month_weight15_30ep"
    / "model.pt",
}
SPLITS = ("val", "test_weak_sep_oct", "test_winter_mar_apr")


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def compute_metrics(pred: np.ndarray, true: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    p = pred[mask]
    t = true[mask]
    valid = np.isfinite(p) & np.isfinite(t)
    p = p[valid]
    t = t[valid]
    err = p - t
    pred_ice = p >= ICE_THRESHOLD
    true_ice = t >= ICE_THRESHOLD
    intersection = np.logical_and(pred_ice, true_ice).sum()
    union = np.logical_or(pred_ice, true_ice).sum()
    dice_den = pred_ice.sum() + true_ice.sum()
    return {
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt(np.mean(err * err))),
        "iou_ice_15": float(intersection / union) if union else float("nan"),
        "dice_ice_15": float(2 * intersection / dice_den) if dice_den else float("nan"),
        "n_pixels": int(valid.sum()),
    }


@torch.no_grad()
def collect_rows(
    models: dict[str, torch.nn.Module],
    loader: DataLoader,
    samples: list[dict[str, object]],
    mask: np.ndarray,
    split_name: str,
    device: torch.device,
) -> list[dict[str, object]]:
    rows = []
    offset = 0
    for x, y, _weights in loader:
        batch_samples = samples[offset : offset + len(x)]
        offset += len(x)
        x_device = x.to(device)
        preds = {name: model(x_device).cpu().numpy() * 100.0 for name, model in models.items()}
        true = y.numpy() * 100.0
        source = x[:, DEFAULT_SIC_HISTORY_DAYS - 1].numpy() * 100.0
        preds["persistence"] = np.stack([np.stack([source[i].copy() for _ in HORIZONS]) for i in range(len(x))])

        for i, sample in enumerate(batch_samples):
            for run_name, pred in preds.items():
                for h_idx, horizon in enumerate(HORIZONS):
                    rows.append(
                        {
                            "run": run_name,
                            "split": split_name,
                            "source_date": str(sample["date"]),
                            "horizon_days": int(horizon),
                            **compute_metrics(pred[i, h_idx], true[i, h_idx], mask),
                        }
                    )
    return rows


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault((str(row["run"]), str(row["split"])), []).append(row)
    out = []
    for (run, split), group in sorted(groups.items()):
        out.append(
            {
                "run": run,
                "split": split,
                "mean_mae": float(np.mean([float(row["mae"]) for row in group])),
                "mean_rmse": float(np.mean([float(row["rmse"]) for row in group])),
                "mean_iou": float(np.nanmean([float(row["iou_ice_15"]) for row in group])),
                "mean_dice": float(np.nanmean([float(row["dice_ice_15"]) for row in group])),
            }
        )
    return out


def paired_deltas(rows: list[dict[str, object]], candidate: str, baseline: str) -> list[dict[str, object]]:
    by_key = {
        (str(row["run"]), str(row["split"]), str(row["source_date"]), int(row["horizon_days"])): row
        for row in rows
    }
    out = []
    for key, cand in by_key.items():
        run, split, date, horizon = key
        if run != candidate:
            continue
        base = by_key[(baseline, split, date, horizon)]
        out.append(
            {
                "candidate": candidate,
                "baseline": baseline,
                "split": split,
                "source_date": date,
                "horizon_days": horizon,
                "mae_delta": float(cand["mae"]) - float(base["mae"]),
                "rmse_delta": float(cand["rmse"]) - float(base["rmse"]),
                "iou_delta": float(cand["iou_ice_15"]) - float(base["iou_ice_15"]),
            }
        )
    return out


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator, iterations: int) -> tuple[float, float, float]:
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    means = np.empty(iterations, dtype="float64")
    for i in range(iterations):
        picked = rng.integers(0, len(values), size=len(values))
        means[i] = values[picked].mean()
    return float(values.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def safe_mean(values: list[float]) -> float:
    arr = np.array(values, dtype="float64")
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if len(arr) else float("nan")


def bootstrap_deltas(delta_rows: list[dict[str, object]], iterations: int, seed: int) -> list[dict[str, object]]:
    rng = np.random.default_rng(seed)
    groups: dict[tuple[str, str, str], list[dict[str, object]]] = {}
    for row in delta_rows:
        groups.setdefault((str(row["candidate"]), str(row["baseline"]), str(row["split"])), []).append(row)

    out = []
    for (candidate, baseline, split), group in sorted(groups.items()):
        dates = sorted({str(row["source_date"]) for row in group})
        per_date = []
        for date in dates:
            date_rows = [row for row in group if row["source_date"] == date]
            per_date.append(
                {
                    "mae_delta": float(np.mean([float(row["mae_delta"]) for row in date_rows])),
                    "rmse_delta": float(np.mean([float(row["rmse_delta"]) for row in date_rows])),
                    "iou_delta": safe_mean([float(row["iou_delta"]) for row in date_rows]),
                }
            )
        for metric in ("mae_delta", "rmse_delta", "iou_delta"):
            values = np.array([row[metric] for row in per_date], dtype="float64")
            values = values[np.isfinite(values)]
            mean, low, high = bootstrap_ci(values, rng, iterations)
            out.append(
                {
                    "candidate": candidate,
                    "baseline": baseline,
                    "split": split,
                    "metric": metric,
                    "mean": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "n_dates": len(dates),
                }
            )
    return out


def fmt(value: float) -> str:
    return "nan" if value != value else f"{value:.4f}"


def write_report(out_dir: Path, summary_rows: list[dict[str, object]], ci_rows: list[dict[str, object]]) -> None:
    lines = [
        "# Full-Region Long Model Validation",
        "",
        "- Bootstrap confidence intervals are paired by source date inside each split.",
        "- Negative MAE/RMSE deltas are better; positive IoU deltas are better.",
        "",
        "## Summary",
        "",
        "| Run | Split | MAE | RMSE | IoU | Dice |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['run']} | {row['split']} | {fmt(float(row['mean_mae']))} | "
            f"{fmt(float(row['mean_rmse']))} | {fmt(float(row['mean_iou']))} | {fmt(float(row['mean_dice']))} |"
        )

    lines.extend(
        [
            "",
            "## Bootstrap Deltas",
            "",
            "| Candidate | Baseline | Split | Metric | Mean | 95% CI low | 95% CI high | Dates |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in ci_rows:
        lines.append(
            f"| {row['candidate']} | {row['baseline']} | {row['split']} | {row['metric']} | "
            f"{fmt(float(row['mean']))} | {fmt(float(row['ci95_low']))} | "
            f"{fmt(float(row['ci95_high']))} | {row['n_dates']} |"
        )

    lines.extend(
        [
            "",
            "## Decision",
            "",
            "Keep `convgru_aux_edge_short_focus_30ep` as the current promoted full-region model.",
            "",
            "It is not the best validation-only model, but it has the best winter stress split and weak-regime balance among the 30-epoch candidates. The paired bootstrap table should be used to state where the advantage is statistically stable and where it is only a practical robustness preference.",
            "",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sic-zarr", type=Path, default=DEFAULT_SIC_ZARR)
    parser.add_argument("--gfs-zarr", type=Path, default=DEFAULT_GFS_ZARR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {}
    configs = {}
    for name, path in MODELS.items():
        model, config = load_model(device, path)
        models[name] = model
        configs[name] = config

    feature_sets = {str(config.get("feature_set", "gfs_basic")) for config in configs.values()}
    if len(feature_sets) != 1:
        raise ValueError(f"models use incompatible feature sets: {sorted(feature_sets)}")
    feature_set = feature_sets.pop()

    sic, gfs, static, mask_np, samples, skipped = load_data(args.sic_zarr, args.gfs_zarr, DEFAULT_SIC_HISTORY_DAYS)
    splits, unused_dates = split_samples(samples, "thesis")
    horizon_weights = make_horizon_weights("uniform")

    rows = []
    for split_name in SPLITS:
        loader = DataLoader(
            SeaIceForecastDataset(sic, gfs, static, splits[split_name], DEFAULT_SIC_HISTORY_DAYS, horizon_weights, feature_set),
            batch_size=args.batch_size,
            shuffle=False,
        )
        split_rows = collect_rows(models, loader, splits[split_name], mask_np, split_name, device)
        rows.extend(split_rows)
        print(f"{split_name}: rows={len(split_rows)}", flush=True)

    summary_rows = summarize(rows)
    candidate = "convgru_aux_edge_short_focus_30ep"
    deltas = []
    for baseline in (
        "convgru_short_focus_30ep",
        "dilated_short_focus_30ep",
        "convgru_aux_edge_open_water_penalty_30ep",
        "convgru_aux_edge_weak_month_weight25_30ep",
        "convgru_aux_edge_weak_month_weight15_30ep",
        "persistence",
    ):
        deltas.extend(paired_deltas(rows, candidate, baseline))
    ci_rows = bootstrap_deltas(deltas, args.bootstrap_iterations, args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "per_sample_metrics.csv", rows)
    write_csv(args.out_dir / "summary.csv", summary_rows)
    write_csv(args.out_dir / "paired_deltas.csv", deltas)
    write_csv(args.out_dir / "bootstrap_ci.csv", ci_rows)
    config = {
        "models": {name: str(path) for name, path in MODELS.items()},
        "promoted_candidate": candidate,
        "splits": {name: len(splits[name]) for name in SPLITS},
        "bootstrap_iterations": args.bootstrap_iterations,
        "skipped_dates": skipped,
        "unused_dates": unused_dates,
    }
    (args.out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    write_report(args.out_dir, summary_rows, ci_rows)
    print(f"summary={args.out_dir / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
