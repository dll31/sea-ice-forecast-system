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
from train_mvp_cnn import DEFAULT_SIC_HISTORY_DAYS, HORIZONS, ICE_THRESHOLD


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
DEFAULT_OUT_DIR = ROOT / "data" / "reports" / "gfs_style_expanded_thesis" / "selector_uncertainty"


def is_weak_month(date: str) -> bool:
    return int(date[5:7]) in {9, 10}


def zone_name(target: np.ndarray) -> np.ndarray:
    out = np.full(target.shape, "open_water_target_lt15", dtype=object)
    out[(target >= 15.0) & (target < 80.0)] = "ice_edge_target_15_80"
    out[target >= 80.0] = "consolidated_ice_target_ge80"
    return out


def risk_bucket(score: np.ndarray) -> np.ndarray:
    out = np.full(score.shape, "low", dtype=object)
    out[score >= 0.33] = "medium"
    out[score >= 0.66] = "high"
    return out


def uncertainty_score(selector_pred: np.ndarray, other_pred: np.ndarray, horizon_idx: int) -> np.ndarray:
    disagreement = np.abs(selector_pred - other_pred) / 35.0
    threshold_proximity = np.maximum(0.0, 1.0 - np.abs(selector_pred - ICE_THRESHOLD) / 20.0)
    horizon_term = np.full(selector_pred.shape, horizon_idx / 6.0, dtype="float32")
    score = 0.55 * disagreement + 0.30 * threshold_proximity + 0.15 * horizon_term
    return np.clip(score, 0.0, 1.0).astype("float32")


@torch.no_grad()
def collect_rows(
    winter_model: torch.nn.Module,
    weak_model: torch.nn.Module,
    loader: DataLoader,
    samples: list[dict[str, object]],
    mask: np.ndarray,
    device: torch.device,
    sample_pixels: int,
    rng: np.random.Generator,
) -> list[dict[str, object]]:
    rows = []
    yy_all, xx_all = np.where(mask)
    offset = 0
    for x, y, _weights in loader:
        batch_samples = samples[offset : offset + len(x)]
        offset += len(x)
        x_device = x.to(device)
        winter_pred = winter_model(x_device).cpu().numpy() * 100.0
        weak_pred = weak_model(x_device).cpu().numpy() * 100.0
        true = y.numpy() * 100.0
        for i, sample in enumerate(batch_samples):
            source_date = str(sample["date"])
            selector_is_weak = is_weak_month(source_date)
            selected = weak_pred[i] if selector_is_weak else winter_pred[i]
            other = winter_pred[i] if selector_is_weak else weak_pred[i]
            model_name = "weak_model" if selector_is_weak else "winter_model"
            for h_idx, horizon in enumerate(HORIZONS):
                score = uncertainty_score(selected[h_idx], other[h_idx], h_idx)
                bucket = risk_bucket(score)
                err = np.abs(selected[h_idx] - true[i, h_idx])
                zones = zone_name(true[i, h_idx])
                finite = mask & np.isfinite(err) & np.isfinite(score)
                yy = yy_all
                xx = xx_all
                if sample_pixels > 0 and len(yy) > sample_pixels:
                    picked = rng.choice(len(yy), size=sample_pixels, replace=False)
                    yy = yy[picked]
                    xx = xx[picked]
                keep = finite[yy, xx]
                yy = yy[keep]
                xx = xx[keep]
                for b in ("low", "medium", "high"):
                    bmask = bucket[yy, xx] == b
                    if not np.any(bmask):
                        continue
                    values = err[yy[bmask], xx[bmask]]
                    scores = score[yy[bmask], xx[bmask]]
                    rows.append(
                        {
                            "source_date": source_date,
                            "split_model": model_name,
                            "horizon_days": int(horizon),
                            "risk_bucket": b,
                            "zone": "all",
                            "cells": int(len(values)),
                            "mean_abs_error": float(values.mean()),
                            "p90_abs_error": float(np.quantile(values, 0.90)),
                            "mean_uncertainty": float(scores.mean()),
                            "high_error_rate_gt5": float((values > 5.0).mean()),
                            "high_error_rate_gt10": float((values > 10.0).mean()),
                        }
                    )
                for zone in ("open_water_target_lt15", "ice_edge_target_15_80", "consolidated_ice_target_ge80"):
                    zmask = zones[yy, xx] == zone
                    if not np.any(zmask):
                        continue
                    for b in ("low", "medium", "high"):
                        both = zmask & (bucket[yy, xx] == b)
                        if not np.any(both):
                            continue
                        values = err[yy[both], xx[both]]
                        scores = score[yy[both], xx[both]]
                        rows.append(
                            {
                                "source_date": source_date,
                                "split_model": model_name,
                                "horizon_days": int(horizon),
                                "risk_bucket": b,
                                "zone": zone,
                                "cells": int(len(values)),
                                "mean_abs_error": float(values.mean()),
                                "p90_abs_error": float(np.quantile(values, 0.90)),
                                "mean_uncertainty": float(scores.mean()),
                                "high_error_rate_gt5": float((values > 5.0).mean()),
                                "high_error_rate_gt10": float((values > 10.0).mean()),
                            }
                        )
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def weighted_mean(rows: list[dict[str, object]], key: str) -> float:
    total = sum(int(row["cells"]) for row in rows)
    return sum(float(row[key]) * int(row["cells"]) for row in rows) / total if total else float("nan")


def summarize(rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    grouped: dict[tuple[str, str, str], list[dict[str, object]]] = {}
    horizon_grouped: dict[tuple[str, int, str], list[dict[str, object]]] = {}
    for row in rows:
        split = str(row.get("split", "unknown"))
        key = (split, str(row["risk_bucket"]), str(row["zone"]))
        grouped.setdefault(key, []).append(row)
        hkey = (split, int(row["horizon_days"]), str(row["risk_bucket"]))
        if row["zone"] == "all":
            horizon_grouped.setdefault(hkey, []).append(row)

    summary_rows = []
    for (split, bucket, zone), group in sorted(grouped.items()):
        cells = sum(int(row["cells"]) for row in group)
        summary_rows.append(
            {
                "split_group": split,
                "risk_bucket": bucket,
                "zone": zone,
                "cells": cells,
                "mean_abs_error": weighted_mean(group, "mean_abs_error"),
                "p90_abs_error": weighted_mean(group, "p90_abs_error"),
                "mean_uncertainty": weighted_mean(group, "mean_uncertainty"),
                "high_error_rate_gt5": weighted_mean(group, "high_error_rate_gt5"),
                "high_error_rate_gt10": weighted_mean(group, "high_error_rate_gt10"),
            }
        )

    horizon_rows = []
    for (split, horizon, bucket), group in sorted(horizon_grouped.items()):
        cells = sum(int(row["cells"]) for row in group)
        horizon_rows.append(
            {
                "split_group": split,
                "horizon_days": horizon,
                "risk_bucket": bucket,
                "cells": cells,
                "mean_abs_error": weighted_mean(group, "mean_abs_error"),
                "p90_abs_error": weighted_mean(group, "p90_abs_error"),
                "mean_uncertainty": weighted_mean(group, "mean_uncertainty"),
                "high_error_rate_gt5": weighted_mean(group, "high_error_rate_gt5"),
                "high_error_rate_gt10": weighted_mean(group, "high_error_rate_gt10"),
            }
        )
    return summary_rows, horizon_rows


def fmt(value: float) -> str:
    return "nan" if value != value else f"{value:.4f}"


def write_summary(out_dir: Path, summary_rows: list[dict[str, object]], horizon_rows: list[dict[str, object]], config: dict[str, object]) -> None:
    all_rows = [row for row in summary_rows if row["zone"] == "all"]
    lines = [
        "# Selector Uncertainty Diagnostics",
        "",
        "- Uncertainty is a diagnostic layer; it does not change the SIC forecast.",
        "- Score combines model disagreement, proximity to 15% ice threshold, and forecast horizon.",
        f"- Raw rows: `{out_dir / 'uncertainty_rows.csv'}`",
        f"- Summary: `{out_dir / 'uncertainty_summary.csv'}`",
        f"- Horizon summary: `{out_dir / 'uncertainty_horizon_summary.csv'}`",
        "",
        "## Risk Buckets",
        "",
        "| Split group | Bucket | Cells | Mean error | P90 error | Mean uncertainty | Error >5 | Error >10 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in all_rows:
        lines.append(
            f"| {row['split_group']} | {row['risk_bucket']} | {row['cells']} | "
            f"{fmt(float(row['mean_abs_error']))} | {fmt(float(row['p90_abs_error']))} | "
            f"{fmt(float(row['mean_uncertainty']))} | {fmt(float(row['high_error_rate_gt5']))} | "
            f"{fmt(float(row['high_error_rate_gt10']))} |"
        )

    lines.extend(
        [
            "",
            "## Zone-Aware High Risk",
            "",
            "| Split group | Zone | Bucket | Cells | Mean error | P90 error |",
            "| --- | --- | --- | ---: | ---: | ---: |",
        ]
    )
    for row in summary_rows:
        if row["zone"] == "all" or row["risk_bucket"] != "high":
            continue
        lines.append(
            f"| {row['split_group']} | {row['zone']} | {row['risk_bucket']} | {row['cells']} | "
            f"{fmt(float(row['mean_abs_error']))} | {fmt(float(row['p90_abs_error']))} |"
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- A useful uncertainty proxy should show monotonic or near-monotonic growth of observed error from low to high buckets.",
            "- High-risk cells are expected near the ice edge and on longer horizons.",
            "- This diagnostic can be shown in the thesis as forecast confidence without modifying the promoted forecast model.",
            "",
            "## Config",
            "",
            "```json",
            json.dumps(config, indent=2),
            "```",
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
    parser.add_argument("--sample-pixels", type=int, default=2000)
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
    rows = []
    for split_name in ("val", "test_weak_sep_oct", "test_winter_mar_apr"):
        loader = DataLoader(
            SeaIceForecastDataset(sic, gfs, static, splits[split_name], DEFAULT_SIC_HISTORY_DAYS, horizon_weights, feature_set),
            batch_size=args.batch_size,
            shuffle=False,
        )
        split_rows = collect_rows(
            winter_model, weak_model, loader, splits[split_name], mask_np, device, args.sample_pixels, rng
        )
        for row in split_rows:
            row["split"] = split_name
        rows.extend(split_rows)
        print(f"{split_name}: rows={len(split_rows)}", flush=True)

    summary_rows, horizon_rows = summarize(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "uncertainty_rows.csv", rows)
    write_csv(args.out_dir / "uncertainty_summary.csv", summary_rows)
    write_csv(args.out_dir / "uncertainty_horizon_summary.csv", horizon_rows)
    config = {
        "winter_model_path": str(args.winter_model_path),
        "weak_model_path": str(args.weak_model_path),
        "sic_zarr": str(args.sic_zarr),
        "gfs_zarr": str(args.gfs_zarr),
        "sample_pixels_per_sample_horizon": args.sample_pixels,
        "score": "0.55*abs(selector-other)/35 + 0.30*proximity_to_15pct + 0.15*horizon_norm",
        "risk_buckets": "low <0.33, medium 0.33..0.66, high >=0.66",
        "sample_counts": {name: len(split_rows) for name, split_rows in splits.items()},
        "skipped_dates": skipped,
        "unused_dates": unused_dates,
    }
    (args.out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    write_summary(args.out_dir, summary_rows, horizon_rows, config)
    print(f"summary={args.out_dir / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
