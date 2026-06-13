from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import xarray as xr

from train_mvp_cnn import DEFAULT_SIC_HISTORY_DAYS, HORIZONS, build_model, make_indices


ROOT = Path(".")
ZARR = ROOT / "data" / "processed" / "mvp_barents_kara.zarr"
MODEL_PATH = ROOT / "data" / "reports" / "mvp_cnn" / "model.pt"
OUT_DIR = ROOT / "data" / "reports" / "mvp_cnn" / "stratified"
ICE_THRESHOLD = 15.0


def date_string(value: np.datetime64) -> str:
    return str(value)[:10]


def month_from_date(date: str) -> int:
    return int(date[5:7])


def season_from_month(month: int) -> str:
    if month in (12, 1, 2, 3, 4):
        return "winter_growth"
    if month in (5, 6, 7):
        return "melt"
    if month in (8, 9):
        return "minimum"
    return "freeze_up"


def build_features(ds: xr.Dataset, index: int, sic_history_days: int, feature_set: str) -> torch.Tensor:
    sic = ds["SIC"].values.astype("float32")
    features = [
        np.nan_to_num(sic[index - offset] / 100.0, nan=0.0, posinf=0.0, neginf=0.0)
        for offset in reversed(range(sic_history_days))
    ]
    if feature_set == "full":
        features.extend(
            [
                np.nan_to_num(ds["U10_ERA5"].values[index].astype("float32") / 20.0, nan=0.0, posinf=0.0, neginf=0.0),
                np.nan_to_num(ds["V10_ERA5"].values[index].astype("float32") / 20.0, nan=0.0, posinf=0.0, neginf=0.0),
                np.nan_to_num((ds["T2M_ERA5"].values[index].astype("float32") - 273.15) / 30.0, nan=0.0, posinf=0.0, neginf=0.0),
                np.nan_to_num((ds["SST_ERA5"].values[index].astype("float32") - 273.15) / 10.0, nan=0.0, posinf=0.0, neginf=0.0),
            ]
        )
    return torch.from_numpy(np.stack(features).astype("float32"))[None, :, :, :]


def load_model(model_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict[str, object]]:
    model_bundle = torch.load(model_path, map_location=device)
    config = model_bundle.get("config", {})
    sic_history_days = int(config.get("sic_history_days", DEFAULT_SIC_HISTORY_DAYS))
    model = build_model(
        str(config.get("model", "residual_cnn")),
        in_channels=int(config.get("input_channels", sic_history_days + 4)),
        out_channels=len(config.get("horizons", list(HORIZONS))),
        sic_history_days=sic_history_days,
    )
    model.load_state_dict(model_bundle["model_state_dict"])
    model.to(device)
    model.eval()
    return model, config


def empty_stats() -> dict[str, float | int]:
    return {
        "abs": 0.0,
        "sq": 0.0,
        "n": 0,
        "base_abs": 0.0,
        "base_sq": 0.0,
        "intersection": 0,
        "union": 0,
        "base_intersection": 0,
        "base_union": 0,
    }


def update_stats(
    stats: dict[str, float | int],
    pred: np.ndarray,
    target: np.ndarray,
    persistence: np.ndarray,
    mask: np.ndarray,
) -> None:
    p = pred[mask]
    t = target[mask]
    base = persistence[mask]
    valid = np.isfinite(p) & np.isfinite(t) & np.isfinite(base)
    err = p[valid] - t[valid]
    base_err = base[valid] - t[valid]
    stats["abs"] += float(np.abs(err).sum())
    stats["sq"] += float((err * err).sum())
    stats["base_abs"] += float(np.abs(base_err).sum())
    stats["base_sq"] += float((base_err * base_err).sum())
    stats["n"] += int(valid.sum())

    pred_ice = p[valid] >= ICE_THRESHOLD
    target_ice = t[valid] >= ICE_THRESHOLD
    base_ice = base[valid] >= ICE_THRESHOLD
    stats["intersection"] += int(np.logical_and(pred_ice, target_ice).sum())
    stats["union"] += int(np.logical_or(pred_ice, target_ice).sum())
    stats["base_intersection"] += int(np.logical_and(base_ice, target_ice).sum())
    stats["base_union"] += int(np.logical_or(base_ice, target_ice).sum())


def finalize(group: str, horizon: int, stats: dict[str, float | int], n_samples: int) -> dict[str, float | int | str]:
    n = int(stats["n"])
    union = int(stats["union"])
    base_union = int(stats["base_union"])
    cnn_mae = float(stats["abs"]) / n
    base_mae = float(stats["base_abs"]) / n
    cnn_rmse = float(np.sqrt(float(stats["sq"]) / n))
    base_rmse = float(np.sqrt(float(stats["base_sq"]) / n))
    cnn_iou = int(stats["intersection"]) / union if union else float("nan")
    base_iou = int(stats["base_intersection"]) / base_union if base_union else float("nan")
    return {
        "group": group,
        "horizon_days": horizon,
        "n_samples": n_samples,
        "cnn_mae": cnn_mae,
        "persistence_mae": base_mae,
        "mae_delta": cnn_mae - base_mae,
        "cnn_rmse": cnn_rmse,
        "persistence_rmse": base_rmse,
        "rmse_delta": cnn_rmse - base_rmse,
        "cnn_iou_ice_15": cnn_iou,
        "persistence_iou_ice_15": base_iou,
        "iou_delta": cnn_iou - base_iou if np.isfinite(cnn_iou) and np.isfinite(base_iou) else float("nan"),
    }


def evaluate(
    split_name: str,
    model_path: Path,
) -> tuple[list[dict[str, float | int | str]], list[dict[str, float | int | str]], dict[str, object]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config = load_model(model_path, device)
    sic_history_days = int(config.get("sic_history_days", DEFAULT_SIC_HISTORY_DAYS))
    feature_set = str(config.get("feature_set", "full"))
    ds = xr.open_zarr(ZARR, consolidated=True)
    try:
        split = np.array([str(value) for value in ds["split"].values], dtype=object)
        indices = make_indices(split, split_name, sic_history_days)
        mask = ds["VALID_ICE_MASK"].values.astype(bool)
        month_stats = defaultdict(empty_stats)
        season_stats = defaultdict(empty_stats)
        month_sample_counts = defaultdict(int)
        season_sample_counts = defaultdict(int)

        with torch.no_grad():
            for index in indices:
                x = build_features(ds, index, sic_history_days, feature_set).to(device)
                pred = model(x).cpu().numpy()[0] * 100.0
                source = ds["SIC"].values[index].astype("float32")
                for h in HORIZONS:
                    target_index = index + h
                    target = ds["SIC"].values[target_index].astype("float32")
                    target_date = date_string(ds.time.values[target_index])
                    month = month_from_date(target_date)
                    season = season_from_month(month)
                    month_key = (f"{month:02d}", h)
                    season_key = (season, h)
                    update_stats(month_stats[month_key], pred[h - 1], target, source, mask)
                    update_stats(season_stats[season_key], pred[h - 1], target, source, mask)
                    month_sample_counts[month_key] += 1
                    season_sample_counts[season_key] += 1
    finally:
        ds.close()

    month_rows = [
        finalize(group, horizon, stats, month_sample_counts[(group, horizon)])
        for (group, horizon), stats in sorted(month_stats.items())
    ]
    season_rows = [
        finalize(group, horizon, stats, season_sample_counts[(group, horizon)])
        for (group, horizon), stats in sorted(season_stats.items())
    ]
    return month_rows, season_rows, config


def write_csv(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_summary(
    split_name: str,
    month_rows: list[dict[str, float | int | str]],
    season_rows: list[dict[str, float | int | str]],
    config: dict[str, object],
    out_dir: Path,
) -> None:
    worst_mae = sorted(month_rows, key=lambda row: float(row["mae_delta"]), reverse=True)[:10]
    worst_rmse = sorted(month_rows, key=lambda row: float(row["rmse_delta"]), reverse=True)[:10]
    best_rmse = sorted(month_rows, key=lambda row: float(row["rmse_delta"]))[:10]

    lines = [
        "# MVP CNN Stratified Evaluation",
        "",
        f"Split: `{split_name}`",
        f"SIC history days: `{config.get('sic_history_days', DEFAULT_SIC_HISTORY_DAYS)}`",
        f"Feature set: `{config.get('feature_set', 'full')}`",
        "",
        "Negative `MAE/RMSE delta` means the CNN is better than persistence.",
        "",
        "## Season Summary",
        "",
        "| Season | Horizon | N | MAE Delta | RMSE Delta | IoU Delta |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in season_rows:
        lines.append(
            f"| {row['group']} | +{row['horizon_days']} | {row['n_samples']} | "
            f"{row['mae_delta']:.4f} | {row['rmse_delta']:.4f} | {row['iou_delta']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Worst Month/Horizon By MAE Delta",
            "",
            "| Month | Horizon | N | MAE Delta | RMSE Delta | IoU Delta |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in worst_mae:
        lines.append(
            f"| {row['group']} | +{row['horizon_days']} | {row['n_samples']} | "
            f"{row['mae_delta']:.4f} | {row['rmse_delta']:.4f} | {row['iou_delta']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Worst Month/Horizon By RMSE Delta",
            "",
            "| Month | Horizon | N | MAE Delta | RMSE Delta | IoU Delta |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in worst_rmse:
        lines.append(
            f"| {row['group']} | +{row['horizon_days']} | {row['n_samples']} | "
            f"{row['mae_delta']:.4f} | {row['rmse_delta']:.4f} | {row['iou_delta']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Best Month/Horizon By RMSE Delta",
            "",
            "| Month | Horizon | N | MAE Delta | RMSE Delta | IoU Delta |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in best_rmse:
        lines.append(
            f"| {row['group']} | +{row['horizon_days']} | {row['n_samples']} | "
            f"{row['mae_delta']:.4f} | {row['rmse_delta']:.4f} | {row['iou_delta']:.4f} |"
        )
    lines.append("")
    (out_dir / f"summary_{split_name}.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    month_rows, season_rows, config = evaluate(args.split, args.model_path)
    write_csv(args.out_dir / f"monthly_{args.split}.csv", month_rows)
    write_csv(args.out_dir / f"seasonal_{args.split}.csv", season_rows)
    write_summary(args.split, month_rows, season_rows, config, args.out_dir)
    print(f"wrote {args.out_dir / f'summary_{args.split}.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
