from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import xarray as xr


ROOT = Path(".")
ZARR = ROOT / "data" / "processed" / "mvp_barents_kara.zarr"
REPORT_DIR = ROOT / "data" / "reports" / "baseline_persistence"
ICE_THRESHOLD = 15.0
HORIZONS = range(1, 8)


def masked_values(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return arr[:, mask]


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    true = masked_values(y_true, mask)
    pred = masked_values(y_pred, mask)
    valid = np.isfinite(true) & np.isfinite(pred)
    err = pred[valid] - true[valid]
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err * err)))
    return mae, rmse


def ice_metrics(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    true = masked_values(y_true, mask)
    pred = masked_values(y_pred, mask)
    valid = np.isfinite(true) & np.isfinite(pred)
    true_ice = (true >= ICE_THRESHOLD) & valid
    pred_ice = (pred >= ICE_THRESHOLD) & valid
    intersection = int(np.logical_and(true_ice, pred_ice).sum())
    union = int(np.logical_or(true_ice, pred_ice).sum())
    true_count = int(true_ice.sum())
    pred_count = int(pred_ice.sum())
    iou = float(intersection / union) if union else float("nan")
    dice_den = true_count + pred_count
    dice = float(2 * intersection / dice_den) if dice_den else float("nan")
    return iou, dice


def split_pairs(split: np.ndarray, horizon: int, target_split: str) -> tuple[np.ndarray, np.ndarray]:
    indices = np.arange(len(split) - horizon)
    target_indices = indices + horizon
    keep = split[target_indices] == target_split
    return indices[keep], target_indices[keep]


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ds = xr.open_zarr(ZARR, consolidated=True)
    sic = ds["SIC"].values.astype("float32")
    split = np.array([str(value) for value in ds["split"].values], dtype=object)
    mask = ds["VALID_ICE_MASK"].values.astype(bool)

    rows = []
    for split_name in ["val", "test"]:
        for horizon in HORIZONS:
            src_idx, tgt_idx = split_pairs(split, horizon, split_name)
            y_pred = sic[src_idx]
            y_true = sic[tgt_idx]
            mae, rmse = regression_metrics(y_true, y_pred, mask)
            iou, dice = ice_metrics(y_true, y_pred, mask)
            rows.append(
                {
                    "split": split_name,
                    "horizon_days": horizon,
                    "n_samples": len(src_idx),
                    "mae": mae,
                    "rmse": rmse,
                    "iou_ice_15": iou,
                    "dice_ice_15": dice,
                }
            )
            print(
                f"{split_name} +{horizon}: n={len(src_idx)} "
                f"MAE={mae:.4f} RMSE={rmse:.4f} IoU={iou:.4f} Dice={dice:.4f}",
                flush=True,
            )

    csv_path = REPORT_DIR / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["split", "horizon_days", "n_samples", "mae", "rmse", "iou_ice_15", "dice_ice_15"],
        )
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Persistence Baseline Metrics",
        "",
        "Baseline:",
        "",
        "```text",
        "SIC_pred(t + k) = SIC(t), k = 1..7",
        "```",
        "",
        f"Ice threshold for IoU/Dice: `{ICE_THRESHOLD}%`",
        "",
        "## Metrics",
        "",
        "| Split | Horizon | N | MAE | RMSE | IoU | Dice |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['split']} | +{row['horizon_days']} | {row['n_samples']} | "
            f"{row['mae']:.4f} | {row['rmse']:.4f} | {row['iou_ice_15']:.4f} | {row['dice_ice_15']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Metrics are computed only inside `VALID_ICE_MASK`.",
            "- Samples are assigned by target date split.",
            "- This is the minimum baseline that future ML models must beat.",
            "",
        ]
    )
    (REPORT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    ds.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
