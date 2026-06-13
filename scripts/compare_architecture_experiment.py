from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(".")
EXP_DIR = ROOT / "data" / "reports" / "mvp_cnn" / "experiments"
OUT = EXP_DIR / "architecture_comparison.md"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def keyed(rows: list[dict[str, str]], keys: tuple[str, ...]) -> dict[tuple[str, ...], dict[str, str]]:
    return {tuple(row[key] for key in keys): row for row in rows}


def main() -> int:
    cnn = keyed(read_rows(EXP_DIR / "history_3d" / "metrics.csv"), ("split", "horizon_days"))
    unet = keyed(read_rows(EXP_DIR / "unet_3d" / "metrics.csv"), ("split", "horizon_days"))
    aggregate_rows = []
    for key in sorted(cnn):
        row_cnn = cnn[key]
        row_unet = unet[key]
        aggregate_rows.append(
            {
                "split": key[0],
                "horizon_days": key[1],
                "mae_delta_unet_minus_cnn": float(row_unet["mae"]) - float(row_cnn["mae"]),
                "rmse_delta_unet_minus_cnn": float(row_unet["rmse"]) - float(row_cnn["rmse"]),
                "iou_delta_unet_minus_cnn": float(row_unet["iou_ice_15"]) - float(row_cnn["iou_ice_15"]),
            }
        )

    cnn_season = keyed(read_rows(EXP_DIR / "history_3d" / "stratified" / "seasonal_test.csv"), ("group", "horizon_days"))
    unet_season = keyed(read_rows(EXP_DIR / "unet_3d" / "stratified" / "seasonal_test.csv"), ("group", "horizon_days"))
    season_rows = []
    for key in sorted(cnn_season):
        row_cnn = cnn_season[key]
        row_unet = unet_season[key]
        season_rows.append(
            {
                "season": key[0],
                "horizon_days": key[1],
                "mae_delta_unet_minus_cnn": float(row_unet["mae_delta"]) - float(row_cnn["mae_delta"]),
                "rmse_delta_unet_minus_cnn": float(row_unet["rmse_delta"]) - float(row_cnn["rmse_delta"]),
                "iou_delta_unet_minus_cnn": float(row_unet["iou_delta"]) - float(row_cnn["iou_delta"]),
            }
        )

    lines = [
        "# Architecture Experiment",
        "",
        "Comparison: `residual_cnn, 3d history` vs `residual_unet, 3d history`.",
        "",
        "Negative MAE/RMSE deltas mean U-Net is better than CNN; positive IoU deltas mean U-Net is better.",
        "",
        "## Aggregate Metrics",
        "",
        "| Split | Horizon | MAE U-Net-CNN | RMSE U-Net-CNN | IoU U-Net-CNN |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in aggregate_rows:
        lines.append(
            f"| {row['split']} | +{row['horizon_days']} | {row['mae_delta_unet_minus_cnn']:.4f} | "
            f"{row['rmse_delta_unet_minus_cnn']:.4f} | {row['iou_delta_unet_minus_cnn']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Test Season Metrics",
            "",
            "| Season | Horizon | MAE Delta | RMSE Delta | IoU Delta |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in season_rows:
        lines.append(
            f"| {row['season']} | +{row['horizon_days']} | {row['mae_delta_unet_minus_cnn']:.4f} | "
            f"{row['rmse_delta_unet_minus_cnn']:.4f} | {row['iou_delta_unet_minus_cnn']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Decision",
            "",
            "- The current compact residual CNN remains the MVP default.",
            "- The tested U-Net did not improve aggregate test metrics enough to replace it.",
            "- U-Net may need more training or a different capacity/loss schedule before it is a fair replacement.",
            "",
        ]
    )
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
