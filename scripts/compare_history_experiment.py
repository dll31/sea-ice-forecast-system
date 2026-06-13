from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(".")
EXP_DIR = ROOT / "data" / "reports" / "mvp_cnn" / "experiments"
OUT = EXP_DIR / "history_comparison.md"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def by_key(rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, str]]:
    return {(row["split"], row["horizon_days"]): row for row in rows}


def read_season_rows(exp: str, split: str) -> list[dict[str, str]]:
    return read_rows(EXP_DIR / exp / "stratified" / f"seasonal_{split}.csv")


def main() -> int:
    metrics_3d = by_key(read_rows(EXP_DIR / "history_3d" / "metrics.csv"))
    metrics_7d = by_key(read_rows(EXP_DIR / "history_7d" / "metrics.csv"))
    comparison_rows = []
    for key in sorted(metrics_3d):
        row3 = metrics_3d[key]
        row7 = metrics_7d[key]
        comparison_rows.append(
            {
                "split": key[0],
                "horizon_days": key[1],
                "mae_delta_7d_minus_3d": float(row7["mae"]) - float(row3["mae"]),
                "rmse_delta_7d_minus_3d": float(row7["rmse"]) - float(row3["rmse"]),
                "iou_delta_7d_minus_3d": float(row7["iou_ice_15"]) - float(row3["iou_ice_15"]),
            }
        )

    season_3d = {(row["group"], row["horizon_days"]): row for row in read_season_rows("history_3d", "test")}
    season_7d = {(row["group"], row["horizon_days"]): row for row in read_season_rows("history_7d", "test")}
    season_rows = []
    for key in sorted(season_3d):
        row3 = season_3d[key]
        row7 = season_7d[key]
        season_rows.append(
            {
                "season": key[0],
                "horizon_days": key[1],
                "mae_delta_7d_minus_3d": float(row7["mae_delta"]) - float(row3["mae_delta"]),
                "rmse_delta_7d_minus_3d": float(row7["rmse_delta"]) - float(row3["rmse_delta"]),
                "iou_delta_7d_minus_3d": float(row7["iou_delta"]) - float(row3["iou_delta"]),
            }
        )

    lines = [
        "# SIC History Length Experiment",
        "",
        "Comparison: `3d history` vs `7d history`.",
        "",
        "Negative MAE/RMSE deltas mean `7d` is better than `3d`; positive IoU deltas mean `7d` is better.",
        "",
        "## Aggregate Metrics",
        "",
        "| Split | Horizon | MAE 7d-3d | RMSE 7d-3d | IoU 7d-3d |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in comparison_rows:
        lines.append(
            f"| {row['split']} | +{row['horizon_days']} | {row['mae_delta_7d_minus_3d']:.4f} | "
            f"{row['rmse_delta_7d_minus_3d']:.4f} | {row['iou_delta_7d_minus_3d']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Test Season Metrics",
            "",
            "| Season | Horizon | MAE Delta 7d-3d | RMSE Delta 7d-3d | IoU Delta 7d-3d |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in season_rows:
        lines.append(
            f"| {row['season']} | +{row['horizon_days']} | {row['mae_delta_7d_minus_3d']:.4f} | "
            f"{row['rmse_delta_7d_minus_3d']:.4f} | {row['iou_delta_7d_minus_3d']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Decision",
            "",
            "- `7d history` improves test MAE on longer horizons.",
            "- `3d history` remains better on test RMSE and IoU for most horizons.",
            "- Current MVP default should stay `3d history` unless MAE is prioritized over RMSE/ice-edge quality.",
            "- Next useful experiment is not just longer history, but temporal handling: history encoder or per-day feature channels with a slightly stronger residual U-Net.",
            "",
        ]
    )
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
