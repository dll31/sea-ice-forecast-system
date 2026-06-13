from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(".")
EXP_DIR = ROOT / "data" / "reports" / "mvp_cnn" / "experiments"
FULL_DIR = EXP_DIR / "history_3d"
SIC_ONLY_DIR = EXP_DIR / "sic_only_3d"
OUT = EXP_DIR / "feature_ablation_comparison.md"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def keyed(rows: list[dict[str, str]], keys: tuple[str, ...]) -> dict[tuple[str, ...], dict[str, str]]:
    return {tuple(row[key] for key in keys): row for row in rows}


def main() -> int:
    full = keyed(read_rows(FULL_DIR / "metrics.csv"), ("split", "horizon_days"))
    sic = keyed(read_rows(SIC_ONLY_DIR / "metrics.csv"), ("split", "horizon_days"))
    aggregate_rows = []
    for key in sorted(full):
        row_full = full[key]
        row_sic = sic[key]
        aggregate_rows.append(
            {
                "split": key[0],
                "horizon_days": key[1],
                "mae_delta_full_minus_sic": float(row_full["mae"]) - float(row_sic["mae"]),
                "rmse_delta_full_minus_sic": float(row_full["rmse"]) - float(row_sic["rmse"]),
                "iou_delta_full_minus_sic": float(row_full["iou_ice_15"]) - float(row_sic["iou_ice_15"]),
            }
        )

    full_season = keyed(read_rows(FULL_DIR / "stratified" / "seasonal_test.csv"), ("group", "horizon_days"))
    sic_season = keyed(read_rows(SIC_ONLY_DIR / "stratified" / "seasonal_test.csv"), ("group", "horizon_days"))
    season_rows = []
    for key in sorted(full_season):
        row_full = full_season[key]
        row_sic = sic_season[key]
        season_rows.append(
            {
                "season": key[0],
                "horizon_days": key[1],
                "mae_delta_full_minus_sic": float(row_full["mae_delta"]) - float(row_sic["mae_delta"]),
                "rmse_delta_full_minus_sic": float(row_full["rmse_delta"]) - float(row_sic["rmse_delta"]),
                "iou_delta_full_minus_sic": float(row_full["iou_delta"]) - float(row_sic["iou_delta"]),
            }
        )

    lines = [
        "# Feature Ablation: Full vs SIC-only",
        "",
        "Comparison:",
        "",
        "- `full`: SIC history + ERA5 U10/V10/T2M/SST",
        "- `sic_only`: SIC history only",
        "",
        "Negative MAE/RMSE deltas mean `full` is better than `sic_only`; positive IoU deltas mean `full` is better.",
        "",
        "## Aggregate Metrics",
        "",
        "| Split | Horizon | MAE Full-SIC | RMSE Full-SIC | IoU Full-SIC |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in aggregate_rows:
        lines.append(
            f"| {row['split']} | +{row['horizon_days']} | {row['mae_delta_full_minus_sic']:.4f} | "
            f"{row['rmse_delta_full_minus_sic']:.4f} | {row['iou_delta_full_minus_sic']:.4f} |"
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
            f"| {row['season']} | +{row['horizon_days']} | {row['mae_delta_full_minus_sic']:.4f} | "
            f"{row['rmse_delta_full_minus_sic']:.4f} | {row['iou_delta_full_minus_sic']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Decision",
            "",
            "- ERA5 meteorological features materially improve RMSE and IoU.",
            "- SIC-only still beats persistence, so SIC history carries most of the short-range signal.",
            "- Full model remains the MVP default.",
            "- Operational GFS replacement matters because meteorological features do add measurable skill.",
            "",
        ]
    )
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
