from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path


ROOT = Path(".")
DEFAULT_DATES = (
    "2025-09-15",
    "2025-10-15",
    "2025-11-15",
    "2025-12-15",
    "2026-01-15",
    "2026-02-15",
    "2026-03-15",
    "2026-04-15",
)


def run_step(args: list[str]) -> None:
    print(" ".join(args), flush=True)
    subprocess.run(args, cwd=ROOT, check=True)


def read_metrics(out_root: Path, source_date: str) -> list[dict[str, str]]:
    path = out_root / source_date / "metrics.csv"
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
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


def write_summary(rows: list[dict[str, str]], path: Path, mode: str, primary_weight: float | None = None) -> None:
    by_horizon: dict[int, list[dict[str, str]]] = {}
    for row in rows:
        by_horizon.setdefault(int(row["horizon_days"]), []).append(row)

    lines = [
        "# GFS-Style Ensemble Backtest",
        "",
        f"- Mode: `{mode}`",
        *( [f"- Primary weight: `{primary_weight}`"] if primary_weight is not None else [] ),
        f"- Metrics: `{path.parent / 'seasonal_batch_metrics.csv'}`",
        f"- Source dates: `{len(set(row['source_date'] for row in rows))}`",
        f"- Rows: `{len(rows)}`",
        "",
        "## Mean Skill vs Persistence",
        "",
        "| Horizon | Mean dMAE | Mean dRMSE | Mean dIoU15 | MAE wins |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for horizon in sorted(by_horizon):
        group = by_horizon[horizon]
        dmae = [float(row["delta_mae_vs_persistence"]) for row in group]
        drmse = [float(row["delta_rmse_vs_persistence"]) for row in group]
        diou = [float(row["delta_iou15_vs_persistence"]) for row in group]
        lines.append(f"| +{horizon} | {fmt(mean(dmae))} | {fmt(mean(drmse))} | {fmt(mean(diou))} | {sum(1 for value in dmae if value < 0)}/{len(group)} |")

    all_dmae = [float(row["delta_mae_vs_persistence"]) for row in rows]
    all_drmse = [float(row["delta_rmse_vs_persistence"]) for row in rows]
    all_diou = [float(row["delta_iou15_vs_persistence"]) for row in rows]
    lines.extend(
        [
            "",
            "## Overall",
            "",
            f"- Mean dMAE vs persistence: `{fmt(mean(all_dmae))}`",
            f"- Mean dRMSE vs persistence: `{fmt(mean(all_drmse))}`",
            f"- Mean dIoU15 vs persistence: `{fmt(mean(all_diou))}`",
            f"- MAE wins: `{sum(1 for value in all_dmae if value < 0)}/{len(all_dmae)}`",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["mean", "dilated_06", "unet_06", "horizon_selector", "h12_unet", "weighted"], required=True)
    parser.add_argument("--primary-weight", type=float, default=None)
    parser.add_argument("--dates", nargs="+", default=list(DEFAULT_DATES))
    parser.add_argument("--primary-root", type=Path, default=ROOT / "data" / "reports" / "gfs_style_cnn_experiments" / "dilated_short_focus_delta035_60ep" / "forecasts")
    parser.add_argument("--secondary-root", type=Path, default=ROOT / "data" / "reports" / "gfs_style_cnn_experiments" / "unet_front_loaded_delta035_60ep" / "forecasts")
    parser.add_argument("--forecast-root", type=Path, default=None)
    parser.add_argument("--out-root", type=Path, default=None)
    args = parser.parse_args()

    forecast_root = args.forecast_root or ROOT / "data" / "reports" / "gfs_style_ensemble_experiments" / args.mode / "forecasts"
    out_root = args.out_root or ROOT / "data" / "reports" / "gfs_style_ensemble_experiments" / args.mode / "backtest"

    all_rows = []
    for source_date in args.dates:
        run_step(
            [
                sys.executable,
                "scripts/build_gfs_style_ensemble.py",
                "--source-date",
                source_date,
                "--primary-root",
                str(args.primary_root),
                "--secondary-root",
                str(args.secondary_root),
                "--out-root",
                str(forecast_root),
                "--mode",
                args.mode,
                *(["--primary-weight", str(args.primary_weight)] if args.primary_weight is not None else []),
            ]
        )
        run_step(
            [
                sys.executable,
                "scripts/evaluate_gfs_style_against_sic.py",
                "--source-date",
                source_date,
                "--forecast-root",
                str(forecast_root),
                "--out-root",
                str(out_root),
            ]
        )
        all_rows.extend(read_metrics(out_root, source_date))

    write_csv(out_root / "seasonal_batch_metrics.csv", all_rows)
    write_summary(all_rows, out_root / "seasonal_batch_summary.md", args.mode, args.primary_weight)
    print(f"summary={out_root / 'seasonal_batch_summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
