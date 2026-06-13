from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path


ROOT = Path(".")
OUT_ROOT = ROOT / "data" / "reports" / "gfs_style_backtest"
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


def read_metrics_from(out_root: Path, source_date: str) -> list[dict[str, str]]:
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


def write_summary(rows: list[dict[str, str]], path: Path, out_root: Path) -> None:
    by_horizon: dict[int, list[dict[str, str]]] = {}
    for row in rows:
        by_horizon.setdefault(int(row["horizon_days"]), []).append(row)

    lines = [
        "# GFS-Style CNN Seasonal Backtest Batch",
        "",
        f"- Metrics: `{out_root / 'seasonal_batch_metrics.csv'}`",
        f"- Source dates: `{len(set(row['source_date'] for row in rows))}`",
        f"- Rows: `{len(rows)}`",
        "",
        "## Mean Skill vs Persistence",
        "",
        "| Horizon | Mean dMAE | Mean dRMSE | Mean dIoU15 | Dates beating persistence by MAE |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for horizon in sorted(by_horizon):
        group = by_horizon[horizon]
        dmae = [float(row["delta_mae_vs_persistence"]) for row in group]
        drmse = [float(row["delta_rmse_vs_persistence"]) for row in group]
        diou = [float(row["delta_iou15_vs_persistence"]) for row in group]
        wins = sum(1 for value in dmae if value < 0)
        lines.append(f"| +{horizon} | {fmt(mean(dmae))} | {fmt(mean(drmse))} | {fmt(mean(diou))} | {wins}/{len(group)} |")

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
    parser.add_argument("--dates", nargs="+", default=list(DEFAULT_DATES))
    parser.add_argument("--model-path", type=Path, default=ROOT / "data" / "reports" / "gfs_style_cnn" / "model.pt")
    parser.add_argument("--forecast-root", type=Path, default=ROOT / "data" / "reports" / "gfs_style_cnn_forecasts")
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()

    all_rows = []
    if not args.summarize_only:
        for source_date in args.dates:
            run_step(
                [
                    sys.executable,
                    "scripts/predict_gfs_style_cnn.py",
                    "--source-date",
                    source_date,
                    "--model-path",
                    str(args.model_path),
                    "--out-dir",
                    str(args.forecast_root),
                ]
            )
            run_step(
                [
                    sys.executable,
                    "scripts/evaluate_gfs_style_against_sic.py",
                    "--source-date",
                    source_date,
                    "--forecast-root",
                    str(args.forecast_root),
                    "--out-root",
                    str(args.out_root),
                ]
            )
            all_rows.extend(read_metrics_from(args.out_root, source_date))
    else:
        for source_date in args.dates:
            all_rows.extend(read_metrics_from(args.out_root, source_date))

    write_csv(args.out_root / "seasonal_batch_metrics.csv", all_rows)
    write_summary(all_rows, args.out_root / "seasonal_batch_summary.md", args.out_root)
    print(f"summary={args.out_root / 'seasonal_batch_summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
