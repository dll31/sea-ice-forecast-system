from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path


ROOT = Path(".")
OUT_ROOT = ROOT / "data" / "reports" / "gfs_adapter_backtest"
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


def read_metrics(source_date: str) -> list[dict[str, str]]:
    path = OUT_ROOT / source_date / "metrics.csv"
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


def write_summary(rows: list[dict[str, str]], path: Path) -> None:
    by_horizon: dict[int, list[dict[str, str]]] = {}
    for row in rows:
        by_horizon.setdefault(int(row["horizon_days"]), []).append(row)

    lines = [
        "# GFS Adapter Seasonal Backtest Batch",
        "",
        f"- Metrics: `{OUT_ROOT / 'seasonal_batch_metrics.csv'}`",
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
            "## Notes",
            "",
            "- Negative dMAE/dRMSE means the GFS-adapter forecast beats persistence.",
            "- Positive dIoU means the forecast improves the 15% ice-edge overlap.",
            "- Each date is processed through the one-date GFS Zarr smoke pipeline; forecast and backtest outputs persist per date.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dates", nargs="+", default=list(DEFAULT_DATES))
    parser.add_argument("--cycle", default="00", choices=["00", "06", "12", "18"])
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()

    all_rows = []
    if not args.summarize_only:
        for source_date in args.dates:
            download_args = [
                sys.executable,
                "scripts/download_gfs.py",
                "--start",
                source_date,
                "--end",
                source_date,
                "--cycle",
                args.cycle,
                "--source",
                "aws",
                "--retries",
                str(args.retries),
            ]
            if args.overwrite:
                download_args.append("--overwrite")
            run_step(download_args)
            run_step([sys.executable, "scripts/qc_gfs_download.py"])
            run_step([sys.executable, "scripts/validate_gfs_grib_reader.py"])
            run_step([sys.executable, "scripts/build_gfs_zarr.py", "--overwrite"])
            run_step([sys.executable, "scripts/qc_gfs_zarr.py"])
            run_step([sys.executable, "scripts/predict_mvp_cnn_gfs_adapter.py", "--source-date", source_date])
            run_step([sys.executable, "scripts/evaluate_gfs_adapter_against_sic.py", "--source-date", source_date])
            all_rows.extend(read_metrics(source_date))
    else:
        for source_date in args.dates:
            all_rows.extend(read_metrics(source_date))

    write_csv(OUT_ROOT / "seasonal_batch_metrics.csv", all_rows)
    write_summary(all_rows, OUT_ROOT / "seasonal_batch_summary.md")
    print(f"summary={OUT_ROOT / 'seasonal_batch_summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
