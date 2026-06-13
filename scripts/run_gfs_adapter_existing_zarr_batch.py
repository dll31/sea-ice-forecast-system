from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from datetime import date, datetime, timedelta
from pathlib import Path


ROOT = Path(".")
OUT_ROOT = ROOT / "data" / "reports" / "gfs_adapter_backtest_full_test"


def parse_date(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()


def date_range(start: date, end: date) -> list[str]:
    out = []
    current = start
    while current <= end:
        out.append(current.isoformat())
        current += timedelta(days=1)
    return out


def run_step(args: list[str]) -> None:
    print(" ".join(args), flush=True)
    subprocess.run(args, cwd=ROOT, check=True)


def read_metrics(source_date: str, source_root: Path) -> list[dict[str, str]]:
    path = source_root / source_date / "metrics.csv"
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
        "# GFS Adapter Full Test Backtest",
        "",
        f"- Metrics: `{path.parent / 'batch_metrics.csv'}`",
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
    parser.add_argument("--start", default="2026-03-16")
    parser.add_argument("--end", default="2026-04-18")
    parser.add_argument("--dates", nargs="+", default=None)
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    args = parser.parse_args()

    dates = args.dates or date_range(parse_date(args.start), parse_date(args.end))
    all_rows = []
    for source_date in dates:
        run_step([sys.executable, "scripts/predict_mvp_cnn_gfs_adapter.py", "--source-date", source_date])
        run_step([sys.executable, "scripts/evaluate_gfs_adapter_against_sic.py", "--source-date", source_date])
        rows = read_metrics(source_date, ROOT / "data" / "reports" / "gfs_adapter_backtest")
        target_dir = args.out_root / source_date
        target_dir.mkdir(parents=True, exist_ok=True)
        write_csv(target_dir / "metrics.csv", rows)
        all_rows.extend(rows)

    write_csv(args.out_root / "batch_metrics.csv", all_rows)
    write_summary(all_rows, args.out_root / "summary.md")
    print(f"summary={args.out_root / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
