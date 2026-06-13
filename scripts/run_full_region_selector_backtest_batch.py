from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np


ROOT = Path(".")
DEFAULT_OUT_ROOT = ROOT / "data" / "reports" / "gfs_style_full_region" / "selector_forecast_backtest_batch"
DEFAULT_BACKTEST_ROOT = ROOT / "data" / "reports" / "gfs_style_full_region" / "selector_forecast_backtest"
DEFAULT_FORECAST_ROOT = ROOT / "data" / "reports" / "gfs_style_full_region" / "selector_forecasts"


def parse_date(value: str) -> date:
    return date.fromisoformat(value)


def date_range(start: str, end: str) -> list[str]:
    current = parse_date(start)
    last = parse_date(end)
    if current > last:
        raise ValueError(f"start date {start} is after end date {end}")
    out = []
    while current <= last:
        out.append(current.isoformat())
        current += timedelta(days=1)
    return out


def run_step(args: list[str]) -> None:
    print(" ".join(args), flush=True)
    subprocess.run(args, cwd=ROOT, check=True)


def forecast_path(root: Path, source_date: str) -> Path:
    return root / source_date / f"learned_selector_forecast_{source_date}.nc"


def metrics_path(root: Path, source_date: str) -> Path:
    return root / source_date / "metrics.csv"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def f(row: dict[str, object], key: str) -> float:
    return float(row[key])


def summarize(rows: list[dict[str, object]], group_keys: list[str]) -> list[dict[str, object]]:
    metric_fields = [
        "selector_mae",
        "selector_rmse",
        "selector_iou15",
        "selector_dice15",
        "persistence_mae",
        "persistence_rmse",
        "persistence_iou15",
        "persistence_dice15",
        "delta_mae_vs_persistence",
        "delta_rmse_vs_persistence",
        "delta_iou15_vs_persistence",
        "delta_dice15_vs_persistence",
    ]
    groups: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in group_keys), []).append(row)
    out = []
    for key, group in sorted(groups.items()):
        summary = {group_key: value for group_key, value in zip(group_keys, key)}
        summary["rows"] = len(group)
        summary["dates"] = len({row["source_date"] for row in group})
        for field in metric_fields:
            summary[field] = float(np.nanmean([f(row, field) for row in group]))
        out.append(summary)
    return out


def write_summary(path: Path, all_rows: list[dict[str, object]], split_rows: list[dict[str, object]]) -> None:
    lines = [
        "# Full-Region Learned Selector Batch Backtest",
        "",
        f"- Metrics rows: `{len(all_rows)}`",
        f"- Source dates: `{len({row['source_date'] for row in all_rows})}`",
        f"- Batch metrics: `{path.parent / 'batch_metrics.csv'}`",
        f"- Split summary: `{path.parent / 'summary_by_split.csv'}`",
        f"- Horizon summary: `{path.parent / 'summary_by_split_horizon.csv'}`",
        "",
        "## Summary By Split",
        "",
        "| Split | Dates | Rows | Selector MAE | Persistence MAE | dMAE | Selector RMSE | Persistence RMSE | dRMSE | Selector IoU15 | Persistence IoU15 | dIoU |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in split_rows:
        lines.append(
            f"| {row['split']} | {row['dates']} | {row['rows']} | "
            f"{row['selector_mae']:.4f} | {row['persistence_mae']:.4f} | {row['delta_mae_vs_persistence']:.4f} | "
            f"{row['selector_rmse']:.4f} | {row['persistence_rmse']:.4f} | {row['delta_rmse_vs_persistence']:.4f} | "
            f"{row['selector_iou15']:.4f} | {row['persistence_iou15']:.4f} | {row['delta_iou15_vs_persistence']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Negative dMAE/dRMSE means the learned selector beats persistence.",
            "- Positive dIoU means the learned selector improves 15% ice-edge overlap.",
            "- Forecasts are evaluated from exported NetCDF files, not from the in-memory validation loop.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--range",
        action="append",
        nargs=3,
        metavar=("SPLIT", "START", "END"),
        help="Date range to process, inclusive. Can be repeated.",
    )
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--forecast-root", type=Path, default=DEFAULT_FORECAST_ROOT)
    parser.add_argument("--backtest-root", type=Path, default=DEFAULT_BACKTEST_ROOT)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--enable-open-water-postprocess", action="store_true")
    parser.add_argument("--prediction-variable", default="sic_prediction_selector")
    parser.add_argument("--predict-script", default="scripts/predict_full_region_learned_selector.py")
    parser.add_argument("--evaluate-script", default="scripts/evaluate_full_region_selector_forecast.py")
    args = parser.parse_args()

    ranges = args.range or [
        ("test_weak_sep_oct", "2025-09-01", "2025-10-31"),
        ("test_winter_mar_apr", "2026-03-16", "2026-04-18"),
    ]

    all_rows: list[dict[str, object]] = []
    failures = []
    for split, start, end in ranges:
        for source_date in date_range(start, end):
            try:
                forecast = forecast_path(args.forecast_root, source_date)
                metrics = metrics_path(args.backtest_root, source_date)
                if not (args.skip_existing and forecast.exists()):
                    predict_cmd = [
                        sys.executable,
                        args.predict_script,
                        "--source-date",
                        source_date,
                        "--out-dir",
                        str(args.forecast_root),
                        "--no-png",
                    ]
                    if args.enable_open_water_postprocess:
                        predict_cmd.append("--enable-open-water-postprocess")
                    run_step(predict_cmd)
                if not (args.skip_existing and metrics.exists()):
                    run_step(
                        [
                            sys.executable,
                            args.evaluate_script,
                            "--source-date",
                            source_date,
                            "--forecast-root",
                            str(args.forecast_root),
                            "--out-root",
                            str(args.backtest_root),
                            "--prediction-variable",
                            args.prediction_variable,
                        ]
                    )
                for row in read_csv(metrics):
                    row = dict(row)
                    row["split"] = split
                    all_rows.append(row)
            except Exception as exc:
                message = f"{split} {source_date}: {exc}"
                print(f"FAILED {message}", flush=True)
                failures.append(message)

    if not all_rows:
        raise RuntimeError("no metric rows collected")

    split_rows = summarize(all_rows, ["split"])
    split_horizon_rows = summarize(all_rows, ["split", "horizon_days"])
    selected_rows = summarize(all_rows, ["split", "selected_run"])

    args.out_root.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_root / "batch_metrics.csv", all_rows)
    write_csv(args.out_root / "summary_by_split.csv", split_rows)
    write_csv(args.out_root / "summary_by_split_horizon.csv", split_horizon_rows)
    write_csv(args.out_root / "summary_by_split_selected_run.csv", selected_rows)
    if failures:
        (args.out_root / "failures.txt").write_text("\n".join(failures) + "\n", encoding="utf-8")
    write_summary(args.out_root / "summary.md", all_rows, split_rows)

    print(f"rows={len(all_rows)} failures={len(failures)}", flush=True)
    print(f"summary={args.out_root / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
