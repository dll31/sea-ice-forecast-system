from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(".")
DEFAULT_INPUT = ROOT / "data" / "reports" / "gfs_style_full_region" / "long_model_validation" / "per_sample_metrics.csv"
DEFAULT_OUT_DIR = ROOT / "data" / "reports" / "gfs_style_full_region" / "regime_selector"
PROMOTED = "convgru_aux_edge_short_focus_30ep"
PERSISTENCE = "persistence"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def is_weak_month(date: str) -> bool:
    return int(date[5:7]) in {9, 10}


def parse_rows(rows: list[dict[str, str]]) -> dict[tuple[str, str, int], dict[str, dict[str, object]]]:
    grouped: dict[tuple[str, str, int], dict[str, dict[str, object]]] = {}
    for row in rows:
        key = (row["split"], row["source_date"], int(row["horizon_days"]))
        grouped.setdefault(key, {})[row["run"]] = {
            "run": row["run"],
            "split": row["split"],
            "source_date": row["source_date"],
            "horizon_days": int(row["horizon_days"]),
            "mae": float(row["mae"]),
            "rmse": float(row["rmse"]),
            "iou_ice_15": float(row["iou_ice_15"]),
            "dice_ice_15": float(row["dice_ice_15"]),
            "n_pixels": int(row["n_pixels"]),
        }
    return grouped


def build_selector_rows(
    grouped: dict[tuple[str, str, int], dict[str, dict[str, object]]],
    default_run: str,
    weak_run: str,
    selector_name: str,
) -> list[dict[str, object]]:
    out = []
    for (_split, date, _horizon), runs in sorted(grouped.items()):
        if default_run not in runs or weak_run not in runs:
            continue
        selected_run = weak_run if is_weak_month(date) else default_run
        base = runs[selected_run]
        out.append({**base, "run": selector_name, "selected_run": selected_run})
    return out


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault((str(row["run"]), str(row["split"])), []).append(row)
    out = []
    for (run, split), group in sorted(groups.items()):
        out.append(
            {
                "run": run,
                "split": split,
                "mean_mae": float(np.mean([float(row["mae"]) for row in group])),
                "mean_rmse": float(np.mean([float(row["rmse"]) for row in group])),
                "mean_iou": float(np.nanmean([float(row["iou_ice_15"]) for row in group])),
                "mean_dice": float(np.nanmean([float(row["dice_ice_15"]) for row in group])),
                "rows": len(group),
            }
        )
    return out


def paired_deltas(rows: list[dict[str, object]], candidate: str, baseline: str) -> list[dict[str, object]]:
    by_key = {
        (str(row["run"]), str(row["split"]), str(row["source_date"]), int(row["horizon_days"])): row
        for row in rows
    }
    out = []
    for key, cand in by_key.items():
        run, split, date, horizon = key
        if run != candidate:
            continue
        base = by_key[(baseline, split, date, horizon)]
        out.append(
            {
                "candidate": candidate,
                "baseline": baseline,
                "split": split,
                "source_date": date,
                "horizon_days": horizon,
                "mae_delta": float(cand["mae"]) - float(base["mae"]),
                "rmse_delta": float(cand["rmse"]) - float(base["rmse"]),
                "iou_delta": float(cand["iou_ice_15"]) - float(base["iou_ice_15"]),
            }
        )
    return out


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator, iterations: int) -> tuple[float, float, float]:
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    means = np.empty(iterations, dtype="float64")
    for i in range(iterations):
        picked = rng.integers(0, len(values), size=len(values))
        means[i] = values[picked].mean()
    return float(values.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def bootstrap_deltas(delta_rows: list[dict[str, object]], iterations: int, seed: int) -> list[dict[str, object]]:
    rng = np.random.default_rng(seed)
    groups: dict[tuple[str, str, str], list[dict[str, object]]] = {}
    for row in delta_rows:
        groups.setdefault((str(row["candidate"]), str(row["baseline"]), str(row["split"])), []).append(row)
    out = []
    for (candidate, baseline, split), group in sorted(groups.items()):
        dates = sorted({str(row["source_date"]) for row in group})
        per_date = []
        for date in dates:
            date_rows = [row for row in group if row["source_date"] == date]
            per_date.append(
                {
                    "mae_delta": float(np.mean([float(row["mae_delta"]) for row in date_rows])),
                    "rmse_delta": float(np.mean([float(row["rmse_delta"]) for row in date_rows])),
                    "iou_delta": float(np.nanmean([float(row["iou_delta"]) for row in date_rows])),
                }
            )
        for metric in ("mae_delta", "rmse_delta", "iou_delta"):
            values = np.array([row[metric] for row in per_date], dtype="float64")
            values = values[np.isfinite(values)]
            mean, low, high = bootstrap_ci(values, rng, iterations)
            out.append(
                {
                    "candidate": candidate,
                    "baseline": baseline,
                    "split": split,
                    "metric": metric,
                    "mean": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "n_dates": len(dates),
                }
            )
    return out


def fmt(value: float) -> str:
    return "nan" if value != value else f"{value:.4f}"


def write_report(
    out_dir: Path,
    summary_rows: list[dict[str, object]],
    ci_rows: list[dict[str, object]],
    default_run: str,
    weak_run: str,
) -> None:
    lines = [
        "# Full-Region Regime Selector",
        "",
        "Rule:",
        "",
        "```text",
        f"if source month in {{September, October}}: use {weak_run}",
        f"else: use {default_run}",
        "```",
        "",
        "This is a diagnostic selector intended to test whether the weak Sep-Oct failure mode is better handled by a regime-specific run.",
        "",
        "## Summary",
        "",
        "| Run | Split | MAE | RMSE | IoU | Rows |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['run']} | {row['split']} | {fmt(float(row['mean_mae']))} | "
            f"{fmt(float(row['mean_rmse']))} | {fmt(float(row['mean_iou']))} | {row['rows']} |"
        )
    lines.extend(
        [
            "",
            "## Bootstrap Deltas",
            "",
            "Negative MAE/RMSE deltas are better; positive IoU deltas are better.",
            "",
            "| Candidate | Baseline | Split | Metric | Mean | 95% CI low | 95% CI high | Dates |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in ci_rows:
        lines.append(
            f"| {row['candidate']} | {row['baseline']} | {row['split']} | {row['metric']} | "
            f"{fmt(float(row['mean']))} | {fmt(float(row['ci95_low']))} | "
            f"{fmt(float(row['ci95_high']))} | {row['n_dates']} |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            "The selector is useful as a diagnostic fallback because it uses the stronger run in the weak Sep-Oct regime, while preserving the default neural model elsewhere.",
            "",
            "For the thesis, this should be presented carefully: it is a regime-aware selector, not a single end-to-end learned model.",
            "",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--default-run", default=PROMOTED)
    parser.add_argument("--weak-run", default=PERSISTENCE)
    parser.add_argument("--selector-name", default=None)
    parser.add_argument(
        "--baseline-run",
        action="append",
        default=[],
        help="Run to compare the selector against. Can be repeated.",
    )
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    grouped = parse_rows(read_csv(args.input))
    original_rows = [row for runs in grouped.values() for row in runs.values()]
    selector_name = args.selector_name or f"selector_sep_oct_{args.weak_run}"
    selector_rows = build_selector_rows(grouped, args.default_run, args.weak_run, selector_name)
    all_rows = original_rows + selector_rows
    summary_rows = summarize(all_rows)
    deltas = []
    baseline_runs = args.baseline_run or [args.default_run, args.weak_run, PERSISTENCE, "dilated_short_focus_30ep"]
    for baseline in baseline_runs:
        deltas.extend(paired_deltas(all_rows, selector_name, baseline))
    ci_rows = bootstrap_deltas(deltas, args.bootstrap_iterations, args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "selector_per_sample_metrics.csv", selector_rows)
    write_csv(args.out_dir / "summary.csv", summary_rows)
    write_csv(args.out_dir / "paired_deltas.csv", deltas)
    write_csv(args.out_dir / "bootstrap_ci.csv", ci_rows)
    (args.out_dir / "config.json").write_text(
        json.dumps(
            {
                "rule": f"Sep-Oct {args.weak_run}, otherwise {args.default_run}",
                "default_run": args.default_run,
                "weak_run": args.weak_run,
                "selector_name": selector_name,
                "input": str(args.input),
                "bootstrap_iterations": args.bootstrap_iterations,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    write_report(args.out_dir, summary_rows, ci_rows, args.default_run, args.weak_run)
    print(f"summary={args.out_dir / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
