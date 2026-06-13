from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from train_mvp_cnn import HORIZONS


ROOT = Path(".")
DEFAULT_REPORT_ROOT = ROOT / "data" / "reports" / "gfs_style_expanded_thesis"
DEFAULT_OUT_DIR = DEFAULT_REPORT_ROOT / "lead_time_selector"

MODEL_RUNS = {
    "winter_convgru": "horizon_conv_gru_short_focus_delta035_60ep",
    "weak_dilated": "dilated_short_focus_delta035_60ep",
    "open_water_penalty": "dilated_open_water_penalty010_delta035_60ep",
}
SPLITS = ("val", "test_weak_sep_oct", "test_winter_mar_apr")
METRICS = ("mae", "rmse", "iou")


def read_rows(path: Path) -> list[dict[str, object]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def metric_key(metric: str) -> str:
    if metric == "mae":
        return "cnn_mae"
    if metric == "rmse":
        return "cnn_rmse"
    if metric == "iou":
        return "cnn_iou_ice_15"
    raise ValueError(metric)


def delta_key(metric: str) -> str:
    if metric == "mae":
        return "mae_delta"
    if metric == "rmse":
        return "rmse_delta"
    if metric == "iou":
        return "iou_delta"
    raise ValueError(metric)


def better(metric: str, value: float, best: float) -> bool:
    if metric in {"mae", "rmse"}:
        return value < best
    return value > best


def load_model_metrics(report_root: Path) -> dict[str, dict[tuple[str, int], dict[str, float]]]:
    data: dict[str, dict[tuple[str, int], dict[str, float]]] = {}
    for model_id, run_dir in MODEL_RUNS.items():
        rows = read_rows(report_root / run_dir / "comparison_vs_persistence.csv")
        data[model_id] = {}
        for row in rows:
            split = str(row["split"])
            horizon = int(row["horizon_days"])
            data[model_id][(split, horizon)] = {
                "mae": float(row["cnn_mae"]),
                "rmse": float(row["cnn_rmse"]),
                "iou": float(row["cnn_iou_ice_15"]),
                "persistence_mae": float(row["persistence_mae"]),
                "persistence_rmse": float(row["persistence_rmse"]),
                "persistence_iou": float(row["persistence_iou_ice_15"]),
                "mae_delta": float(row["mae_delta"]),
                "rmse_delta": float(row["rmse_delta"]),
                "iou_delta": float(row["iou_delta"]),
            }
    return data


def best_model_for(data: dict[str, dict[tuple[str, int], dict[str, float]]], split: str, horizon: int, metric: str) -> str:
    key = metric
    best_id = ""
    best_value = float("inf") if metric in {"mae", "rmse"} else -float("inf")
    for model_id, rows in data.items():
        value = rows[(split, horizon)][key]
        if not best_id or better(metric, value, best_value):
            best_id = model_id
            best_value = value
    return best_id


def build_rules(data: dict[str, dict[tuple[str, int], dict[str, float]]]) -> dict[str, dict[str, dict[int, str]]]:
    rules: dict[str, dict[str, dict[int, str]]] = {}

    rules["month_only_current"] = {
        "default": {h: "winter_convgru" for h in HORIZONS},
        "weak_month": {h: "weak_dilated" for h in HORIZONS},
    }

    for metric in METRICS:
        # Deployable: tune only the non-weak/default horizons on validation.
        # The weak-month branch stays at the already selected weak-regime model,
        # because Sep-Oct is a holdout diagnostic and should not be used to tune an operational rule.
        rules[f"val_{metric}_default_horizon"] = {
            "default": {h: best_model_for(data, "val", h, metric) for h in HORIZONS},
            "weak_month": {h: "weak_dilated" for h in HORIZONS},
        }

        # Diagnostic upper bound: best model per split/horizon.
        rules[f"oracle_split_{metric}_horizon"] = {
            split: {h: best_model_for(data, split, h, metric) for h in HORIZONS}
            for split in SPLITS
        }

    return rules


def model_for_rule(rule_name: str, rule: dict[str, dict[int, str]], split: str, horizon: int) -> str:
    if rule_name.startswith("oracle_split_"):
        return rule[split][horizon]
    if split == "test_weak_sep_oct":
        return rule["weak_month"][horizon]
    return rule["default"][horizon]


def evaluate_rules(
    data: dict[str, dict[tuple[str, int], dict[str, float]]],
    rules: dict[str, dict[str, dict[int, str]]],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    rows = []
    summary = []
    rule_rows = []
    for rule_name, rule in rules.items():
        for branch, mapping in rule.items():
            for horizon, model_id in mapping.items():
                rule_rows.append({"rule": rule_name, "branch": branch, "horizon_days": horizon, "model": model_id})

        for split in SPLITS:
            split_rows = []
            for horizon in HORIZONS:
                model_id = model_for_rule(rule_name, rule, split, horizon)
                metrics = data[model_id][(split, horizon)]
                row = {
                    "rule": rule_name,
                    "split": split,
                    "horizon_days": horizon,
                    "selected_model": model_id,
                    "mae": metrics["mae"],
                    "rmse": metrics["rmse"],
                    "iou_ice_15": metrics["iou"],
                    "mae_delta": metrics["mae_delta"],
                    "rmse_delta": metrics["rmse_delta"],
                    "iou_delta": metrics["iou_delta"],
                }
                rows.append(row)
                split_rows.append(row)
            summary.append(
                {
                    "rule": rule_name,
                    "split": split,
                    "mean_mae": float(np.mean([float(row["mae"]) for row in split_rows])),
                    "mean_rmse": float(np.mean([float(row["rmse"]) for row in split_rows])),
                    "mean_iou": float(np.mean([float(row["iou_ice_15"]) for row in split_rows])),
                    "mean_dMAE_vs_persistence": float(np.mean([float(row["mae_delta"]) for row in split_rows])),
                    "mean_dRMSE_vs_persistence": float(np.mean([float(row["rmse_delta"]) for row in split_rows])),
                    "mean_dIoU_vs_persistence": float(np.mean([float(row["iou_delta"]) for row in split_rows])),
                }
            )
    return rows, summary, rule_rows


def fmt(value: float) -> str:
    return f"{value:.4f}"


def write_summary(out_dir: Path, summary_rows: list[dict[str, object]], rule_rows: list[dict[str, object]]) -> None:
    current = [row for row in summary_rows if row["rule"] == "month_only_current"]
    deployable = [
        row
        for row in summary_rows
        if str(row["rule"]).startswith("val_") and row["split"] in {"val", "test_weak_sep_oct", "test_winter_mar_apr"}
    ]
    oracle = [row for row in summary_rows if str(row["rule"]).startswith("oracle_")]

    lines = [
        "# Lead-Time-Specific Selector Evaluation",
        "",
        "- Goal: test whether model choice should depend on forecast horizon +1..+7.",
        "- Deployable rules tune only the default/non-weak branch on validation.",
        "- Sep-Oct remains holdout-like; weak-month branch is not tuned on that split.",
        "- Oracle rules are diagnostic upper bounds and must not be promoted as final models.",
        "",
        f"- Per-horizon rows: `{out_dir / 'metrics.csv'}`",
        f"- Mean summary: `{out_dir / 'summary.csv'}`",
        f"- Rule definitions: `{out_dir / 'rules.csv'}`",
        "",
        "## Current Month-Only Selector",
        "",
        "| Split | dMAE | dRMSE | dIoU |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in current:
        lines.append(
            f"| {row['split']} | {fmt(float(row['mean_dMAE_vs_persistence']))} | "
            f"{fmt(float(row['mean_dRMSE_vs_persistence']))} | {fmt(float(row['mean_dIoU_vs_persistence']))} |"
        )

    lines.extend(
        [
            "",
            "## Deployable Validation-Based Rules",
            "",
            "| Rule | Split | Mean MAE | Mean RMSE | Mean IoU | dMAE | dRMSE | dIoU |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in deployable:
        lines.append(
            f"| {row['rule']} | {row['split']} | {fmt(float(row['mean_mae']))} | {fmt(float(row['mean_rmse']))} | "
            f"{fmt(float(row['mean_iou']))} | {fmt(float(row['mean_dMAE_vs_persistence']))} | "
            f"{fmt(float(row['mean_dRMSE_vs_persistence']))} | {fmt(float(row['mean_dIoU_vs_persistence']))} |"
        )

    lines.extend(
        [
            "",
            "## Rule Definitions",
            "",
            "| Rule | Branch | +1 | +2 | +3 | +4 | +5 | +6 | +7 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    seen = sorted({(row["rule"], row["branch"]) for row in rule_rows if not str(row["rule"]).startswith("oracle_")})
    for rule_name, branch in seen:
        cells = [
            next(row["model"] for row in rule_rows if row["rule"] == rule_name and row["branch"] == branch and row["horizon_days"] == h)
            for h in HORIZONS
        ]
        lines.append(f"| {rule_name} | {branch} | " + " | ".join(str(cell) for cell in cells) + " |")

    lines.extend(
        [
            "",
            "## Oracle Upper Bound",
            "",
            "| Rule | Split | Mean MAE | Mean RMSE | Mean IoU | dMAE | dRMSE | dIoU |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in oracle:
        lines.append(
            f"| {row['rule']} | {row['split']} | {fmt(float(row['mean_mae']))} | {fmt(float(row['mean_rmse']))} | "
            f"{fmt(float(row['mean_iou']))} | {fmt(float(row['mean_dMAE_vs_persistence']))} | "
            f"{fmt(float(row['mean_dRMSE_vs_persistence']))} | {fmt(float(row['mean_dIoU_vs_persistence']))} |"
        )

    lines.extend(
        [
            "",
            "## Decision",
            "",
            "```text",
            "Do not promote a lead-time-specific selector yet unless it improves validation without weakening the winter holdout.",
            "Use oracle rows only as evidence that horizon-dependent model choice has limited but measurable headroom.",
            "```",
            "",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-root", type=Path, default=DEFAULT_REPORT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    data = load_model_metrics(args.report_root)
    rules = build_rules(data)
    rows, summary_rows, rule_rows = evaluate_rules(data, rules)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "metrics.csv", rows)
    write_csv(args.out_dir / "summary.csv", summary_rows)
    write_csv(args.out_dir / "rules.csv", rule_rows)
    (args.out_dir / "config.json").write_text(
        json.dumps(
            {
                "report_root": str(args.report_root),
                "models": MODEL_RUNS,
                "splits": SPLITS,
                "horizons": list(HORIZONS),
                "note": "Validation-based rules are deployable candidates; oracle rules are diagnostic upper bounds.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    write_summary(args.out_dir, summary_rows, rule_rows)
    print(f"summary={args.out_dir / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
