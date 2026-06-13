from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


ROOT = Path(".")
DEFAULT_INPUT = ROOT / "data" / "reports" / "gfs_style_expanded_thesis" / "selector_uncertainty" / "uncertainty_rows.csv"
DEFAULT_OUT_DIR = ROOT / "data" / "reports" / "gfs_style_expanded_thesis" / "high_risk_error_analysis"

RISK_ORDER = {"low": 0, "medium": 1, "high": 2}
ZONE_ORDER = {
    "all": 0,
    "open_water_target_lt15": 1,
    "ice_edge_target_15_80": 2,
    "consolidated_ice_target_ge80": 3,
}


def read_rows(path: Path) -> list[dict[str, object]]:
    rows = []
    with path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(
                {
                    "source_date": row["source_date"],
                    "split": row["split"],
                    "split_model": row["split_model"],
                    "horizon_days": int(row["horizon_days"]),
                    "risk_bucket": row["risk_bucket"],
                    "zone": row["zone"],
                    "cells": int(row["cells"]),
                    "mean_abs_error": float(row["mean_abs_error"]),
                    "p90_abs_error": float(row["p90_abs_error"]),
                    "mean_uncertainty": float(row["mean_uncertainty"]),
                    "high_error_rate_gt5": float(row["high_error_rate_gt5"]),
                    "high_error_rate_gt10": float(row["high_error_rate_gt10"]),
                }
            )
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def weighted_mean(rows: list[dict[str, object]], key: str) -> float:
    total = sum(int(row["cells"]) for row in rows)
    if total == 0:
        return float("nan")
    return sum(float(row[key]) * int(row["cells"]) for row in rows) / total


def aggregate(rows: list[dict[str, object]], keys: tuple[str, ...]) -> list[dict[str, object]]:
    groups: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in keys), []).append(row)

    out = []
    for group_key, group in groups.items():
        cells = sum(int(row["cells"]) for row in group)
        abs_error_mass = sum(float(row["mean_abs_error"]) * int(row["cells"]) for row in group)
        p90_mass = sum(float(row["p90_abs_error"]) * int(row["cells"]) for row in group)
        item = {key: value for key, value in zip(keys, group_key)}
        item.update(
            {
                "cells": cells,
                "abs_error_mass": abs_error_mass,
                "mean_abs_error": abs_error_mass / cells if cells else float("nan"),
                "p90_abs_error_weighted": p90_mass / cells if cells else float("nan"),
                "mean_uncertainty": weighted_mean(group, "mean_uncertainty"),
                "high_error_rate_gt5": weighted_mean(group, "high_error_rate_gt5"),
                "high_error_rate_gt10": weighted_mean(group, "high_error_rate_gt10"),
            }
        )
        out.append(item)
    return out


def add_shares(rows: list[dict[str, object]], partition_keys: tuple[str, ...]) -> list[dict[str, object]]:
    totals: dict[tuple[object, ...], dict[str, float]] = {}
    for row in rows:
        key = tuple(row[k] for k in partition_keys)
        totals.setdefault(key, {"cells": 0.0, "abs_error_mass": 0.0})
        totals[key]["cells"] += float(row["cells"])
        totals[key]["abs_error_mass"] += float(row["abs_error_mass"])
    out = []
    for row in rows:
        key = tuple(row[k] for k in partition_keys)
        total = totals[key]
        item = dict(row)
        item["cell_share"] = float(row["cells"]) / total["cells"] if total["cells"] else float("nan")
        item["error_mass_share"] = (
            float(row["abs_error_mass"]) / total["abs_error_mass"] if total["abs_error_mass"] else float("nan")
        )
        out.append(item)
    return out


def high_to_low_ratios(summary_by_bucket: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str], dict[str, dict[str, object]]] = {}
    for row in summary_by_bucket:
        key = (str(row["split"]), str(row["zone"]))
        groups.setdefault(key, {})[str(row["risk_bucket"])] = row
    out = []
    for (split, zone), buckets in groups.items():
        if "high" not in buckets or "low" not in buckets:
            continue
        high = buckets["high"]
        low = buckets["low"]
        out.append(
            {
                "split": split,
                "zone": zone,
                "high_mae": high["mean_abs_error"],
                "low_mae": low["mean_abs_error"],
                "high_to_low_mae_ratio": float(high["mean_abs_error"]) / float(low["mean_abs_error"])
                if float(low["mean_abs_error"]) > 0
                else float("inf"),
                "high_error_gt10": high["high_error_rate_gt10"],
                "low_error_gt10": low["high_error_rate_gt10"],
                "high_cell_share": high["cell_share"],
                "high_error_mass_share": high["error_mass_share"],
            }
        )
    return sorted(out, key=lambda row: (row["split"], ZONE_ORDER.get(str(row["zone"]), 99)))


def top_groups(rows: list[dict[str, object]], limit: int) -> list[dict[str, object]]:
    candidates = [row for row in rows if row["zone"] != "all" and row["risk_bucket"] in {"medium", "high"}]
    candidates = sorted(candidates, key=lambda row: float(row["abs_error_mass"]), reverse=True)
    return candidates[:limit]


def fmt(value: object) -> str:
    if isinstance(value, float):
        if value == float("inf"):
            return "inf"
        if value != value:
            return "nan"
        return f"{value:.4f}"
    return str(value)


def write_summary(
    out_dir: Path,
    by_bucket: list[dict[str, object]],
    by_horizon: list[dict[str, object]],
    by_date_horizon: list[dict[str, object]],
    ratios: list[dict[str, object]],
    top: list[dict[str, object]],
) -> None:
    all_high = [
        row
        for row in by_bucket
        if row["zone"] == "all" and row["risk_bucket"] == "high"
    ]
    all_medium = [
        row
        for row in by_bucket
        if row["zone"] == "all" and row["risk_bucket"] == "medium"
    ]
    horizon_high = [
        row
        for row in by_horizon
        if row["zone"] == "all" and row["risk_bucket"] == "high"
    ]
    horizon_high = sorted(horizon_high, key=lambda row: float(row["abs_error_mass"]), reverse=True)

    lines = [
        "# High-Risk Selector Error Analysis",
        "",
        "- Source: selector uncertainty diagnostic rows.",
        "- Priority metric: `cells * mean_abs_error`, named `abs_error_mass` in CSV files.",
        "- Goal: identify what the next training objective should target.",
        "",
        "## Artifacts",
        "",
        f"- Split/risk/zone summary: `{out_dir / 'summary_by_split_risk_zone.csv'}`",
        f"- Horizon summary: `{out_dir / 'summary_by_split_horizon_risk_zone.csv'}`",
        f"- Date-horizon summary: `{out_dir / 'summary_by_date_horizon_risk_zone.csv'}`",
        f"- High/low ratios: `{out_dir / 'high_to_low_ratios.csv'}`",
        f"- Top contributors: `{out_dir / 'top_error_contributors.csv'}`",
        "",
        "## High-Risk All-Zone Summary",
        "",
        "| Split | Cells | Cell share | Error mass share | MAE | P90 | Error >10 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in sorted(all_high, key=lambda row: str(row["split"])):
        lines.append(
            f"| {row['split']} | {row['cells']} | {fmt(row['cell_share'])} | {fmt(row['error_mass_share'])} | "
            f"{fmt(row['mean_abs_error'])} | {fmt(row['p90_abs_error_weighted'])} | {fmt(row['high_error_rate_gt10'])} |"
        )

    lines.extend(
        [
            "",
            "## Medium-Risk All-Zone Summary",
            "",
            "| Split | Cells | Cell share | Error mass share | MAE | P90 | Error >10 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in sorted(all_medium, key=lambda row: str(row["split"])):
        lines.append(
            f"| {row['split']} | {row['cells']} | {fmt(row['cell_share'])} | {fmt(row['error_mass_share'])} | "
            f"{fmt(row['mean_abs_error'])} | {fmt(row['p90_abs_error_weighted'])} | {fmt(row['high_error_rate_gt10'])} |"
        )

    lines.extend(
        [
            "",
            "## Largest High-Risk Horizon Contributors",
            "",
            "| Split | Horizon | Cells | Error mass | MAE | P90 | Error >10 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in horizon_high[:12]:
        lines.append(
            f"| {row['split']} | +{row['horizon_days']} | {row['cells']} | {fmt(row['abs_error_mass'])} | "
            f"{fmt(row['mean_abs_error'])} | {fmt(row['p90_abs_error_weighted'])} | {fmt(row['high_error_rate_gt10'])} |"
        )

    lines.extend(
        [
            "",
            "## High-To-Low Ratios",
            "",
            "| Split | Zone | High MAE | Low MAE | Ratio | High cell share | High error share |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in ratios:
        if row["zone"] == "all":
            continue
        lines.append(
            f"| {row['split']} | {row['zone']} | {fmt(row['high_mae'])} | {fmt(row['low_mae'])} | "
            f"{fmt(row['high_to_low_mae_ratio'])} | {fmt(row['high_cell_share'])} | {fmt(row['high_error_mass_share'])} |"
        )

    lines.extend(
        [
            "",
            "## Top Error Contributors",
            "",
            "| Split | Date | Horizon | Risk | Zone | Cells | Error mass | MAE | P90 |",
            "| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in top[:15]:
        lines.append(
            f"| {row['split']} | {row['source_date']} | +{row['horizon_days']} | {row['risk_bucket']} | "
            f"{row['zone']} | {row['cells']} | {fmt(row['abs_error_mass'])} | "
            f"{fmt(row['mean_abs_error'])} | {fmt(row['p90_abs_error_weighted'])} |"
        )

    lines.extend(
        [
            "",
            "## Modeling Implication",
            "",
            "```text",
            "The next model should target medium/high-risk cells, not the entire grid uniformly.",
            "Recommended objective: zone-aware weighted loss with extra weight near the 15% ice edge and on high-uncertainty cells.",
            "Do not train directly on the holdout target labels to tune a post-hoc rule; use this analysis to define a general training loss and validate on the same thesis splits.",
            "```",
            "",
            "Recommended experiment:",
            "",
            "```text",
            "Train ConvGRU with edge/high-risk weighted loss:",
            "  base L1/Huber over valid ice mask",
            "  + ice-edge weight around 15% target/source SIC",
            "  + false-ice penalty over open water",
            "  + moderate lead-time weight for +4..+7",
            "Compare against regime_aware_selector_v1 by split, zone, horizon, and uncertainty bucket.",
            "```",
            "",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--top", type=int, default=50)
    args = parser.parse_args()

    rows = read_rows(args.input)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    by_bucket = add_shares(aggregate(rows, ("split", "risk_bucket", "zone")), ("split", "zone"))
    by_bucket = sorted(
        by_bucket,
        key=lambda row: (str(row["split"]), ZONE_ORDER.get(str(row["zone"]), 99), RISK_ORDER.get(str(row["risk_bucket"]), 99)),
    )
    by_horizon = add_shares(aggregate(rows, ("split", "horizon_days", "risk_bucket", "zone")), ("split", "horizon_days", "zone"))
    by_horizon = sorted(
        by_horizon,
        key=lambda row: (
            str(row["split"]),
            int(row["horizon_days"]),
            ZONE_ORDER.get(str(row["zone"]), 99),
            RISK_ORDER.get(str(row["risk_bucket"]), 99),
        ),
    )
    by_date_horizon = add_shares(
        aggregate(rows, ("split", "source_date", "horizon_days", "risk_bucket", "zone")),
        ("split", "source_date", "horizon_days", "zone"),
    )
    by_date_horizon = sorted(
        by_date_horizon,
        key=lambda row: (
            str(row["split"]),
            str(row["source_date"]),
            int(row["horizon_days"]),
            ZONE_ORDER.get(str(row["zone"]), 99),
            RISK_ORDER.get(str(row["risk_bucket"]), 99),
        ),
    )
    ratios = high_to_low_ratios(by_bucket)
    top = top_groups(by_date_horizon, args.top)

    write_csv(args.out_dir / "summary_by_split_risk_zone.csv", by_bucket)
    write_csv(args.out_dir / "summary_by_split_horizon_risk_zone.csv", by_horizon)
    write_csv(args.out_dir / "summary_by_date_horizon_risk_zone.csv", by_date_horizon)
    write_csv(args.out_dir / "high_to_low_ratios.csv", ratios)
    write_csv(args.out_dir / "top_error_contributors.csv", top)
    write_summary(args.out_dir, by_bucket, by_horizon, by_date_horizon, ratios, top)

    print(f"summary={args.out_dir / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
