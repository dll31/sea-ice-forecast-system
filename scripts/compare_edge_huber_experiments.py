from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


ROOT = Path(".")
REPORT_ROOT = ROOT / "data" / "reports" / "gfs_style_expanded_thesis"
OUT_DIR = REPORT_ROOT / "edge_huber_loss_experiments"

RUNS = {
    "regime_aware_selector_v1": REPORT_ROOT / "regime_aware_selector" / "comparison_vs_persistence.csv",
    "edge_huber_long_focus_45ep": REPORT_ROOT
    / "horizon_conv_gru_edge_huber_long_focus_45ep"
    / "comparison_vs_persistence.csv",
    "edge_huber_soft_35ep": REPORT_ROOT / "horizon_conv_gru_edge_huber_soft_35ep" / "comparison_vs_persistence.csv",
    "aux_edge_w004_35ep": REPORT_ROOT / "horizon_conv_gru_aux_edge_w004_35ep" / "comparison_vs_persistence.csv",
}
SPLITS = ("val", "test_weak_sep_oct", "test_winter_mar_apr")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize() -> list[dict[str, object]]:
    summary = []
    for run, path in RUNS.items():
        rows = read_rows(path)
        for split in SPLITS:
            group = [row for row in rows if row["split"] == split]
            summary.append(
                {
                    "run": run,
                    "split": split,
                    "mean_mae": float(np.mean([float(row["selector_mae" if "selector_mae" in row else "cnn_mae"]) for row in group])),
                    "mean_rmse": float(
                        np.mean([float(row["selector_rmse" if "selector_rmse" in row else "cnn_rmse"]) for row in group])
                    ),
                    "mean_iou": float(
                        np.mean(
                            [
                                float(row["selector_iou_ice_15" if "selector_iou_ice_15" in row else "cnn_iou_ice_15"])
                                for row in group
                            ]
                        )
                    ),
                    "mean_dMAE_vs_persistence": float(np.mean([float(row["mae_delta"]) for row in group])),
                    "mean_dRMSE_vs_persistence": float(np.mean([float(row["rmse_delta"]) for row in group])),
                    "mean_dIoU_vs_persistence": float(np.mean([float(row["iou_delta"]) for row in group])),
                }
            )
    return summary


def fmt(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_summary(rows: list[dict[str, object]]) -> None:
    lines = [
        "# Auxiliary Edge / Edge-Huber Experiment Decision",
        "",
        "- Goal: test whether boundary-aware training improves the promoted selector.",
        "- Baseline: `regime_aware_selector_v1`.",
        "- Candidate 1: long-horizon focused edge_huber ConvGRU, 45 epochs.",
        "- Candidate 2: softer uniform edge_huber ConvGRU, 35 epochs.",
        "- Candidate 3: ConvGRU with auxiliary ice-edge classification head, 35 epochs.",
        "- Promoted variant: `regime_aware_selector_aux_edge_v2`, using auxiliary ConvGRU for default months and the existing weak-regime model for Sep-Oct.",
        "",
        f"- Summary CSV: `{OUT_DIR / 'summary.csv'}`",
        "",
        "## Mean Skill Vs Persistence",
        "",
        "| Run | Split | MAE | RMSE | IoU | dMAE | dRMSE | dIoU |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['run']} | {row['split']} | {fmt(row['mean_mae'])} | {fmt(row['mean_rmse'])} | "
            f"{fmt(row['mean_iou'])} | {fmt(row['mean_dMAE_vs_persistence'])} | "
            f"{fmt(row['mean_dRMSE_vs_persistence'])} | {fmt(row['mean_dIoU_vs_persistence'])} |"
        )

    lines.extend(
        [
            "",
            "## Decision",
            "",
            "```text",
            "Reject both edge_huber candidates for promotion.",
            "Accept the auxiliary-edge ConvGRU as the new default/winter branch.",
            "Promote regime_aware_selector_aux_edge_v2, not the standalone auxiliary model.",
            "Reason: v2 improves validation and winter holdout while preserving the existing weak Sep-Oct branch.",
            "```",
            "",
            "## Next Direction",
            "",
            "```text",
            "Next: regenerate uncertainty diagnostics/maps for regime_aware_selector_aux_edge_v2 and compare high-risk error mass against v1.",
            "```",
            "",
        ]
    )
    (OUT_DIR / "decision.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = summarize()
    write_csv(OUT_DIR / "summary.csv", rows)
    write_summary(rows)
    print(f"decision={OUT_DIR / 'decision.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
