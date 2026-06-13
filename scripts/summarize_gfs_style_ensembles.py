from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(".")
ENSEMBLE_ROOT = ROOT / "data" / "reports" / "gfs_style_ensemble_experiments"
OUT = ENSEMBLE_ROOT / "ensemble_summary.md"


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def mean(values: list[float]) -> float:
    finite = [value for value in values if value == value]
    return sum(finite) / len(finite) if finite else float("nan")


def fmt(value: float) -> str:
    return "nan" if value != value else f"{value:.4f}"


def summarize_mode(path: Path) -> dict[str, object] | None:
    backtest = read_csv(path / "backtest" / "seasonal_batch_metrics.csv")
    comparison = read_csv(path / "adapter_comparison" / "model_comparison_metrics.csv")
    if not backtest or not comparison:
        return None
    return {
        "mode": path.name,
        "mean_dmae_vs_persistence": mean([float(row["delta_mae_vs_persistence"]) for row in backtest]),
        "mean_drmse_vs_persistence": mean([float(row["delta_rmse_vs_persistence"]) for row in backtest]),
        "mean_diou_vs_persistence": mean([float(row["delta_iou15_vs_persistence"]) for row in backtest]),
        "mae_wins_vs_persistence": sum(1 for row in backtest if float(row["delta_mae_vs_persistence"]) < 0),
        "mean_style_adapter_dmae": mean([float(row["style_minus_adapter_mae"]) for row in comparison]),
        "mean_style_adapter_drmse": mean([float(row["style_minus_adapter_rmse"]) for row in comparison]),
        "mean_style_adapter_diou": mean([float(row["style_minus_adapter_iou15"]) for row in comparison]),
        "mae_wins_vs_adapter": sum(1 for row in comparison if float(row["style_minus_adapter_mae"]) < 0),
        "rmse_wins_vs_adapter": sum(1 for row in comparison if float(row["style_minus_adapter_rmse"]) < 0),
        "iou_wins_vs_adapter": sum(1 for row in comparison if float(row["style_minus_adapter_iou15"]) > 0),
    }


def main() -> int:
    rows = []
    for path in sorted(ENSEMBLE_ROOT.iterdir()):
        if not path.is_dir():
            continue
        row = summarize_mode(path)
        if row:
            rows.append(row)
    rows.sort(key=lambda row: float(row["mean_style_adapter_drmse"]))

    lines = [
        "# GFS-Style Ensemble Summary",
        "",
        "Lower dMAE/dRMSE is better. Higher dIoU is better.",
        "",
        "| Mode | dMAE vs adapter | dRMSE vs adapter | dIoU vs adapter | MAE wins | RMSE wins | IoU wins | dMAE vs persistence | dRMSE vs persistence | dIoU vs persistence |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['mode']} | {fmt(float(row['mean_style_adapter_dmae']))} | "
            f"{fmt(float(row['mean_style_adapter_drmse']))} | {fmt(float(row['mean_style_adapter_diou']))} | "
            f"{row['mae_wins_vs_adapter']}/56 | {row['rmse_wins_vs_adapter']}/56 | {row['iou_wins_vs_adapter']}/56 | "
            f"{fmt(float(row['mean_dmae_vs_persistence']))} | {fmt(float(row['mean_drmse_vs_persistence']))} | "
            f"{fmt(float(row['mean_diou_vs_persistence']))} |"
        )
    lines.append("")
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"summary={OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
