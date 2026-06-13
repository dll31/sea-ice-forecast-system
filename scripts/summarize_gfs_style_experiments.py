from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(".")
EXP_ROOT = ROOT / "data" / "reports" / "gfs_style_cnn_experiments"
OUT = EXP_ROOT / "experiment_summary.md"


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def mean(values: list[float]) -> float:
    finite = [value for value in values if value == value]
    return sum(finite) / len(finite) if finite else float("nan")


def fmt(value: float) -> str:
    return "nan" if value != value else f"{value:.4f}"


def summarize_experiment(path: Path) -> dict[str, object] | None:
    metrics = read_csv(path / "metrics.csv")
    comparison = read_csv(path / "comparison_vs_persistence.csv")
    adapter_comparison = read_csv(path / "adapter_comparison" / "model_comparison_metrics.csv")
    config = read_json(path / "config.json")
    if not metrics:
        return None

    val = [row for row in metrics if row["split"] == "val"]
    test = [row for row in metrics if row["split"] == "test"]
    test_comp = [row for row in comparison if row["split"] == "test"]
    adapter_rows = adapter_comparison
    row = {
        "experiment": path.name,
        "model": str(config.get("model", "")),
        "epochs": config.get("epochs", ""),
        "lr": config.get("lr", ""),
        "max_delta": config.get("max_delta", config.get("max_delta_normalized_sic", "")),
        "horizon_weight_mode": config.get("horizon_weight_mode", "uniform"),
        "val_rmse_mean": mean([float(item["rmse"]) for item in val]),
        "test_mae_mean": mean([float(item["mae"]) for item in test]),
        "test_rmse_mean": mean([float(item["rmse"]) for item in test]),
        "test_iou_mean": mean([float(item["iou_ice_15"]) for item in test]),
        "test_dmae_vs_persistence": mean([float(item["mae_delta"]) for item in test_comp]),
        "test_drmse_vs_persistence": mean([float(item["rmse_delta"]) for item in test_comp]),
        "test_diou_vs_persistence": mean([float(item["iou_delta"]) for item in test_comp]),
        "seasonal_style_minus_adapter_mae": mean([float(item["style_minus_adapter_mae"]) for item in adapter_rows]),
        "seasonal_style_minus_adapter_rmse": mean([float(item["style_minus_adapter_rmse"]) for item in adapter_rows]),
        "seasonal_style_minus_adapter_iou": mean([float(item["style_minus_adapter_iou15"]) for item in adapter_rows]),
    }
    return row


def main() -> int:
    rows = []
    for path in sorted(EXP_ROOT.iterdir()):
        if not path.is_dir():
            continue
        row = summarize_experiment(path)
        if row is not None:
            rows.append(row)

    rows.sort(key=lambda row: (float(row["seasonal_style_minus_adapter_rmse"]) if row["seasonal_style_minus_adapter_rmse"] == row["seasonal_style_minus_adapter_rmse"] else 999.0))
    lines = [
        "# GFS-Style Model Experiment Summary",
        "",
        "Lower `style-adapter dMAE/dRMSE` is better. Higher `style-adapter dIoU` is better.",
        "",
        "| Experiment | Model | max_delta | weights | Val RMSE | Test RMSE | Test dRMSE vs persistence | Style-adapter dMAE | Style-adapter dRMSE | Style-adapter dIoU |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['experiment']} | {row['model']} | {row['max_delta']} | {row['horizon_weight_mode']} | "
            f"{fmt(float(row['val_rmse_mean']))} | {fmt(float(row['test_rmse_mean']))} | "
            f"{fmt(float(row['test_drmse_vs_persistence']))} | "
            f"{fmt(float(row['seasonal_style_minus_adapter_mae']))} | "
            f"{fmt(float(row['seasonal_style_minus_adapter_rmse']))} | "
            f"{fmt(float(row['seasonal_style_minus_adapter_iou']))} |"
        )
    lines.append("")
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"summary={OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
