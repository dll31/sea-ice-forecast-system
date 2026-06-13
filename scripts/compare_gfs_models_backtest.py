from __future__ import annotations

import csv
import argparse
from pathlib import Path


ROOT = Path(".")
ADAPTER_CSV = ROOT / "data" / "reports" / "gfs_adapter_backtest" / "seasonal_batch_metrics.csv"
STYLE_CSV = ROOT / "data" / "reports" / "gfs_style_backtest" / "seasonal_batch_metrics.csv"
OUT_DIR = ROOT / "data" / "reports" / "gfs_model_comparison"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def f(row: dict[str, str], key: str) -> float:
    return float(row[key])


def mean(values: list[float]) -> float:
    finite = [value for value in values if value == value]
    return sum(finite) / len(finite) if finite else float("nan")


def fmt(value: float) -> str:
    return "nan" if value != value else f"{value:.4f}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-csv", type=Path, default=ADAPTER_CSV)
    parser.add_argument("--style-csv", type=Path, default=STYLE_CSV)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    adapter = {
        (row["source_date"], row["horizon_days"]): row
        for row in read_rows(args.adapter_csv)
    }
    style = {
        (row["source_date"], row["horizon_days"]): row
        for row in read_rows(args.style_csv)
    }
    keys = sorted(set(adapter) & set(style))
    if not keys:
        raise ValueError("no overlapping adapter/style backtest rows")

    rows = []
    for source_date, horizon in keys:
        a = adapter[(source_date, horizon)]
        s = style[(source_date, horizon)]
        adapter_mae = f(a, "gfs_adapter_mae")
        adapter_rmse = f(a, "gfs_adapter_rmse")
        adapter_iou = f(a, "gfs_adapter_iou15")
        style_mae = f(s, "gfs_style_mae")
        style_rmse = f(s, "gfs_style_rmse")
        style_iou = f(s, "gfs_style_iou15")
        rows.append(
            {
                "source_date": source_date,
                "valid_date": a["valid_date"],
                "horizon_days": int(horizon),
                "persistence_mae": f(a, "persistence_mae"),
                "persistence_rmse": f(a, "persistence_rmse"),
                "persistence_iou15": f(a, "persistence_iou15"),
                "gfs_adapter_mae": adapter_mae,
                "gfs_adapter_rmse": adapter_rmse,
                "gfs_adapter_iou15": adapter_iou,
                "gfs_style_mae": style_mae,
                "gfs_style_rmse": style_rmse,
                "gfs_style_iou15": style_iou,
                "style_minus_adapter_mae": style_mae - adapter_mae,
                "style_minus_adapter_rmse": style_rmse - adapter_rmse,
                "style_minus_adapter_iou15": style_iou - adapter_iou,
                "best_mae_model": "gfs_style_cnn" if style_mae < adapter_mae else "gfs_adapter",
                "best_rmse_model": "gfs_style_cnn" if style_rmse < adapter_rmse else "gfs_adapter",
                "best_iou15_model": "gfs_style_cnn" if style_iou > adapter_iou else "gfs_adapter",
            }
        )

    write_csv(args.out_dir / "model_comparison_metrics.csv", rows)

    by_horizon: dict[int, list[dict[str, object]]] = {}
    for row in rows:
        by_horizon.setdefault(int(row["horizon_days"]), []).append(row)

    lines = [
        "# GFS Adapter vs GFS-Style CNN",
        "",
        f"- Metrics: `{args.out_dir / 'model_comparison_metrics.csv'}`",
        f"- Source dates: `{len(set(row['source_date'] for row in rows))}`",
        f"- Rows: `{len(rows)}`",
        "",
        "Negative style-minus-adapter MAE/RMSE means GFS-style CNN is better. Positive style-minus-adapter IoU means GFS-style CNN is better.",
        "",
        "## Mean Difference By Horizon",
        "",
        "| Horizon | dMAE style-adapter | dRMSE style-adapter | dIoU15 style-adapter | Style MAE wins | Style RMSE wins | Style IoU wins |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for horizon in sorted(by_horizon):
        group = by_horizon[horizon]
        dmae = [float(row["style_minus_adapter_mae"]) for row in group]
        drmse = [float(row["style_minus_adapter_rmse"]) for row in group]
        diou = [float(row["style_minus_adapter_iou15"]) for row in group]
        lines.append(
            f"| +{horizon} | {fmt(mean(dmae))} | {fmt(mean(drmse))} | {fmt(mean(diou))} | "
            f"{sum(1 for value in dmae if value < 0)}/{len(group)} | "
            f"{sum(1 for value in drmse if value < 0)}/{len(group)} | "
            f"{sum(1 for value in diou if value > 0)}/{len(group)} |"
        )

    all_dmae = [float(row["style_minus_adapter_mae"]) for row in rows]
    all_drmse = [float(row["style_minus_adapter_rmse"]) for row in rows]
    all_diou = [float(row["style_minus_adapter_iou15"]) for row in rows]
    lines.extend(
        [
            "",
            "## Overall",
            "",
            f"- Mean style-adapter dMAE: `{fmt(mean(all_dmae))}`",
            f"- Mean style-adapter dRMSE: `{fmt(mean(all_drmse))}`",
            f"- Mean style-adapter dIoU15: `{fmt(mean(all_diou))}`",
            f"- Style MAE wins: `{sum(1 for value in all_dmae if value < 0)}/{len(all_dmae)}`",
            f"- Style RMSE wins: `{sum(1 for value in all_drmse if value < 0)}/{len(all_drmse)}`",
            f"- Style IoU wins: `{sum(1 for value in all_diou if value > 0)}/{len(all_diou)}`",
            "",
        ]
    )
    (args.out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"summary={args.out_dir / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
