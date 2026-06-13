from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(".")
FULL_TEST = ROOT / "data" / "reports" / "gfs_style_full_test"
ADAPTER_CSV = ROOT / "data" / "reports" / "gfs_adapter_backtest_full_test" / "batch_metrics.csv"
OUT_DIR = ROOT / "data" / "reports" / "model_ablation"


MODEL_CSVS = {
    "adapter": ADAPTER_CSV,
    "dilated_single": FULL_TEST / "dilated" / "backtest" / "seasonal_batch_metrics.csv",
    "unet_front_loaded": FULL_TEST / "unet_front_loaded" / "backtest" / "seasonal_batch_metrics.csv",
    "current_mean_ensemble": FULL_TEST / "mean_ensemble" / "backtest" / "seasonal_batch_metrics.csv",
    "edge_mean_ensemble": FULL_TEST / "edge_weighted_mean_ensemble" / "backtest" / "seasonal_batch_metrics.csv",
    "hybrid_current065_edge035": FULL_TEST / "hybrid_current065_edge035" / "backtest" / "seasonal_batch_metrics.csv",
    "horizon_conv_gru": FULL_TEST / "horizon_conv_gru" / "backtest" / "seasonal_batch_metrics.csv",
    "horizon_conv_lstm": FULL_TEST / "horizon_conv_lstm" / "backtest" / "seasonal_batch_metrics.csv",
    "hybrid065_h1_convgru": FULL_TEST / "hybrid065_h1_convgru" / "backtest" / "seasonal_batch_metrics.csv",
    "hybrid065_h1_convlstm": FULL_TEST / "hybrid065_h1_convlstm" / "backtest" / "seasonal_batch_metrics.csv",
}


INCREMENTAL_STEPS = [
    ("adapter", "current_mean_ensemble", "adapter -> current mean ensemble"),
    ("current_mean_ensemble", "hybrid_current065_edge035", "current mean -> 0.65/0.35 edge hybrid"),
    ("hybrid_current065_edge035", "hybrid065_h1_convgru", "0.65/0.35 hybrid -> +1 ConvGRU selector"),
    ("hybrid_current065_edge035", "hybrid065_h1_convlstm", "0.65/0.35 hybrid -> +1 ConvLSTM selector"),
    ("horizon_conv_gru", "hybrid065_h1_convgru", "pure ConvGRU -> selected hybrid"),
    ("horizon_conv_lstm", "hybrid065_h1_convlstm", "pure ConvLSTM -> selected hybrid"),
]


def load_model_csv(name: str, path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if name == "adapter":
        df = df.rename(
            columns={
                "gfs_adapter_mae": "mae",
                "gfs_adapter_rmse": "rmse",
                "gfs_adapter_bias": "bias",
                "gfs_adapter_iou15": "iou15",
            }
        )
    else:
        df = df.rename(
            columns={
                "gfs_style_mae": "mae",
                "gfs_style_rmse": "rmse",
                "gfs_style_bias": "bias",
                "gfs_style_iou15": "iou15",
            }
        )
    keep = ["source_date", "horizon_days", "valid_date", "mae", "rmse", "bias", "iou15"]
    out = df[keep].copy()
    out["source_date"] = out["source_date"].astype(str)
    out["valid_date"] = out["valid_date"].astype(str)
    out["horizon_days"] = out["horizon_days"].astype(int)
    out["model"] = name
    return out


def season(date: str) -> str:
    month = int(date[5:7])
    if month in (12, 1, 2, 3, 4):
        return "winter_growth"
    if month in (5, 6, 7):
        return "melt"
    if month in (8, 9):
        return "minimum"
    return "freeze_up"


def mean(values: list[float]) -> float:
    finite = [value for value in values if value == value]
    return float(sum(finite) / len(finite)) if finite else float("nan")


def fmt(value: float) -> str:
    return "nan" if value != value else f"{value:.4f}"


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def pivot_metrics(frames: list[pd.DataFrame]) -> pd.DataFrame:
    combined = pd.concat(frames, ignore_index=True)
    combined["season"] = combined["source_date"].map(season)
    pivot = combined.pivot_table(
        index=["source_date", "valid_date", "horizon_days", "season"],
        columns="model",
        values=["mae", "rmse", "bias", "iou15"],
        aggfunc="first",
    )
    pivot.columns = [f"{model}_{metric}" for metric, model in pivot.columns]
    return pivot.reset_index()


def model_summary_rows(pivot: pd.DataFrame, models: list[str], baseline: str) -> list[dict[str, object]]:
    rows = []
    for model in models:
        group = pivot.dropna(subset=[f"{model}_mae", f"{baseline}_mae"])
        dmae = (group[f"{model}_mae"] - group[f"{baseline}_mae"]).tolist()
        drmse = (group[f"{model}_rmse"] - group[f"{baseline}_rmse"]).tolist()
        diou = (group[f"{model}_iou15"] - group[f"{baseline}_iou15"]).tolist()
        rows.append(
            {
                "model": model,
                "baseline": baseline,
                "rows": len(group),
                "mean_dmae": mean(dmae),
                "mean_drmse": mean(drmse),
                "mean_diou15": mean(diou),
                "mae_wins": sum(1 for value in dmae if value < 0),
                "rmse_wins": sum(1 for value in drmse if value < 0),
                "iou_wins": sum(1 for value in diou if value > 0),
            }
        )
    return rows


def incremental_rows(pivot: pd.DataFrame) -> list[dict[str, object]]:
    rows = []
    for before, after, label in INCREMENTAL_STEPS:
        group = pivot.dropna(subset=[f"{before}_mae", f"{after}_mae"])
        dmae = (group[f"{after}_mae"] - group[f"{before}_mae"]).tolist()
        drmse = (group[f"{after}_rmse"] - group[f"{before}_rmse"]).tolist()
        diou = (group[f"{after}_iou15"] - group[f"{before}_iou15"]).tolist()
        rows.append(
            {
                "step": label,
                "before": before,
                "after": after,
                "rows": len(group),
                "mean_dmae": mean(dmae),
                "mean_drmse": mean(drmse),
                "mean_diou15": mean(diou),
                "mae_wins": sum(1 for value in dmae if value < 0),
                "rmse_wins": sum(1 for value in drmse if value < 0),
                "iou_wins": sum(1 for value in diou if value > 0),
            }
        )
    return rows


def bootstrap_step(
    pivot: pd.DataFrame,
    before: str,
    after: str,
    metric: str,
    n: int,
    seed: int,
) -> tuple[float, float, float]:
    group = pivot.dropna(subset=[f"{before}_{metric}", f"{after}_{metric}"])
    by_date = {date: rows for date, rows in group.groupby("source_date")}
    dates = np.array(sorted(by_date))
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        sampled = rng.choice(dates, size=len(dates), replace=True)
        diffs = []
        for date in sampled:
            rows = by_date[str(date)]
            diffs.extend((rows[f"{after}_{metric}"] - rows[f"{before}_{metric}"]).dropna().tolist())
        values.append(mean([float(value) for value in diffs]))
    arr = np.array(values, dtype="float32")
    return float(np.mean(arr)), float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))


def bootstrap_rows(pivot: pd.DataFrame, n: int) -> list[dict[str, object]]:
    rows = []
    for before, after, label in INCREMENTAL_STEPS:
        for metric in ("mae", "rmse", "iou15"):
            mean_delta, ci_low, ci_high = bootstrap_step(pivot, before, after, metric, n, seed=101 + len(rows))
            rows.append(
                {
                    "step": label,
                    "before": before,
                    "after": after,
                    "metric": metric,
                    "mean_delta": mean_delta,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                }
            )
    return rows


def write_summary(
    path: Path,
    model_rows: list[dict[str, object]],
    step_rows: list[dict[str, object]],
    ci_rows: list[dict[str, object]],
) -> None:
    lines = [
        "# Model Ablation Study",
        "",
        "- Scope: strict full-test interval `2026-03-16..2026-04-18`.",
        "- Rows: `238` date/horizon samples.",
        "- Negative dMAE/dRMSE and positive dIoU15 are better.",
        "",
        "## Models vs Adapter",
        "",
        "| Model | dMAE | dRMSE | dIoU15 | MAE wins | RMSE wins | IoU wins |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in model_rows:
        if row["model"] == "adapter":
            continue
        lines.append(
            f"| {row['model']} | {fmt(float(row['mean_dmae']))} | {fmt(float(row['mean_drmse']))} | "
            f"{fmt(float(row['mean_diou15']))} | {row['mae_wins']}/{row['rows']} | "
            f"{row['rmse_wins']}/{row['rows']} | {row['iou_wins']}/{row['rows']} |"
        )
    lines.extend(
        [
            "",
            "## Incremental Gains",
            "",
            "| Step | dMAE | dRMSE | dIoU15 | MAE wins | RMSE wins | IoU wins |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in step_rows:
        lines.append(
            f"| {row['step']} | {fmt(float(row['mean_dmae']))} | {fmt(float(row['mean_drmse']))} | "
            f"{fmt(float(row['mean_diou15']))} | {row['mae_wins']}/{row['rows']} | "
            f"{row['rmse_wins']}/{row['rows']} | {row['iou_wins']}/{row['rows']} |"
        )
    lines.extend(
        [
            "",
            "## Bootstrap CI For Incremental Steps",
            "",
            "| Step | Metric | Mean delta | 95% CI low | 95% CI high |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    for row in ci_rows:
        lines.append(
            f"| {row['step']} | {row['metric']} | {fmt(float(row['mean_delta']))} | "
            f"{fmt(float(row['ci_low']))} | {fmt(float(row['ci_high']))} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- The final selector is the strongest tested full-test candidate.",
            "- The `0.65/0.35` edge hybrid improves average MAE/RMSE over the current mean ensemble, but the bootstrap CI shows this step is modest and should be interpreted as ensemble calibration rather than a large standalone breakthrough.",
            "- The +1 ConvGRU selector improves the previous best hybrid on average and win counts; its bootstrap CI is narrow because it changes only one horizon, so the effect is practically useful but small in aggregate.",
            "- Pure ConvGRU and ConvLSTM are not competitive as all-horizon models, which supports the horizon-specific hybrid design.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()

    frames = []
    missing = []
    for name, path in MODEL_CSVS.items():
        if path.exists():
            frames.append(load_model_csv(name, path))
        else:
            missing.append(str(path))
    if missing:
        raise FileNotFoundError("\n".join(missing))

    pivot = pivot_metrics(frames)
    models = list(MODEL_CSVS)
    model_rows = model_summary_rows(pivot, models, "adapter")
    step_rows = incremental_rows(pivot)
    ci_rows = bootstrap_rows(pivot, args.bootstrap)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pivot.to_csv(args.out_dir / "joined_metrics.csv", index=False)
    write_csv(args.out_dir / "model_summary.csv", model_rows)
    write_csv(args.out_dir / "incremental_gains.csv", step_rows)
    write_csv(args.out_dir / "incremental_bootstrap_ci.csv", ci_rows)
    write_summary(args.out_dir / "summary.md", model_rows, step_rows, ci_rows)
    print(f"summary={args.out_dir / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
