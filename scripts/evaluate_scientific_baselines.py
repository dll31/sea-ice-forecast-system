from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


ROOT = Path(".")
SIC_ZARR = ROOT / "data" / "processed" / "mvp_barents_kara.zarr"
CANDIDATE_CSV = ROOT / "data" / "reports" / "gfs_style_robustness" / "hybrid065_h1_convgru" / "metrics.csv"
OUT_DIR = ROOT / "data" / "reports" / "scientific_baselines"
ICE_THRESHOLD = 15.0
HORIZONS = range(1, 8)


def date_string(value: np.datetime64 | str) -> str:
    return str(value)[:10]


def day_of_year(date: str) -> int:
    day = np.datetime64(date).astype("datetime64[D]")
    start = day.astype("datetime64[Y]").astype("datetime64[D]")
    return int((day - start).astype(int)) + 1


def doy_distance(a: int, b: int) -> int:
    raw = abs(a - b)
    return min(raw, 366 - raw)


def season(date: str) -> str:
    month = int(date[5:7])
    if month in (12, 1, 2, 3, 4):
        return "winter_growth"
    if month in (5, 6, 7):
        return "melt"
    if month in (8, 9):
        return "minimum"
    return "freeze_up"


def metric_values(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    valid = mask & np.isfinite(pred) & np.isfinite(target)
    p = pred[valid].astype("float32")
    t = target[valid].astype("float32")
    err = p - t
    pred_ice = p >= ICE_THRESHOLD
    target_ice = t >= ICE_THRESHOLD
    inter = np.logical_and(pred_ice, target_ice).sum()
    union = np.logical_or(pred_ice, target_ice).sum()
    return {
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err * err).mean())),
        "bias": float(err.mean()),
        "iou15": float(inter / union) if union else np.nan,
    }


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


def build_climatology(
    sic: np.ndarray,
    dates: list[str],
    target_date: str,
    window_days: int,
    exclude_year: int | None,
) -> np.ndarray:
    target_doy = day_of_year(target_date)
    target_year = int(target_date[:4])
    indices = []
    for idx, date in enumerate(dates):
        year = int(date[:4])
        if exclude_year is not None and year == exclude_year:
            continue
        if date == target_date:
            continue
        if doy_distance(day_of_year(date), target_doy) <= window_days:
            indices.append(idx)
    if not indices and exclude_year is not None:
        for idx, date in enumerate(dates):
            if date == target_date:
                continue
            if int(date[:4]) != target_year and doy_distance(day_of_year(date), target_doy) <= window_days:
                indices.append(idx)
    if not indices:
        raise ValueError(f"no climatology samples for {target_date}")
    return np.nanmean(sic[indices], axis=0).astype("float32")


def candidate_lookup(path: Path) -> dict[tuple[str, int], dict[str, float | str]]:
    rows = pd.read_csv(path)
    out = {}
    for row in rows.to_dict("records"):
        out[(str(row["source_date"]), int(row["horizon_days"]))] = row
    return out


def split_from_candidate(candidate: dict[tuple[str, int], dict[str, float | str]], source_date: str) -> str:
    return str(candidate[(source_date, 1)]["split"])


def bootstrap_ci(
    rows: list[dict[str, object]],
    model_col: str,
    baseline_col: str,
    metric: str,
    n: int,
    seed: int,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    by_date: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        by_date.setdefault(str(row["source_date"]), []).append(row)
    dates = np.array(sorted(by_date))
    values = []
    for _ in range(n):
        sampled_dates = rng.choice(dates, size=len(dates), replace=True)
        diffs = []
        for date in sampled_dates:
            for row in by_date[str(date)]:
                model_value = float(row[f"{model_col}_{metric}"])
                baseline_value = float(row[f"{baseline_col}_{metric}"])
                if model_value == model_value and baseline_value == baseline_value:
                    diffs.append(model_value - baseline_value)
        values.append(mean(diffs))
    arr = np.array(values, dtype="float32")
    return float(np.mean(arr)), float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))


def summarize_group(rows: list[dict[str, object]], key: str, models: list[str]) -> list[str]:
    groups: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault(str(row[key]), []).append(row)
    lines = [
        f"## By {key}",
        "",
        "| Group | Model | Rows | dMAE vs candidate | dRMSE vs candidate | dIoU15 vs candidate | Candidate MAE wins | Candidate RMSE wins | Candidate IoU wins |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group_name in sorted(groups):
        group = groups[group_name]
        for model in models:
            dmae = [float(row["candidate_mae"]) - float(row[f"{model}_mae"]) for row in group]
            drmse = [float(row["candidate_rmse"]) - float(row[f"{model}_rmse"]) for row in group]
            diou = [
                float(row["candidate_iou15"]) - float(row[f"{model}_iou15"])
                for row in group
                if float(row["candidate_iou15"]) == float(row["candidate_iou15"])
                and float(row[f"{model}_iou15"]) == float(row[f"{model}_iou15"])
            ]
            lines.append(
                f"| {group_name} | {model} | {len(group)} | {fmt(mean(dmae))} | {fmt(mean(drmse))} | {fmt(mean(diou))} | "
                f"{sum(1 for value in dmae if value < 0)}/{len(group)} | "
                f"{sum(1 for value in drmse if value < 0)}/{len(group)} | "
                f"{sum(1 for value in diou if value > 0)}/{len(diou) if diou else 0} |"
            )
    lines.append("")
    return lines


def write_summary(path: Path, rows: list[dict[str, object]], window_days: int, bootstrap_rows: list[dict[str, object]]) -> None:
    lines = [
        "# Scientific Baselines",
        "",
        f"- Candidate metrics: `{CANDIDATE_CSV}`",
        f"- Metrics: `{path.parent / 'metrics.csv'}`",
        f"- Bootstrap CI: `{path.parent / 'bootstrap_ci.csv'}`",
        f"- Climatology window: `+/-{window_days} days`",
        f"- Source dates: `{len(set(row['source_date'] for row in rows))}`",
        f"- Rows: `{len(rows)}`",
        "",
        "Negative dMAE/dRMSE means the candidate is better than the baseline. Positive dIoU15 means the candidate is better.",
        "",
        "## Baselines",
        "",
        "- `persistence`: SIC at source date.",
        "- `climatology`: mean SIC for valid day-of-year in a +/- day window, excluding the target year when possible.",
        "- `anomaly_climatology`: valid-date climatology plus source-date anomaly.",
        "- `adapter`: legacy ERA5-trained GFS adapter from the robustness report.",
        "",
    ]
    for key in ("split", "season", "horizon_days"):
        lines.extend(summarize_group(rows, key, ["persistence", "climatology", "anomaly_climatology", "adapter"]))

    lines.extend(
        [
            "## Bootstrap Confidence Intervals",
            "",
            "| Scope | Baseline | Metric | Mean delta | 95% CI low | 95% CI high |",
            "| --- | --- | --- | ---: | ---: | ---: |",
        ]
    )
    for row in bootstrap_rows:
        lines.append(
            f"| {row['scope']} | {row['baseline']} | {row['metric']} | "
            f"{fmt(float(row['mean_delta']))} | {fmt(float(row['ci_low']))} | {fmt(float(row['ci_high']))} |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-csv", type=Path, default=CANDIDATE_CSV)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--window-days", type=int, default=7)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()

    cand = candidate_lookup(args.candidate_csv)
    ds = xr.open_zarr(SIC_ZARR, consolidated=True)
    rows = []
    try:
        sic = ds["SIC"].values.astype("float32")
        mask = ds["VALID_ICE_MASK"].values.astype(bool)
        dates = [date_string(value) for value in ds.time.values]
        date_to_index = {date: idx for idx, date in enumerate(dates)}
        for (source_date, horizon), cand_row in sorted(cand.items()):
            valid_date = str(cand_row["valid_date"])
            if source_date not in date_to_index or valid_date not in date_to_index:
                continue
            source_idx = date_to_index[source_date]
            valid_idx = date_to_index[valid_date]
            source = sic[source_idx]
            target = sic[valid_idx]
            source_clim = build_climatology(sic, dates, source_date, args.window_days, int(source_date[:4]))
            valid_clim = build_climatology(sic, dates, valid_date, args.window_days, int(valid_date[:4]))
            anomaly = np.nan_to_num(source - source_clim, nan=0.0, posinf=0.0, neginf=0.0)
            anomaly_pred = np.clip(valid_clim + anomaly, 0.0, 100.0).astype("float32")

            row: dict[str, object] = {
                "source_date": source_date,
                "valid_date": valid_date,
                "horizon_days": horizon,
                "split": split_from_candidate(cand, source_date),
                "season": season(source_date),
            }
            for prefix, values in {
                "candidate": {
                    "mae": float(cand_row["candidate_mae"]),
                    "rmse": float(cand_row["candidate_rmse"]),
                    "bias": float(cand_row["candidate_bias"]),
                    "iou15": float(cand_row["candidate_iou15"]),
                },
                "adapter": {
                    "mae": float(cand_row["adapter_mae"]),
                    "rmse": float(cand_row["adapter_rmse"]),
                    "bias": float(cand_row["adapter_bias"]),
                    "iou15": float(cand_row["adapter_iou15"]),
                },
                "persistence": metric_values(source, target, mask),
                "climatology": metric_values(valid_clim, target, mask),
                "anomaly_climatology": metric_values(anomaly_pred, target, mask),
            }.items():
                for key, value in values.items():
                    row[f"{prefix}_{key}"] = value
            rows.append(row)
    finally:
        ds.close()

    baselines = ["persistence", "climatology", "anomaly_climatology", "adapter"]
    bootstrap_rows: list[dict[str, object]] = []
    scopes = {"all": rows, "test": [row for row in rows if row["split"] == "test"]}
    for scope_name, scope_rows in scopes.items():
        for baseline in baselines:
            for metric in ("mae", "rmse", "iou15"):
                mean_delta, ci_low, ci_high = bootstrap_ci(
                    scope_rows, "candidate", baseline, metric, args.bootstrap, seed=42 + len(bootstrap_rows)
                )
                bootstrap_rows.append(
                    {
                        "scope": scope_name,
                        "baseline": baseline,
                        "metric": metric,
                        "mean_delta": mean_delta,
                        "ci_low": ci_low,
                        "ci_high": ci_high,
                    }
                )

    write_csv(args.out_dir / "metrics.csv", rows)
    write_csv(args.out_dir / "bootstrap_ci.csv", bootstrap_rows)
    write_summary(args.out_dir / "summary.md", rows, args.window_days, bootstrap_rows)
    print(f"summary={args.out_dir / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
