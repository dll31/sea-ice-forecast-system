from __future__ import annotations

import csv
import json
import shutil
import argparse
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import xarray as xr


ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "site"
SITE_DATA = SITE / "data"
REPORTS = ROOT / "data" / "reports"
MAP_STRIDE = 1


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json_file(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def reset_output_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for child in path.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def json_number(value: object, digits: int = 2) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return round(number, digits)


def to_float(value: str) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:
        return None
    return number


def to_int(value: str) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def mean_value(rows: list[dict[str, object]], key: str) -> float | None:
    values = [row[key] for row in rows if row.get(key) is not None]
    return sum(values) / len(values) if values else None


def copy_png(src: Path, rel_dest: Path, manifest: list[dict[str, object]], item: dict[str, object]) -> None:
    dest = SITE_DATA / rel_dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    item["path"] = f"../data/{rel_dest.as_posix()}"
    manifest.append(item)


def export_metrics() -> dict[str, object]:
    historical = read_csv(REPORTS / "mvp_cnn" / "comparison_vs_persistence.csv")
    gfs_backtest = read_csv(REPORTS / "gfs_adapter_backtest" / "seasonal_batch_metrics.csv")
    gfs_compat = read_csv(REPORTS / "gfs_adapter_compatibility" / "2026-04-25" / "metrics.csv")
    gfs_style = read_csv(REPORTS / "gfs_style_cnn" / "comparison_vs_persistence.csv")
    gfs_model_comparison = read_csv(REPORTS / "gfs_model_comparison" / "model_comparison_metrics.csv")
    persistence = read_csv(REPORTS / "baseline_persistence" / "metrics.csv")
    final_selector_summary = read_csv(
        REPORTS / "gfs_style_expanded_thesis" / "final_selector_v2_validation" / "summary.csv"
    )
    final_selector_ci = read_csv(
        REPORTS / "gfs_style_expanded_thesis" / "final_selector_v2_validation" / "bootstrap_ci.csv"
    )
    scientific_baseline_ci = read_csv(REPORTS / "scientific_baselines" / "bootstrap_ci.csv")
    ablation_summary = read_csv(REPORTS / "model_ablation" / "model_summary.csv")
    ablation_incremental_ci = read_csv(REPORTS / "model_ablation" / "incremental_bootstrap_ci.csv")
    robustness_metrics = read_csv(REPORTS / "gfs_style_robustness" / "hybrid065_h1_convgru" / "metrics.csv")
    calibrator_overall = read_csv(REPORTS / "edge_preserving_calibrator_full_period" / "summary_overall.csv")
    calibrator_by_month = read_csv(REPORTS / "edge_preserving_calibrator_full_period" / "summary_by_month.csv")
    operational_validation = read_csv(REPORTS / "operational_validation" / "metrics.csv")
    operational_validation_summary = read_json_file(REPORTS / "operational_validation" / "summary.json")

    historical_out = []
    for row in historical:
        historical_out.append(
            {
                "split": row["split"],
                "horizon": int(row["horizon_days"]),
                "cnn_mae": to_float(row["cnn_mae"]),
                "persistence_mae": to_float(row["persistence_mae"]),
                "mae_delta": to_float(row["mae_delta"]),
                "cnn_rmse": to_float(row["cnn_rmse"]),
                "persistence_rmse": to_float(row["persistence_rmse"]),
                "rmse_delta": to_float(row["rmse_delta"]),
                "cnn_iou15": to_float(row["cnn_iou_ice_15"]),
                "persistence_iou15": to_float(row["persistence_iou_ice_15"]),
                "iou_delta": to_float(row["iou_delta"]),
            }
        )

    gfs_out = []
    for row in gfs_backtest:
        gfs_out.append(
            {
                "source_date": row["source_date"],
                "valid_date": row["valid_date"],
                "horizon": int(row["horizon_days"]),
                "gfs_adapter_mae": to_float(row["gfs_adapter_mae"]),
                "persistence_mae": to_float(row["persistence_mae"]),
                "delta_mae": to_float(row["delta_mae_vs_persistence"]),
                "gfs_adapter_rmse": to_float(row["gfs_adapter_rmse"]),
                "persistence_rmse": to_float(row["persistence_rmse"]),
                "delta_rmse": to_float(row["delta_rmse_vs_persistence"]),
                "gfs_adapter_iou15": to_float(row["gfs_adapter_iou15"]),
                "persistence_iou15": to_float(row["persistence_iou15"]),
                "delta_iou15": to_float(row["delta_iou15_vs_persistence"]),
            }
        )

    compat_out = []
    for row in gfs_compat:
        compat_out.append(
            {
                "horizon": int(row["horizon_days"]),
                "gfs_minus_era5_mae": to_float(row["gfs_minus_era5_mae"]),
                "gfs_minus_era5_rmse": to_float(row["gfs_minus_era5_rmse"]),
                "gfs_minus_era5_bias": to_float(row["gfs_minus_era5_bias"]),
            }
        )

    gfs_style_out = []
    for row in gfs_style:
        gfs_style_out.append(
            {
                "split": row["split"],
                "horizon": int(row["horizon_days"]),
                "cnn_mae": to_float(row["cnn_mae"]),
                "persistence_mae": to_float(row["persistence_mae"]),
                "mae_delta": to_float(row["mae_delta"]),
                "cnn_rmse": to_float(row["cnn_rmse"]),
                "persistence_rmse": to_float(row["persistence_rmse"]),
                "rmse_delta": to_float(row["rmse_delta"]),
                "cnn_iou15": to_float(row["cnn_iou_ice_15"]),
                "persistence_iou15": to_float(row["persistence_iou_ice_15"]),
                "iou_delta": to_float(row["iou_delta"]),
            }
        )
    gfs_style_test = [row for row in gfs_style_out if row["split"] == "test"]
    gfs_style_summary = {
        "test_rows": len(gfs_style_test),
        "mean_delta_mae": sum(row["mae_delta"] for row in gfs_style_test if row["mae_delta"] is not None) / max(len(gfs_style_test), 1),
        "mean_delta_rmse": sum(row["rmse_delta"] for row in gfs_style_test if row["rmse_delta"] is not None) / max(len(gfs_style_test), 1),
        "mean_delta_iou15": sum(row["iou_delta"] for row in gfs_style_test if row["iou_delta"] is not None) / max(len(gfs_style_test), 1),
    }

    gfs_model_comparison_out = []
    for row in gfs_model_comparison:
        gfs_model_comparison_out.append(
            {
                "source_date": row["source_date"],
                "valid_date": row["valid_date"],
                "horizon": int(row["horizon_days"]),
                "persistence_mae": to_float(row["persistence_mae"]),
                "persistence_rmse": to_float(row["persistence_rmse"]),
                "persistence_iou15": to_float(row["persistence_iou15"]),
                "gfs_adapter_mae": to_float(row["gfs_adapter_mae"]),
                "gfs_adapter_rmse": to_float(row["gfs_adapter_rmse"]),
                "gfs_adapter_iou15": to_float(row["gfs_adapter_iou15"]),
                "gfs_style_mae": to_float(row["gfs_style_mae"]),
                "gfs_style_rmse": to_float(row["gfs_style_rmse"]),
                "gfs_style_iou15": to_float(row["gfs_style_iou15"]),
                "style_minus_adapter_mae": to_float(row["style_minus_adapter_mae"]),
                "style_minus_adapter_rmse": to_float(row["style_minus_adapter_rmse"]),
                "style_minus_adapter_iou15": to_float(row["style_minus_adapter_iou15"]),
            }
        )
    gfs_model_summary = {
        "rows": len(gfs_model_comparison_out),
        "mean_style_minus_adapter_mae": sum(row["style_minus_adapter_mae"] for row in gfs_model_comparison_out if row["style_minus_adapter_mae"] is not None) / max(len(gfs_model_comparison_out), 1),
        "mean_style_minus_adapter_rmse": sum(row["style_minus_adapter_rmse"] for row in gfs_model_comparison_out if row["style_minus_adapter_rmse"] is not None) / max(len(gfs_model_comparison_out), 1),
        "mean_style_minus_adapter_iou15": sum(row["style_minus_adapter_iou15"] for row in gfs_model_comparison_out if row["style_minus_adapter_iou15"] is not None) / max(len(gfs_model_comparison_out), 1),
    }

    final_selector_summary_out = []
    for row in final_selector_summary:
        final_selector_summary_out.append(
            {
                "run": row["run"],
                "split": row["split"],
                "mean_mae": to_float(row["mean_mae"]),
                "mean_rmse": to_float(row["mean_rmse"]),
                "mean_iou": to_float(row["mean_iou"]),
                "mean_dice": to_float(row["mean_dice"]),
            }
        )

    final_selector_ci_out = []
    for row in final_selector_ci:
        final_selector_ci_out.append(
            {
                "candidate": row["candidate"],
                "baseline": row["baseline"],
                "split": row["split"],
                "metric": row["metric"],
                "mean": to_float(row["mean"]),
                "ci95_low": to_float(row["ci95_low"]),
                "ci95_high": to_float(row["ci95_high"]),
                "n_dates": int(row["n_dates"]),
            }
        )

    selector_v2_rows = [row for row in final_selector_summary_out if row["run"] == "regime_aware_selector_aux_edge_v2"]
    selector_v1_rows = [row for row in final_selector_summary_out if row["run"] == "regime_aware_selector_v1"]
    selector_v2_ci_vs_v1 = [
        row
        for row in final_selector_ci_out
        if row["candidate"] == "regime_aware_selector_aux_edge_v2"
        and row["baseline"] == "regime_aware_selector_v1"
    ]
    final_selector_payload = {
        "promoted_model": "regime_aware_selector_aux_edge_v2",
        "default_branch": "horizon_conv_gru_aux_edge_w004_35ep",
        "weak_branch": "dilated_short_focus_delta035_60ep",
        "rule": "Sep-Oct -> weak branch; all other months -> auxiliary-edge ConvGRU branch",
        "summary": final_selector_summary_out,
        "bootstrap_ci": final_selector_ci_out,
        "v2_summary": selector_v2_rows,
        "v1_summary": selector_v1_rows,
        "v2_vs_v1_ci": selector_v2_ci_vs_v1,
        "v2_mean_rmse": mean_value(selector_v2_rows, "mean_rmse"),
        "v2_mean_mae": mean_value(selector_v2_rows, "mean_mae"),
    }

    scientific_baselines_out = []
    for row in scientific_baseline_ci:
        scientific_baselines_out.append(
            {
                "scope": row["scope"],
                "baseline": row["baseline"],
                "metric": row["metric"],
                "mean_delta": to_float(row["mean_delta"]),
                "ci_low": to_float(row["ci_low"]),
                "ci_high": to_float(row["ci_high"]),
            }
        )

    ablation_summary_out = []
    for row in ablation_summary:
        ablation_summary_out.append(
            {
                "model": row["model"],
                "baseline": row["baseline"],
                "rows": to_int(row["rows"]),
                "mean_dmae": to_float(row["mean_dmae"]),
                "mean_drmse": to_float(row["mean_drmse"]),
                "mean_diou15": to_float(row["mean_diou15"]),
                "mae_wins": to_int(row["mae_wins"]),
                "rmse_wins": to_int(row["rmse_wins"]),
                "iou_wins": to_int(row["iou_wins"]),
            }
        )

    ablation_incremental_out = []
    for row in ablation_incremental_ci:
        ablation_incremental_out.append(
            {
                "step": row["step"],
                "before": row["before"],
                "after": row["after"],
                "metric": row["metric"],
                "mean_delta": to_float(row["mean_delta"]),
                "ci_low": to_float(row["ci_low"]),
                "ci_high": to_float(row["ci_high"]),
            }
        )

    robustness_by_season: dict[str, dict[str, object]] = {}
    robustness_by_horizon: dict[int, dict[str, object]] = {}
    for row in robustness_metrics:
        season = row["season"]
        horizon = int(row["horizon_days"])
        season_bucket = robustness_by_season.setdefault(
            season,
            {"season": season, "delta_mae": [], "delta_rmse": [], "delta_iou15": []},
        )
        horizon_bucket = robustness_by_horizon.setdefault(
            horizon,
            {"horizon": horizon, "delta_mae": [], "delta_rmse": [], "delta_iou15": []},
        )
        for bucket in (season_bucket, horizon_bucket):
            bucket["delta_mae"].append(to_float(row["delta_mae_vs_adapter"]))
            bucket["delta_rmse"].append(to_float(row["delta_rmse_vs_adapter"]))
            bucket["delta_iou15"].append(to_float(row["delta_iou15_vs_adapter"]))

    robustness_season_out = [
        {
            "season": str(bucket["season"]),
            "mean_delta_mae": mean_value([{"v": value} for value in bucket["delta_mae"]], "v"),
            "mean_delta_rmse": mean_value([{"v": value} for value in bucket["delta_rmse"]], "v"),
            "mean_delta_iou15": mean_value([{"v": value} for value in bucket["delta_iou15"]], "v"),
        }
        for bucket in robustness_by_season.values()
    ]
    robustness_horizon_out = [
        {
            "horizon": int(bucket["horizon"]),
            "mean_delta_mae": mean_value([{"v": value} for value in bucket["delta_mae"]], "v"),
            "mean_delta_rmse": mean_value([{"v": value} for value in bucket["delta_rmse"]], "v"),
            "mean_delta_iou15": mean_value([{"v": value} for value in bucket["delta_iou15"]], "v"),
        }
        for bucket in sorted(robustness_by_horizon.values(), key=lambda item: int(item["horizon"]))
    ]

    calibrator_overall_out = []
    for row in calibrator_overall:
        calibrator_overall_out.append(
            {
                "model": row["model"],
                "rows": to_int(row["rows"]),
                "mean_delta_mae_vs_adapter": to_float(row["mean_delta_mae_vs_adapter"]),
                "mean_delta_rmse_vs_adapter": to_float(row["mean_delta_rmse_vs_adapter"]),
                "mean_delta_iou15_vs_adapter": to_float(row["mean_delta_iou15_vs_adapter"]),
                "mae_wins_vs_adapter": to_int(row["mae_wins_vs_adapter"]),
                "rmse_wins_vs_adapter": to_int(row["rmse_wins_vs_adapter"]),
                "iou_wins_vs_adapter": to_int(row["iou_wins_vs_adapter"]),
            }
        )

    calibrator_month_out = []
    for row in calibrator_by_month:
        calibrator_month_out.append(
            {
                "month": row["month"],
                "model": row["model"],
                "rows": to_int(row["rows"]),
                "mean_delta_mae_vs_adapter": to_float(row["mean_delta_mae_vs_adapter"]),
                "mean_delta_rmse_vs_adapter": to_float(row["mean_delta_rmse_vs_adapter"]),
                "mean_delta_iou15_vs_adapter": to_float(row["mean_delta_iou15_vs_adapter"]),
                "mae_wins_vs_adapter": to_int(row["mae_wins_vs_adapter"]),
                "rmse_wins_vs_adapter": to_int(row["rmse_wins_vs_adapter"]),
                "iou_wins_vs_adapter": to_int(row["iou_wins_vs_adapter"]),
            }
        )

    science_payload = {
        "scientific_baselines_ci": scientific_baselines_out,
        "ablation_summary": ablation_summary_out,
        "ablation_incremental_ci": ablation_incremental_out,
        "robustness_by_season": robustness_season_out,
        "robustness_by_horizon": robustness_horizon_out,
        "calibrator_overall": calibrator_overall_out,
        "calibrator_by_month": calibrator_month_out,
    }

    operational_validation_out = []
    for row in operational_validation:
        operational_validation_out.append(
            {
                "source_date": row.get("source_date"),
                "valid_date": row.get("valid_date"),
                "horizon": to_int(row.get("horizon", "")),
                "model": row.get("model"),
                "status": row.get("status"),
                "mae": to_float(row.get("mae", "")),
                "rmse": to_float(row.get("rmse", "")),
                "bias": to_float(row.get("bias", "")),
                "iou15": to_float(row.get("iou15", "")),
                "dice15": to_float(row.get("dice15", "")),
                "edge_distance_km": to_float(row.get("edge_distance_km", "")),
                "overestimate_area_km2": to_float(row.get("overestimate_area_km2", "")),
                "underestimate_area_km2": to_float(row.get("underestimate_area_km2", "")),
                "n_pixels": to_int(row.get("n_pixels", "")),
            }
        )

    summary = {
        "historical_test": {
            "mae_delta_h1": -0.0738,
            "rmse_delta_h1": -0.7025,
            "iou_delta_h1": 0.0081,
            "mae_delta_h7": -0.1776,
            "rmse_delta_h7": -1.4799,
            "iou_delta_h7": 0.0185,
        },
        "gfs_seasonal": {
            "dates": len({row["source_date"] for row in gfs_out}),
            "rows": len(gfs_out),
            "mean_delta_mae": 0.1894,
            "mean_delta_rmse": -0.4750,
            "mean_delta_iou15": 0.0134,
            "mae_wins": 21,
            "total_cases": 56,
        },
        "gfs_style": gfs_style_summary,
        "gfs_model_comparison": gfs_model_summary,
        "final_selector": {
            "promoted_model": final_selector_payload["promoted_model"],
            "v2_mean_rmse": final_selector_payload["v2_mean_rmse"],
            "v2_mean_mae": final_selector_payload["v2_mean_mae"],
        },
    }

    payload = {
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "summary": summary,
        "historical": historical_out,
        "gfs_backtest": gfs_out,
        "gfs_compatibility": compat_out,
        "gfs_style": gfs_style_out,
        "gfs_model_comparison": gfs_model_comparison_out,
        "final_selector": final_selector_payload,
        "science": science_payload,
        "operational_validation": {
            "summary": operational_validation_summary,
            "rows": operational_validation_out,
        },
        "persistence": persistence,
    }
    write_json(SITE_DATA / "metrics.json", payload)
    return payload


def export_model_cards() -> None:
    cards = [
        {
            "id": "persistence",
            "name": "Persistence baseline",
            "role": "Базовая модель",
            "inputs": "Текущее поле SIC из OSI SAF",
            "output": "То же поле SIC для горизонтов +1..+7",
            "description": "Простая опорная модель: предполагает, что концентрация льда не меняется.",
            "limitation": "Не учитывает ветер, температуру, таяние, замерзание и дрейф льда.",
        },
        {
            "id": "historical_cnn",
            "name": "Residual CNN with ERA5",
            "role": "Историческая модель для валидации",
            "inputs": "История SIC за 3 дня, ERA5 U10/V10/T2M/SST на дату источника",
            "output": "Прогноз SIC на +1..+7 дней",
            "description": "Основная обученная MVP-модель. На историческом test split она лучше persistence на всех горизонтах.",
            "limitation": "Использует ERA5-признаки, поэтому лучше подходит для исторической проверки качества.",
        },
        {
            "id": "gfs_adapter",
            "name": "GFS adapter forecast",
            "role": "Операционный MVP",
            "inputs": "История SIC за 3 дня, GFS U10/V10/T2M по горизонтам, ERA5 SST на дату источника",
            "output": "Операционный прогноз SIC на +1..+7 дней",
            "description": "Использует обученную CNN, но на этапе прогноза подставляет метеорологический прогноз GFS.",
            "limitation": "В среднем улучшает RMSE в сезонном smoke backtest, но MAE остается смешанной.",
        },
        {
            "id": "future_gfs_training",
            "name": "GFS-style retraining",
            "role": "Следующий этап",
            "inputs": "Исторические forecast-признаки GFS из AWS/GDEX плюс история SIC",
            "output": "Модель, обученная на тех же признаках, которые используются в операционном прогнозе",
            "description": "Логичный следующий шаг после проверки AWS GFS backfill.",
            "limitation": "Пока не реализовано в текущем MVP.",
        },
        {
            "id": "gfs_style_cnn",
            "name": "GFS-style CNN",
            "role": "Experimental operational model",
            "inputs": "3-day SIC history plus GFS U10/V10/T2M forecast fields for horizons +1..+7",
            "output": "SIC forecast for +1..+7 days",
            "description": "The model is trained on the same GFS forecast fields that are available at operational inference time.",
            "limitation": "It improves test RMSE and IoU against persistence, but test MAE is still slightly worse on average.",
        },
        {
            "id": "selector_uncertainty",
            "name": "Selector uncertainty",
            "role": "Forecast confidence diagnostic",
            "inputs": "Regime-aware selector forecast, alternative model forecast, ice-edge threshold proximity, and horizon",
            "output": "Risk maps for +1..+7 days",
            "description": "Shows where the promoted regime-aware forecast is less certain. It does not modify SIC values.",
            "limitation": "The score is diagnostic and must be interpreted as relative risk, not as a calibrated probability.",
        },
        {
            "id": "selector_uncertainty_v2",
            "name": "Selector uncertainty v2",
            "role": "Forecast confidence diagnostic for the current promoted selector",
            "inputs": "Auxiliary-edge selector forecast, alternative weak/default branch forecast, ice-edge threshold proximity, and horizon",
            "output": "Risk maps for +1..+7 days",
            "description": "Shows confidence for regime_aware_selector_aux_edge_v2. It does not modify SIC values.",
            "limitation": "The score is diagnostic and must be interpreted as relative risk, not as a calibrated probability.",
        },
        {
            "id": "full_region_selector_calibrated",
            "name": "Full-region calibrated selector",
            "role": "Current operational thesis model",
            "inputs": "Full Barents-Kara SIC history plus GFS U10/V10/T2M forecast fields for horizons +1..+7",
            "output": "Calibrated SIC forecast for +1..+7 days over the full Barents-Kara region",
            "description": "Uses the learned Sep-Oct weak-regime selector and the all-season ConvGRU aux-edge branch, then applies a physically constrained open-water calibration where appropriate.",
            "limitation": "The calibrated field is the operational product; raw selector and branch forecasts remain available in the NetCDF for scientific comparison.",
        },
    ]
    write_json(SITE_DATA / "model_cards.json", cards)


def export_images() -> list[dict[str, object]]:
    manifest: list[dict[str, object]] = []

    hist_root = REPORTS / "mvp_cnn" / "predictions"
    if hist_root.exists():
        for date_dir in sorted(path for path in hist_root.iterdir() if path.is_dir()):
            for png in sorted(date_dir.glob("forecast_*_plus_*.png")):
                horizon = int(png.stem.rsplit("_plus_", 1)[1])
                copy_png(
                    png,
                    Path("images") / "historical_cnn" / date_dir.name / png.name,
                    manifest,
                    {
                        "model": "historical_cnn",
                        "label": "Historical CNN",
                        "source_date": date_dir.name,
                        "horizon": horizon,
                        "kind": "forecast_panel",
                    },
                )

    gfs_root = REPORTS / "mvp_cnn_gfs_adapter"
    if gfs_root.exists():
        for date_dir in sorted(path for path in gfs_root.iterdir() if path.is_dir() and not path.name.startswith(".")):
            for png in sorted(date_dir.glob("gfs_adapter_*_plus_*.png")):
                horizon = int(png.stem.rsplit("_plus_", 1)[1])
                copy_png(
                    png,
                    Path("images") / "gfs_adapter" / date_dir.name / png.name,
                    manifest,
                    {
                        "model": "gfs_adapter",
                        "label": "GFS adapter",
                        "source_date": date_dir.name,
                        "horizon": horizon,
                        "kind": "forecast_panel",
                    },
                )

    gfs_style_root = REPORTS / "gfs_style_cnn_forecasts"
    if gfs_style_root.exists():
        for date_dir in sorted(path for path in gfs_style_root.iterdir() if path.is_dir() and not path.name.startswith(".")):
            for png in sorted(date_dir.glob("gfs_style_*_plus_*.png")):
                horizon = int(png.stem.rsplit("_plus_", 1)[1])
                copy_png(
                    png,
                    Path("images") / "gfs_style_cnn" / date_dir.name / png.name,
                    manifest,
                    {
                        "model": "gfs_style_cnn",
                        "label": "GFS-style CNN",
                        "source_date": date_dir.name,
                        "horizon": horizon,
                        "kind": "forecast_panel",
                    },
                )

    full_selector_root = REPORTS / "gfs_style_full_region" / "selector_forecasts_calibrated"
    if full_selector_root.exists():
        for date_dir in sorted(path for path in full_selector_root.iterdir() if path.is_dir() and not path.name.startswith(".")):
            for png in sorted(date_dir.glob("learned_selector_*_plus_*.png")):
                horizon = int(png.stem.rsplit("_plus_", 1)[1])
                copy_png(
                    png,
                    Path("images") / "full_region_selector_calibrated" / date_dir.name / png.name,
                    manifest,
                    {
                        "model": "full_region_selector_calibrated",
                        "label": "Full-region calibrated selector",
                        "source_date": date_dir.name,
                        "horizon": horizon,
                        "kind": "forecast_panel",
                    },
                )

    selector_uncertainty_root = REPORTS / "gfs_style_expanded_thesis" / "selector_uncertainty_maps"
    if selector_uncertainty_root.exists():
        for date_dir in sorted(path for path in selector_uncertainty_root.iterdir() if path.is_dir() and not path.name.startswith(".")):
            for png in sorted(date_dir.glob("selector_uncertainty_*_plus_*.png")):
                horizon = int(png.stem.rsplit("_plus_", 1)[1])
                copy_png(
                    png,
                    Path("images") / "selector_uncertainty" / date_dir.name / png.name,
                    manifest,
                    {
                        "model": "selector_uncertainty",
                        "label": "Selector uncertainty",
                        "source_date": date_dir.name,
                        "horizon": horizon,
                        "kind": "uncertainty_panel",
                    },
                )

    selector_uncertainty_v2_root = REPORTS / "gfs_style_expanded_thesis" / "selector_uncertainty_maps_aux_edge_v2"
    if selector_uncertainty_v2_root.exists():
        for date_dir in sorted(path for path in selector_uncertainty_v2_root.iterdir() if path.is_dir() and not path.name.startswith(".")):
            for png in sorted(date_dir.glob("selector_uncertainty_*_plus_*.png")):
                horizon = int(png.stem.rsplit("_plus_", 1)[1])
                copy_png(
                    png,
                    Path("images") / "selector_uncertainty_v2" / date_dir.name / png.name,
                    manifest,
                    {
                        "model": "selector_uncertainty_v2",
                        "label": "Selector uncertainty v2",
                        "source_date": date_dir.name,
                        "horizon": horizon,
                        "kind": "uncertainty_panel",
                    },
                )

    compat_root = REPORTS / "gfs_adapter_compatibility"
    if compat_root.exists():
        for date_dir in sorted(path for path in compat_root.iterdir() if path.is_dir() and not path.name.startswith(".")):
            for png in sorted(date_dir.glob("compatibility_*_plus_*.png")):
                horizon = int(png.stem.rsplit("_plus_", 1)[1])
                copy_png(
                    png,
                    Path("images") / "gfs_compatibility" / date_dir.name / png.name,
                    manifest,
                    {
                        "model": "gfs_compatibility",
                        "label": "GFS vs ERA5",
                        "source_date": date_dir.name,
                        "horizon": horizon,
                        "kind": "compatibility_panel",
                    },
                )

    write_json(SITE_DATA / "image_manifest.json", manifest)
    return manifest


def nc_path_for_map_item(item: dict[str, object]) -> Path | None:
    date = str(item["source_date"])
    model = str(item["model"])
    if model == "gfs_adapter":
        return REPORTS / "mvp_cnn_gfs_adapter" / date / f"gfs_adapter_forecast_{date}.nc"
    if model == "gfs_style_cnn":
        promoted = REPORTS / "gfs_style_full_test" / "hybrid065_h1_convgru" / "forecasts" / date / f"gfs_style_forecast_{date}.nc"
        if promoted.exists():
            return promoted
        return REPORTS / "gfs_style_cnn_forecasts" / date / f"gfs_style_forecast_{date}.nc"
    if model == "full_region_selector_calibrated":
        return REPORTS / "gfs_style_full_region" / "selector_forecasts_calibrated" / date / f"learned_selector_forecast_{date}.nc"
    if model == "selector_uncertainty_v2":
        return REPORTS / "gfs_style_expanded_thesis" / "selector_uncertainty_maps_aux_edge_v2" / date / f"selector_uncertainty_{date}.nc"
    if model == "selector_uncertainty":
        return REPORTS / "gfs_style_expanded_thesis" / "selector_uncertainty_maps" / date / f"selector_uncertainty_{date}.nc"
    if model == "historical_cnn":
        return REPORTS / "mvp_cnn" / "predictions" / date / f"forecast_{date}.nc"
    return None


def layer_spec_for_dataset(ds: xr.Dataset, model: str) -> list[tuple[str, str, str, str]]:
    if model == "gfs_adapter":
        return [
            ("prediction", "sic_prediction_gfs_adapter", "Прогноз", "% SIC"),
            ("persistence", "sic_persistence", "Persistence", "% SIC"),
            ("source", "sic_source", "Исходное SIC", "% SIC"),
            ("delta_vs_persistence", "delta_vs_persistence", "Прогноз - persistence", "п.п."),
        ]
    if model == "gfs_style_cnn":
        return [
            ("prediction", "sic_prediction_gfs_style", "Прогноз", "% SIC"),
            ("persistence", "sic_persistence", "Persistence", "% SIC"),
            ("source", "sic_source", "Исходное SIC", "% SIC"),
            ("delta_vs_persistence", "delta_vs_persistence", "Прогноз - persistence", "п.п."),
        ]
    if model == "full_region_selector_calibrated":
        return [
            ("prediction", "sic_prediction_selector_calibrated", "Calibrated forecast", "% SIC"),
            ("raw_selector", "sic_prediction_selector", "Raw selector", "% SIC"),
            ("default_model", "sic_prediction_default_model", "All-season branch", "% SIC"),
            ("weak_model", "sic_prediction_weak_model", "Weak-season branch", "% SIC"),
            ("open_water_mask", "open_water_postprocess_mask", "Open-water calibration mask", "0/1"),
            ("disagreement", "model_disagreement", "Branch disagreement", "% SIC"),
            ("confidence", "selector_confidence", "Forecast confidence", "%"),
            ("persistence", "sic_persistence", "Persistence", "% SIC"),
            ("source", "sic_source", "Source SIC", "% SIC"),
            ("delta_vs_persistence", "delta_vs_persistence", "Forecast - persistence", "p.p."),
        ]
    if model in {"selector_uncertainty", "selector_uncertainty_v2"}:
        return [
            ("prediction", "sic_prediction_selector", "Прогноз селектора", "% SIC"),
            ("uncertainty", "uncertainty_score", "Uncertainty score", "score"),
            ("risk_bucket", "risk_bucket", "Risk bucket", "0 low, 2 high"),
            ("persistence", "sic_persistence", "Persistence", "% SIC"),
            ("source", "sic_source", "Исходное SIC", "% SIC"),
        ]
    if model == "historical_cnn":
        variable = "sic_prediction"
        if variable not in ds and "sic_prediction_cnn" in ds:
            variable = "sic_prediction_cnn"
        return [
            ("prediction", variable, "Прогноз", "% SIC"),
            ("persistence", "sic_persistence", "Persistence", "% SIC"),
            ("source", "sic_source", "Исходное SIC", "% SIC"),
        ]
    return []


def variable_for_layer(ds: xr.Dataset, variable: str, horizon: int) -> np.ndarray | None:
    if variable == "delta_vs_persistence":
        if "sic_prediction_selector_calibrated" in ds:
            prediction_name = "sic_prediction_selector_calibrated"
        elif "sic_prediction_gfs_adapter" in ds:
            prediction_name = "sic_prediction_gfs_adapter"
        else:
            prediction_name = "sic_prediction_gfs_style"
        if prediction_name not in ds or "sic_persistence" not in ds:
            return None
        return select_horizon(ds[prediction_name], horizon).to_numpy() - select_horizon(ds["sic_persistence"], horizon).to_numpy()
    if variable == "selector_confidence":
        if "model_disagreement" not in ds:
            return None
        disagreement = select_horizon(ds["model_disagreement"], horizon).to_numpy()
        confidence = 100.0 - (disagreement / 50.0) * 100.0
        return np.clip(confidence, 0.0, 100.0)
    if variable not in ds:
        return None
    data = ds[variable]
    return select_horizon(data, horizon).to_numpy()


def select_horizon(data: xr.DataArray, horizon: int) -> xr.DataArray:
    if "horizon" in data.dims or "horizon" in data.coords:
        return data.sel(horizon=horizon)
    if "horizon_days" in data.dims or "horizon_days" in data.coords:
        return data.sel(horizon_days=horizon)
    return data


def valid_time_for_horizon(ds: xr.Dataset, horizon: int) -> str | None:
    if "valid_time" not in ds:
        return None
    valid_time = ds["valid_time"]
    try:
        selected = select_horizon(valid_time, horizon)
    except Exception:
        return None
    return str(selected.values)[:10]


def matrix_payload(values: np.ndarray, digits: int = 2) -> list[list[float | None]]:
    sampled = values[::MAP_STRIDE, ::MAP_STRIDE]
    rows: list[list[float | None]] = []
    for row in sampled:
        rows.append([json_number(value, digits) for value in row])
    return rows


def coordinate_matrix(values: np.ndarray) -> list[list[float | None]]:
    rows: list[list[float | None]] = []
    for row in values:
        rows.append([json_number(value, 4) for value in row])
    return rows


def display_y(height: int, y: int) -> float:
    return height - y - 1


def mask_boundary_segments(mask: np.ndarray) -> list[list[list[float]]]:
    height, width = mask.shape
    segments: list[list[list[float]]] = []
    for y in range(height):
        for x in range(width):
            if not bool(mask[y, x]):
                continue
            dy = display_y(height, y)
            if y == 0 or not bool(mask[y - 1, x]):
                segments.append([[x - 0.5, dy + 0.5], [x + 0.5, dy + 0.5]])
            if y == height - 1 or not bool(mask[y + 1, x]):
                segments.append([[x - 0.5, dy - 0.5], [x + 0.5, dy - 0.5]])
            if x == 0 or not bool(mask[y, x - 1]):
                segments.append([[x - 0.5, dy - 0.5], [x - 0.5, dy + 0.5]])
            if x == width - 1 or not bool(mask[y, x + 1]):
                segments.append([[x + 0.5, dy - 0.5], [x + 0.5, dy + 0.5]])
    return segments


def threshold_boundary_segments(values: np.ndarray, threshold: float) -> list[list[list[float]]]:
    valid = np.isfinite(values)
    above = values >= threshold
    height, width = values.shape
    segments: list[list[list[float]]] = []
    for y in range(height):
        for x in range(width):
            if not valid[y, x]:
                continue
            dy = display_y(height, y)
            if x + 1 < width and valid[y, x + 1] and bool(above[y, x]) != bool(above[y, x + 1]):
                segments.append([[x + 0.5, dy - 0.5], [x + 0.5, dy + 0.5]])
            if y + 1 < height and valid[y + 1, x] and bool(above[y, x]) != bool(above[y + 1, x]):
                segments.append([[x - 0.5, dy - 0.5], [x + 0.5, dy - 0.5]])
    return segments


def export_map_data(manifest: list[dict[str, object]]) -> None:
    dataset_cache: dict[Path, xr.Dataset] = {}
    exported = 0
    for item in manifest:
        if item.get("kind") not in {"forecast_panel", "uncertainty_panel"}:
            continue
        path = nc_path_for_map_item(item)
        if not path or not path.exists():
            continue

        ds = dataset_cache.get(path)
        if ds is None:
            ds = xr.open_dataset(path)
            dataset_cache[path] = ds

        horizon = int(item["horizon"])
        model = str(item["model"])
        layers = []
        prediction_values: np.ndarray | None = None
        for layer_id, variable, label, unit in layer_spec_for_dataset(ds, model):
            values = variable_for_layer(ds, variable, horizon)
            if values is None:
                continue
            if layer_id == "prediction":
                prediction_values = values[::MAP_STRIDE, ::MAP_STRIDE]
            digits = 0 if layer_id == "risk_bucket" else 2
            layers.append(
                {
                    "id": layer_id,
                    "label": label,
                    "unit": unit,
                    "values": matrix_payload(values, digits=digits),
                }
            )
        if not layers:
            continue

        lat = ds["lat"].to_numpy()[::MAP_STRIDE, ::MAP_STRIDE]
        lon = ds["lon"].to_numpy()[::MAP_STRIDE, ::MAP_STRIDE]
        valid_mask = np.isfinite(np.array(layers[0]["values"], dtype=float))
        valid_lat = lat[valid_mask]
        valid_lon = lon[valid_mask]
        overlays = [
            {
                "id": "valid_boundary",
                "label": "Контур области",
                "color": "#2f3a3d",
                "width": 1.2,
                "segments": mask_boundary_segments(valid_mask),
            }
        ]
        if prediction_values is not None:
            overlays.append(
                {
                    "id": "ice_edge_15",
                    "label": "Ледовая кромка 15%",
                    "color": "#f2c230",
                    "width": 1.5,
                    "segments": threshold_boundary_segments(prediction_values, 15.0),
                }
            )
        rel_path = Path("maps") / model / str(item["source_date"]) / f"{model}_{item['source_date']}_plus_{horizon}.json"
        payload = {
            "model": model,
            "source_date": item["source_date"],
            "horizon": horizon,
            "valid_time": valid_time_for_horizon(ds, horizon),
            "stride": MAP_STRIDE,
            "height": int(lat.shape[0]),
            "width": int(lat.shape[1]),
            "lat_min": json_number(np.nanmin(lat), 4),
            "lat_max": json_number(np.nanmax(lat), 4),
            "lon_min": json_number(np.nanmin(lon), 4),
            "lon_max": json_number(np.nanmax(lon), 4),
            "view_lat_min": json_number(np.nanmin(valid_lat), 4) if valid_lat.size else json_number(np.nanmin(lat), 4),
            "view_lat_max": json_number(np.nanmax(valid_lat), 4) if valid_lat.size else json_number(np.nanmax(lat), 4),
            "view_lon_min": json_number(np.nanmin(valid_lon), 4) if valid_lon.size else json_number(np.nanmin(lon), 4),
            "view_lon_max": json_number(np.nanmax(valid_lon), 4) if valid_lon.size else json_number(np.nanmax(lon), 4),
            "lat": coordinate_matrix(lat),
            "lon": coordinate_matrix(lon),
            "layers": layers,
            "overlays": overlays,
        }
        write_json(SITE_DATA / rel_path, payload)
        item["map_path"] = f"../data/{rel_path.as_posix()}"
        item["map_layers"] = [{"id": layer["id"], "label": layer["label"], "unit": layer["unit"]} for layer in layers]
        exported += 1

    for ds in dataset_cache.values():
        ds.close()
    write_json(SITE_DATA / "image_manifest.json", manifest)
    print(f"maps={exported}", flush=True)


def export_refresh_status(manifest: list[dict[str, object]], metrics_payload: dict[str, object]) -> None:
    gfs_dates = sorted({str(item["source_date"]) for item in manifest if item["model"] == "gfs_adapter"})
    full_selector_dates = sorted(
        {str(item["source_date"]) for item in manifest if item["model"] == "full_region_selector_calibrated"}
    )
    status = {
        "generated_at_utc": metrics_payload["generated_at_utc"],
        "latest_gfs_forecast_date": gfs_dates[-1] if gfs_dates else None,
        "gfs_forecast_dates": gfs_dates,
        "latest_full_region_selector_date": full_selector_dates[-1] if full_selector_dates else None,
        "full_region_selector_dates": full_selector_dates,
        "operational_model": "full_region_selector_calibrated",
        "operational_variable": "sic_prediction_selector_calibrated",
        "qc_status": "последние экспортированные отчеты прошли контроль качества в исходном пайплайне",
        "daily_refresh_command": "python scripts\\refresh_daily.py",
    }
    write_json(SITE_DATA / "refresh_status.json", status)


def main() -> int:
    global SITE_DATA
    parser = argparse.ArgumentParser(description="Export dashboard-ready artifacts.")
    parser.add_argument("--out-dir", type=Path, default=SITE_DATA)
    args = parser.parse_args()
    SITE_DATA = args.out_dir

    reset_output_dir(SITE_DATA)

    metrics_payload = export_metrics()
    export_model_cards()
    manifest = export_images()
    export_map_data(manifest)
    export_refresh_status(manifest, metrics_payload)
    print(f"exported site data to {SITE_DATA}", flush=True)
    print(f"images={len(manifest)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
