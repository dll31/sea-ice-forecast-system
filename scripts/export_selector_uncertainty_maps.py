from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

ROOT = Path(".")
MPL_CONFIG_DIR = ROOT / "data" / "reports" / "gfs_style_expanded_thesis" / "selector_uncertainty_maps" / ".matplotlib"
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR.resolve()))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import xarray as xr

from evaluate_selector_uncertainty import is_weak_month, risk_bucket, uncertainty_score
from predict_gfs_style_cnn import build_feature_tensor, canonical_feature_set, date_string, find_time_index, load_model, masked
from train_mvp_cnn import DEFAULT_SIC_HISTORY_DAYS, HORIZONS


SIC_ZARR = ROOT / "data" / "processed" / "mvp_barents_kara.zarr"
GFS_ZARR = ROOT / "data" / "processed" / "gfs_barents_kara_forecasts.zarr"
DEFAULT_WINTER_MODEL = (
    ROOT
    / "data"
    / "reports"
    / "gfs_style_expanded_thesis"
    / "horizon_conv_gru_short_focus_delta035_60ep"
    / "model.pt"
)
DEFAULT_WEAK_MODEL = (
    ROOT
    / "data"
    / "reports"
    / "gfs_style_expanded_thesis"
    / "dilated_short_focus_delta035_60ep"
    / "model.pt"
)
DEFAULT_OUT_DIR = ROOT / "data" / "reports" / "gfs_style_expanded_thesis" / "selector_uncertainty_maps"


def latest_common_date(sic_ds: xr.Dataset, gfs_ds: xr.Dataset) -> str:
    sic_dates = {date_string(value) for value in sic_ds.time.values}
    for value in reversed(gfs_ds.time.values):
        date = date_string(value)
        if date in sic_dates:
            return date
    raise ValueError("no common SIC/GFS source date found")


def collect_existing_forecast_dates(root: Path) -> list[str]:
    if not root.exists():
        return []
    return sorted(path.name for path in root.iterdir() if path.is_dir() and not path.name.startswith("."))


@torch.no_grad()
def predict_pair(
    sic_ds: xr.Dataset,
    gfs_ds: xr.Dataset,
    source_date: str,
    winter_model: torch.nn.Module,
    winter_config: dict[str, object],
    weak_model: torch.nn.Module,
    weak_config: dict[str, object],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    sic_index = find_time_index(sic_ds, source_date)
    gfs_index = find_time_index(gfs_ds, source_date)

    winter_history = int(winter_config.get("sic_history_days", DEFAULT_SIC_HISTORY_DAYS))
    weak_history = int(weak_config.get("sic_history_days", DEFAULT_SIC_HISTORY_DAYS))
    required_history = max(winter_history, weak_history)
    if sic_index < required_history - 1:
        raise ValueError(f"source date {source_date} does not have {required_history} SIC history days")

    winter_x = build_feature_tensor(
        sic_ds,
        gfs_ds,
        sic_index,
        gfs_index,
        winter_history,
        canonical_feature_set(winter_config),
        source_date,
    ).to(device)
    weak_x = build_feature_tensor(
        sic_ds,
        gfs_ds,
        sic_index,
        gfs_index,
        weak_history,
        canonical_feature_set(weak_config),
        source_date,
    ).to(device)
    winter_pred = winter_model(winter_x).cpu().numpy()[0].astype("float32") * 100.0
    weak_pred = weak_model(weak_x).cpu().numpy()[0].astype("float32") * 100.0
    return winter_pred, weak_pred, sic_index, gfs_index


def bucket_codes(score: np.ndarray) -> np.ndarray:
    labels = risk_bucket(score)
    out = np.zeros(score.shape, dtype="uint8")
    out[labels == "medium"] = 1
    out[labels == "high"] = 2
    return out


def save_netcdf(
    source_date: str,
    sic_ds: xr.Dataset,
    gfs_ds: xr.Dataset,
    sic_index: int,
    gfs_index: int,
    winter_pred: np.ndarray,
    weak_pred: np.ndarray,
    selected_pred: np.ndarray,
    scores: np.ndarray,
    buckets: np.ndarray,
    out_dir: Path,
    winter_model_path: Path,
    weak_model_path: Path,
) -> Path:
    mask = sic_ds["VALID_ICE_MASK"].values.astype(bool)
    source = sic_ds["SIC"].values[sic_index].astype("float32")
    persistence = np.stack([source.copy() for _ in HORIZONS])
    path = out_dir / f"selector_uncertainty_{source_date}.nc"
    ds = xr.Dataset(
        data_vars={
            "sic_prediction_selector": (("horizon", "y", "x"), np.stack([masked(row, mask) for row in selected_pred])),
            "sic_prediction_winter_model": (("horizon", "y", "x"), np.stack([masked(row, mask) for row in winter_pred])),
            "sic_prediction_weak_model": (("horizon", "y", "x"), np.stack([masked(row, mask) for row in weak_pred])),
            "sic_persistence": (("horizon", "y", "x"), np.stack([masked(row, mask) for row in persistence])),
            "uncertainty_score": (("horizon", "y", "x"), np.stack([masked(row, mask) for row in scores])),
            "risk_bucket": (("horizon", "y", "x"), buckets),
            "sic_source": (("y", "x"), masked(source, mask)),
        },
        coords={
            "horizon": np.array(list(HORIZONS), dtype="int16"),
            "time": np.datetime64(source_date),
            "valid_time": ("horizon", gfs_ds["valid_time"].values[gfs_index]),
            "y": sic_ds.y.values,
            "x": sic_ds.x.values,
            "lat": (("y", "x"), sic_ds.lat.values),
            "lon": (("y", "x"), sic_ds.lon.values),
        },
        attrs={
            "selected_model": "weak_model" if is_weak_month(source_date) else "winter_model",
            "winter_model_path": str(winter_model_path),
            "weak_model_path": str(weak_model_path),
            "risk_bucket_encoding": "0=low, 1=medium, 2=high",
            "uncertainty_score": "0.55*model_disagreement + 0.30*15pct_threshold_proximity + 0.15*horizon_term",
            "note": "Diagnostic uncertainty product; SIC forecast values are not modified by uncertainty.",
        },
    )
    ds.to_netcdf(path)
    return path


def draw_png(
    source: np.ndarray,
    selected: np.ndarray,
    other: np.ndarray,
    score: np.ndarray,
    bucket: np.ndarray,
    mask: np.ndarray,
    source_date: str,
    valid_date: str,
    horizon: int,
    selected_model: str,
    path: Path,
) -> None:
    high_risk = np.where(bucket == 2, 1.0, 0.0).astype("float32")
    arrays = [
        ("SIC source", masked(source, mask), "sic"),
        (f"Selector forecast ({selected_model})", masked(selected, mask), "sic"),
        ("Model disagreement", masked(np.abs(selected - other), mask), "spread"),
        ("Uncertainty score", masked(score, mask), "risk"),
        ("High-risk mask", masked(high_risk, mask), "mask"),
        ("Forecast - source", masked(selected - source, mask), "delta"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    fig.suptitle(f"Selector uncertainty: {source_date} -> {valid_date} (+{horizon}d)", fontsize=13)
    for ax, (title, arr, kind) in zip(axes.flat, arrays):
        if kind == "sic":
            im = ax.imshow(arr, origin="lower", vmin=0, vmax=100, cmap="Blues")
        elif kind == "spread":
            im = ax.imshow(arr, origin="lower", vmin=0, vmax=50, cmap="magma")
        elif kind == "risk":
            im = ax.imshow(arr, origin="lower", vmin=0, vmax=1, cmap="YlOrRd")
        elif kind == "mask":
            im = ax.imshow(arr, origin="lower", vmin=0, vmax=1, cmap="Reds")
        else:
            im = ax.imshow(arr, origin="lower", vmin=-50, vmax=50, cmap="RdBu_r")
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def write_summary(
    source_date: str,
    out_dir: Path,
    nc_path: Path,
    png_paths: list[Path],
    selected_model: str,
    scores: np.ndarray,
    buckets: np.ndarray,
    config: dict[str, object],
) -> None:
    mask = np.isfinite(scores)
    total = int(mask.sum())
    high = int(((buckets == 2) & mask).sum())
    medium = int(((buckets == 1) & mask).sum())
    low = int(((buckets == 0) & mask).sum())
    lines = [
        "# Regime-Aware Selector Uncertainty Maps",
        "",
        f"- Source date: `{source_date}`",
        f"- Selected model: `{selected_model}`",
        f"- NetCDF: `{nc_path}`",
        f"- Mean uncertainty: `{float(np.nanmean(scores)):.4f}`",
        f"- Low/medium/high cells: `{low}` / `{medium}` / `{high}` of `{total}`",
        "",
        "## PNG Panels",
        "",
        *(f"- `{path}`" for path in png_paths),
        "",
        "## Notes",
        "",
        "- This product adds confidence diagnostics to the promoted regime-aware selector.",
        "- The uncertainty layer does not change forecast SIC values.",
        "- High risk is driven by disagreement between winter/weak-regime models, proximity to the 15% ice threshold, and longer lead time.",
        "",
        "## Config",
        "",
        "```json",
        json.dumps(config, ensure_ascii=False, indent=2),
        "```",
        "",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def export_one(
    source_date: str,
    sic_ds: xr.Dataset,
    gfs_ds: xr.Dataset,
    winter_model: torch.nn.Module,
    winter_config: dict[str, object],
    weak_model: torch.nn.Module,
    weak_config: dict[str, object],
    device: torch.device,
    out_root: Path,
    winter_model_path: Path,
    weak_model_path: Path,
) -> Path:
    winter_pred, weak_pred, sic_index, gfs_index = predict_pair(
        sic_ds, gfs_ds, source_date, winter_model, winter_config, weak_model, weak_config, device
    )
    selector_is_weak = is_weak_month(source_date)
    selected_pred = weak_pred if selector_is_weak else winter_pred
    other_pred = winter_pred if selector_is_weak else weak_pred
    selected_model = "weak_model" if selector_is_weak else "winter_model"

    scores = np.stack([uncertainty_score(selected_pred[h], other_pred[h], h) for h in range(len(HORIZONS))])
    buckets = np.stack([bucket_codes(scores[h]) for h in range(len(HORIZONS))])

    out_dir = out_root / source_date
    out_dir.mkdir(parents=True, exist_ok=True)
    nc_path = save_netcdf(
        source_date,
        sic_ds,
        gfs_ds,
        sic_index,
        gfs_index,
        winter_pred,
        weak_pred,
        selected_pred,
        scores,
        buckets,
        out_dir,
        winter_model_path,
        weak_model_path,
    )

    mask = sic_ds["VALID_ICE_MASK"].values.astype(bool)
    source = sic_ds["SIC"].values[sic_index].astype("float32")
    png_paths = []
    for horizon in HORIZONS:
        h_idx = horizon - 1
        valid_date = date_string(gfs_ds["valid_time"].values[gfs_index, h_idx])
        path = out_dir / f"selector_uncertainty_{source_date}_plus_{horizon}.png"
        draw_png(
            source,
            selected_pred[h_idx],
            other_pred[h_idx],
            scores[h_idx],
            buckets[h_idx],
            mask,
            source_date,
            valid_date,
            horizon,
            selected_model,
            path,
        )
        png_paths.append(path)

    write_summary(
        source_date,
        out_dir,
        nc_path,
        png_paths,
        selected_model,
        scores,
        buckets,
        {
            "winter_model_path": str(winter_model_path),
            "weak_model_path": str(weak_model_path),
            "sic_zarr": str(SIC_ZARR),
            "gfs_zarr": str(GFS_ZARR),
        },
    )
    return out_dir / "summary.md"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-date", action="append", default=None, help="Can be passed multiple times.")
    parser.add_argument("--existing-gfs-style-dates", action="store_true")
    parser.add_argument("--winter-model-path", type=Path, default=DEFAULT_WINTER_MODEL)
    parser.add_argument("--weak-model-path", type=Path, default=DEFAULT_WEAK_MODEL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    winter_model, winter_config = load_model(device, args.winter_model_path)
    weak_model, weak_config = load_model(device, args.weak_model_path)

    sic_ds = xr.open_zarr(SIC_ZARR, consolidated=True)
    gfs_ds = xr.open_zarr(GFS_ZARR, consolidated=True)
    try:
        dates = list(args.source_date or [])
        if args.existing_gfs_style_dates:
            dates.extend(collect_existing_forecast_dates(ROOT / "data" / "reports" / "gfs_style_cnn_forecasts"))
        if not dates:
            dates = [latest_common_date(sic_ds, gfs_ds)]
        dates = sorted(dict.fromkeys(dates))

        for date in dates:
            summary = export_one(
                date,
                sic_ds,
                gfs_ds,
                winter_model,
                winter_config,
                weak_model,
                weak_config,
                device,
                args.out_dir,
                args.winter_model_path,
                args.weak_model_path,
            )
            print(f"{date}: summary={summary}", flush=True)
    finally:
        sic_ds.close()
        gfs_ds.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
