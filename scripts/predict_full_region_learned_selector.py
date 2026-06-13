from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(".")
MPL_CONFIG_DIR = ROOT / "data" / "reports" / "gfs_style_full_region" / "selector_forecasts" / ".matplotlib"
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR.resolve()))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import xarray as xr

from predict_gfs_style_cnn import (
    build_feature_tensor,
    canonical_feature_set,
    date_string,
    find_time_index,
    load_model,
    masked,
)
from train_mvp_cnn import DEFAULT_SIC_HISTORY_DAYS, HORIZONS


SIC_ZARR = ROOT / "data" / "processed" / "barents_kara_full.zarr"
GFS_ZARR = ROOT / "data" / "processed" / "gfs_barents_kara_full_forecasts.zarr"
DEFAULT_DEFAULT_MODEL = (
    ROOT / "data" / "reports" / "gfs_style_full_region" / "convgru_aux_edge_short_focus_30ep" / "model.pt"
)
DEFAULT_WEAK_MODEL = (
    ROOT / "data" / "reports" / "gfs_style_full_region" / "convgru_aux_edge_weak_month_weight15_30ep" / "model.pt"
)
DEFAULT_OUT_DIR = ROOT / "data" / "reports" / "gfs_style_full_region" / "selector_forecasts"


def is_weak_month(source_date: str, weak_months: set[int]) -> bool:
    return int(source_date[5:7]) in weak_months


def parse_months(value: str) -> set[int]:
    months = set()
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        month = int(part)
        if month < 1 or month > 12:
            raise ValueError(f"invalid month: {month}")
        months.add(month)
    return months


def latest_common_date(sic_ds: xr.Dataset, gfs_ds: xr.Dataset) -> str:
    sic_dates = {date_string(value) for value in sic_ds.time.values}
    for value in reversed(gfs_ds.time.values):
        date = date_string(value)
        if date in sic_dates:
            return date
    raise ValueError("no common SIC/GFS source date found")


def local_max(arr: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return np.nan_to_num(arr.astype("float32"), nan=0.0)
    padded = np.pad(np.nan_to_num(arr.astype("float32"), nan=0.0), radius, mode="edge")
    out = np.zeros_like(arr, dtype="float32")
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            out = np.maximum(out, padded[dy : dy + arr.shape[0], dx : dx + arr.shape[1]])
    return out


def apply_open_water_postprocess(
    pred: np.ndarray,
    source: np.ndarray,
    radius: int,
    source_thr: float,
    local_thr: float,
    pred_thr: float,
    factor: float,
) -> tuple[np.ndarray, np.ndarray]:
    local_source = local_max(source, radius)
    base_mask = (source <= source_thr) & (local_source <= local_thr)
    out = pred.copy()
    masks = []
    for horizon_pred in out:
        suppress = base_mask & (horizon_pred <= pred_thr)
        horizon_pred[suppress] *= factor
        masks.append(suppress.astype("uint8"))
    return out, np.stack(masks)


@torch.no_grad()
def predict_model(
    model: torch.nn.Module,
    config: dict[str, object],
    sic_ds: xr.Dataset,
    gfs_ds: xr.Dataset,
    sic_index: int,
    gfs_index: int,
    source_date: str,
    device: torch.device,
) -> np.ndarray:
    sic_history_days = int(config.get("sic_history_days", DEFAULT_SIC_HISTORY_DAYS))
    if sic_index < sic_history_days - 1:
        raise ValueError(f"source date {source_date} does not have {sic_history_days} SIC history days")
    x = build_feature_tensor(
        sic_ds,
        gfs_ds,
        sic_index,
        gfs_index,
        sic_history_days,
        canonical_feature_set(config),
        source_date,
    ).to(device)
    return model(x).cpu().numpy()[0].astype("float32") * 100.0


def save_netcdf(
    source_date: str,
    sic_ds: xr.Dataset,
    gfs_ds: xr.Dataset,
    sic_index: int,
    gfs_index: int,
    default_pred: np.ndarray,
    weak_pred: np.ndarray,
    selected_pred: np.ndarray,
    calibrated_pred: np.ndarray,
    postprocess_mask: np.ndarray,
    out_dir: Path,
    sic_zarr: Path,
    gfs_zarr: Path,
    default_model_path: Path,
    weak_model_path: Path,
    selected_run: str,
    weak_months: set[int],
    postprocess_enabled: bool,
    postprocess_config: dict[str, float | int],
) -> Path:
    mask = sic_ds["VALID_ICE_MASK"].values.astype(bool)
    source = sic_ds["SIC"].values[sic_index].astype("float32")
    persistence = np.stack([source.copy() for _ in HORIZONS])
    disagreement = np.abs(default_pred - weak_pred).astype("float32")
    out = xr.Dataset(
        data_vars={
            "sic_prediction_selector": (("horizon", "y", "x"), np.stack([masked(row, mask) for row in selected_pred])),
            "sic_prediction_selector_calibrated": (
                ("horizon", "y", "x"),
                np.stack([masked(row, mask) for row in calibrated_pred]),
            ),
            "open_water_postprocess_mask": (("horizon", "y", "x"), postprocess_mask.astype("uint8")),
            "sic_prediction_default_model": (
                ("horizon", "y", "x"),
                np.stack([masked(row, mask) for row in default_pred]),
            ),
            "sic_prediction_weak_model": (("horizon", "y", "x"), np.stack([masked(row, mask) for row in weak_pred])),
            "sic_persistence": (("horizon", "y", "x"), np.stack([masked(row, mask) for row in persistence])),
            "model_disagreement": (("horizon", "y", "x"), np.stack([masked(row, mask) for row in disagreement])),
            "sic_source": (("y", "x"), masked(source, mask)),
            "GFS_U10": (("horizon", "y", "x"), gfs_ds["GFS_U10"].values[gfs_index].astype("float32")),
            "GFS_V10": (("horizon", "y", "x"), gfs_ds["GFS_V10"].values[gfs_index].astype("float32")),
            "GFS_T2M": (("horizon", "y", "x"), gfs_ds["GFS_T2M"].values[gfs_index].astype("float32")),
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
            "selector_name": "selector_sep_oct_weak15_else_aux_edge",
            "selected_run": selected_run,
            "default_model_path": str(default_model_path),
            "weak_model_path": str(weak_model_path),
            "weak_months": ",".join(str(month) for month in sorted(weak_months)),
            "open_water_postprocess_enabled": str(bool(postprocess_enabled)),
            "open_water_postprocess_config": ",".join(
                f"{key}={postprocess_config[key]}" for key in sorted(postprocess_config)
            ),
            "sic_source": str(sic_zarr),
            "gfs_source": str(gfs_zarr),
            "note": "Full-region learned regime selector: Sep-Oct uses the weak-month-weighted neural model; other months use the all-season aux-edge neural model.",
        },
    )
    path = out_dir / f"learned_selector_forecast_{source_date}.nc"
    out.to_netcdf(path)
    return path


def draw_png(
    source: np.ndarray,
    selected: np.ndarray,
    default_pred: np.ndarray,
    weak_pred: np.ndarray,
    disagreement: np.ndarray,
    mask: np.ndarray,
    source_date: str,
    valid_date: str,
    horizon: int,
    selected_run: str,
    path: Path,
) -> None:
    arrays = [
        ("SIC source", masked(source, mask), "sic"),
        (f"Selector forecast ({selected_run})", masked(selected, mask), "sic"),
        ("Default model", masked(default_pred, mask), "sic"),
        ("Weak model", masked(weak_pred, mask), "sic"),
        ("Model disagreement", masked(disagreement, mask), "spread"),
        ("Selector - source", masked(selected - source, mask), "delta"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    fig.suptitle(f"Full-region learned selector: {source_date} -> {valid_date} (+{horizon}d)", fontsize=13)
    for ax, (title, arr, kind) in zip(axes.flat, arrays):
        if kind == "sic":
            im = ax.imshow(arr, origin="lower", vmin=0, vmax=100, cmap="Blues")
        elif kind == "spread":
            im = ax.imshow(arr, origin="lower", vmin=0, vmax=50, cmap="magma")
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
    nc_path: Path,
    png_paths: list[Path],
    out_dir: Path,
    selected_run: str,
    default_model_path: Path,
    weak_model_path: Path,
    sic_zarr: Path,
    gfs_zarr: Path,
    weak_months: set[int],
    postprocess_enabled: bool,
    postprocess_config: dict[str, float | int],
) -> None:
    lines = [
        "# Full-Region Learned Selector Forecast",
        "",
        f"- Source date: `{source_date}`",
        f"- NetCDF: `{nc_path}`",
        f"- Selected run: `{selected_run}`",
        f"- Default model: `{default_model_path}`",
        f"- Weak-regime model: `{weak_model_path}`",
        f"- Weak months: `{','.join(str(month) for month in sorted(weak_months))}`",
        f"- Open-water postprocess enabled: `{postprocess_enabled}`",
        f"- Open-water postprocess config: `{postprocess_config}`",
        f"- SIC source: `{sic_zarr}`",
        f"- GFS source: `{gfs_zarr}`",
        "",
        "## PNG Panels",
        "",
        *(f"- `{path}`" for path in png_paths),
        "",
        "## Notes",
        "",
        "- This is a fully neural selector: no persistence fallback is used.",
        "- September-October selects the weak-month-weighted ConvGRU aux-edge model.",
        "- Other months select the all-season ConvGRU aux-edge model.",
        "",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-date", default=None)
    parser.add_argument("--sic-zarr", type=Path, default=SIC_ZARR)
    parser.add_argument("--gfs-zarr", type=Path, default=GFS_ZARR)
    parser.add_argument("--default-model-path", type=Path, default=DEFAULT_DEFAULT_MODEL)
    parser.add_argument("--weak-model-path", type=Path, default=DEFAULT_WEAK_MODEL)
    parser.add_argument("--weak-months", default="9,10")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--no-png", action="store_true")
    parser.add_argument("--enable-open-water-postprocess", action="store_true")
    parser.add_argument("--open-water-radius", type=int, default=1)
    parser.add_argument("--open-water-source-thr", type=float, default=5.0)
    parser.add_argument("--open-water-local-thr", type=float, default=10.0)
    parser.add_argument("--open-water-pred-thr", type=float, default=10.0)
    parser.add_argument("--open-water-factor", type=float, default=0.25)
    args = parser.parse_args()

    weak_months = parse_months(args.weak_months)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    default_model, default_config = load_model(device, args.default_model_path)
    weak_model, weak_config = load_model(device, args.weak_model_path)

    sic_ds = xr.open_zarr(args.sic_zarr, consolidated=True)
    gfs_ds = xr.open_zarr(args.gfs_zarr, consolidated=True)
    try:
        source_date = args.source_date or latest_common_date(sic_ds, gfs_ds)
        sic_index = find_time_index(sic_ds, source_date)
        gfs_index = find_time_index(gfs_ds, source_date)

        default_pred = predict_model(
            default_model, default_config, sic_ds, gfs_ds, sic_index, gfs_index, source_date, device
        )
        weak_pred = predict_model(weak_model, weak_config, sic_ds, gfs_ds, sic_index, gfs_index, source_date, device)

        selected_run = (
            "convgru_aux_edge_weak_month_weight15_30ep"
            if is_weak_month(source_date, weak_months)
            else "convgru_aux_edge_short_focus_30ep"
        )
        selected_pred = weak_pred if is_weak_month(source_date, weak_months) else default_pred
        source = sic_ds["SIC"].values[sic_index].astype("float32")
        postprocess_config = {
            "factor": args.open_water_factor,
            "local_thr": args.open_water_local_thr,
            "pred_thr": args.open_water_pred_thr,
            "radius": args.open_water_radius,
            "source_thr": args.open_water_source_thr,
        }
        should_postprocess = args.enable_open_water_postprocess and is_weak_month(source_date, weak_months)
        if should_postprocess:
            calibrated_pred, postprocess_mask = apply_open_water_postprocess(
                selected_pred,
                source,
                args.open_water_radius,
                args.open_water_source_thr,
                args.open_water_local_thr,
                args.open_water_pred_thr,
                args.open_water_factor,
            )
        else:
            calibrated_pred = selected_pred.copy()
            postprocess_mask = np.zeros_like(selected_pred, dtype="uint8")

        out_dir = args.out_dir / source_date
        out_dir.mkdir(parents=True, exist_ok=True)
        nc_path = save_netcdf(
            source_date,
            sic_ds,
            gfs_ds,
            sic_index,
            gfs_index,
            default_pred,
            weak_pred,
            selected_pred,
            calibrated_pred,
            postprocess_mask,
            out_dir,
            args.sic_zarr,
            args.gfs_zarr,
            args.default_model_path,
            args.weak_model_path,
            selected_run,
            weak_months,
            should_postprocess,
            postprocess_config,
        )

        png_paths = []
        if not args.no_png:
            mask = sic_ds["VALID_ICE_MASK"].values.astype(bool)
            disagreement = np.abs(default_pred - weak_pred).astype("float32")
            for horizon in HORIZONS:
                valid_date = date_string(gfs_ds["valid_time"].values[gfs_index, horizon - 1])
                path = out_dir / f"learned_selector_{source_date}_plus_{horizon}.png"
                draw_png(
                    source,
                    selected_pred[horizon - 1],
                    default_pred[horizon - 1],
                    weak_pred[horizon - 1],
                    disagreement[horizon - 1],
                    mask,
                    source_date,
                    valid_date,
                    horizon,
                    selected_run,
                    path,
                )
                png_paths.append(path)
        write_summary(
            source_date,
            nc_path,
            png_paths,
            out_dir,
            selected_run,
            args.default_model_path,
            args.weak_model_path,
            args.sic_zarr,
            args.gfs_zarr,
            weak_months,
            should_postprocess,
            postprocess_config,
        )
    finally:
        sic_ds.close()
        gfs_ds.close()

    print(f"selected_run={selected_run}", flush=True)
    print(f"wrote {nc_path}", flush=True)
    print(f"summary={out_dir / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
