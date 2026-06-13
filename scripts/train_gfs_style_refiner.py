from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
import xarray as xr

from predict_gfs_style_cnn import build_feature_tensor, canonical_feature_set, date_string, load_model
from train_mvp_cnn import HORIZONS, ICE_THRESHOLD_NORM, masked_mae, masked_mse, masked_soft_dice_loss
from train_gfs_style_cnn import load_data, make_horizon_weights


ROOT = Path(".")
SIC_ZARR = ROOT / "data" / "processed" / "mvp_barents_kara.zarr"
GFS_ZARR = ROOT / "data" / "processed" / "gfs_barents_kara_forecasts.zarr"
OUT_DIR = ROOT / "data" / "reports" / "gfs_style_refiner" / "current_mean_refiner"


class ForecastRefinerCNN(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, base_start_channel: int, max_delta: float) -> None:
        super().__init__()
        self.base_start_channel = base_start_channel
        self.max_delta = max_delta
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 48, kernel_size=3, padding=1),
            nn.GroupNorm(4, 48),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(48, 48, kernel_size=3, padding=dilation, dilation=dilation),
                    nn.GroupNorm(4, 48),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(48, 48, kernel_size=3, padding=dilation, dilation=dilation),
                    nn.GroupNorm(4, 48),
                )
                for dilation in (1, 2, 4, 2, 1)
            ]
        )
        self.head = nn.Conv2d(48, out_channels, kernel_size=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = x[:, self.base_start_channel : self.base_start_channel + len(HORIZONS)]
        features = self.stem(x)
        for block in self.blocks:
            features = torch.relu(features + block(features))
        delta = torch.tanh(self.head(features)) * self.max_delta
        return torch.clamp(base + delta, 0.0, 1.0)


class RefinerDataset(Dataset):
    def __init__(
        self,
        sic: np.ndarray,
        gfs: dict[str, np.ndarray],
        samples: list[dict[str, object]],
        base_predictions: np.ndarray,
        horizon_weights: np.ndarray,
    ) -> None:
        self.sic = sic
        self.gfs = gfs
        self.samples = samples
        self.base_predictions = base_predictions.astype("float32")
        self.horizon_weights = horizon_weights.astype("float32")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sample = self.samples[item]
        sic_index = int(sample["sic_index"])
        gfs_index = int(sample["gfs_index"])
        target_indices = list(sample["target_indices"])
        source = np.nan_to_num(self.sic[sic_index] / 100.0, nan=0.0, posinf=0.0, neginf=0.0)
        base = np.nan_to_num(self.base_predictions[item], nan=0.0, posinf=0.0, neginf=0.0)
        features = [source]
        features.extend(base[h] for h in range(len(HORIZONS)))
        features.extend((base[h] - source).astype("float32") for h in range(len(HORIZONS)))
        features.extend(
            np.nan_to_num(self.gfs["GFS_U10"][gfs_index, h] / 20.0, nan=0.0, posinf=0.0, neginf=0.0)
            for h in range(len(HORIZONS))
        )
        features.extend(
            np.nan_to_num(self.gfs["GFS_V10"][gfs_index, h] / 20.0, nan=0.0, posinf=0.0, neginf=0.0)
            for h in range(len(HORIZONS))
        )
        features.extend(
            np.nan_to_num((self.gfs["GFS_T2M"][gfs_index, h] - 273.15) / 30.0, nan=0.0, posinf=0.0, neginf=0.0)
            for h in range(len(HORIZONS))
        )
        x = np.stack(features).astype("float32")
        y = np.stack(
            [np.nan_to_num(self.sic[idx] / 100.0, nan=0.0, posinf=0.0, neginf=0.0) for idx in target_indices]
        ).astype("float32")
        weights = self.horizon_weights
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(base), torch.from_numpy(weights)


def split_samples(samples: list[dict[str, object]]) -> dict[str, list[int]]:
    ordered = sorted(enumerate(samples), key=lambda pair: str(pair[1]["date"]))
    n = len(ordered)
    train_end = max(1, int(round(n * 0.70)))
    val_end = max(train_end + 1, int(round(n * 0.85)))
    if val_end >= n:
        val_end = n - 1
    return {
        "train": [idx for idx, _ in ordered[:train_end]],
        "val": [idx for idx, _ in ordered[train_end:val_end]],
        "test": [idx for idx, _ in ordered[val_end:]],
    }


def subset(items: list, indices: list[int]) -> list:
    return [items[i] for i in indices]


def compute_base_predictions(
    samples: list[dict[str, object]],
    primary_path: Path,
    secondary_path: Path,
    primary_weight: float,
    device: torch.device,
) -> np.ndarray:
    primary, primary_config = load_model(device, primary_path)
    secondary, secondary_config = load_model(device, secondary_path)
    primary_feature_set = canonical_feature_set(primary_config)
    secondary_feature_set = canonical_feature_set(secondary_config)
    primary_history = int(primary_config.get("sic_history_days", 3))
    secondary_history = int(secondary_config.get("sic_history_days", 3))
    preds = []
    sic_ds = xr.open_zarr(SIC_ZARR, consolidated=True)
    gfs_ds = xr.open_zarr(GFS_ZARR, consolidated=True)
    try:
        for i, sample in enumerate(samples, start=1):
            source_date = str(sample["date"])
            sic_index = int(sample["sic_index"])
            gfs_index = int(sample["gfs_index"])
            with torch.no_grad():
                px = build_feature_tensor(
                    sic_ds, gfs_ds, sic_index, gfs_index, primary_history, primary_feature_set, source_date
                ).to(device)
                sx = build_feature_tensor(
                    sic_ds, gfs_ds, sic_index, gfs_index, secondary_history, secondary_feature_set, source_date
                ).to(device)
                ppred = primary(px).cpu().numpy()[0]
                spred = secondary(sx).cpu().numpy()[0]
            preds.append((ppred * primary_weight + spred * (1.0 - primary_weight)).astype("float32"))
            if i % 25 == 0 or i == len(samples):
                print(f"base_predictions={i}/{len(samples)}", flush=True)
    finally:
        sic_ds.close()
        gfs_ds.close()
    return np.stack(preds).astype("float32")


def masked_refiner_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, horizon_weights: torch.Tensor) -> torch.Tensor:
    weights = horizon_weights[:, :, None, None]
    mse = masked_mse(pred, target, mask, weights)
    mae = masked_mae(pred, target, mask, weights)
    dice = masked_soft_dice_loss(pred, target, mask, weights)
    return mse + 0.30 * mae + 0.10 * dice


def metrics(pred: np.ndarray, base: np.ndarray, target: np.ndarray, persistence: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    valid = mask & np.isfinite(pred) & np.isfinite(base) & np.isfinite(target) & np.isfinite(persistence)
    p = pred[valid].astype("float32")
    b = base[valid].astype("float32")
    t = target[valid].astype("float32")
    s = persistence[valid].astype("float32")
    pred_ice = p >= 0.15
    base_ice = b >= 0.15
    target_ice = t >= 0.15
    inter = np.logical_and(pred_ice, target_ice).sum()
    union = np.logical_or(pred_ice, target_ice).sum()
    base_inter = np.logical_and(base_ice, target_ice).sum()
    base_union = np.logical_or(base_ice, target_ice).sum()
    return {
        "refiner_mae": float(np.abs(p - t).mean() * 100.0),
        "base_mae": float(np.abs(b - t).mean() * 100.0),
        "persistence_mae": float(np.abs(s - t).mean() * 100.0),
        "refiner_rmse": float(np.sqrt(((p - t) ** 2).mean()) * 100.0),
        "base_rmse": float(np.sqrt(((b - t) ** 2).mean()) * 100.0),
        "persistence_rmse": float(np.sqrt(((s - t) ** 2).mean()) * 100.0),
        "refiner_iou15": float(inter / union) if union else np.nan,
        "base_iou15": float(base_inter / base_union) if base_union else np.nan,
    }


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    mask: torch.Tensor,
    device: torch.device,
    sic: np.ndarray,
    samples: list[dict[str, object]],
) -> tuple[float, list[dict[str, object]]]:
    model.eval()
    losses = []
    rows = []
    offset = 0
    mask_np = mask.cpu().numpy()[0, 0].astype(bool)
    with torch.no_grad():
        for x, y, base, horizon_weights in loader:
            x = x.to(device)
            y = y.to(device)
            base_t = base.to(device)
            horizon_weights = horizon_weights.to(device)
            pred = model(x)
            losses.append(float(masked_refiner_loss(pred, y, mask.to(device), horizon_weights).item()))
            pred_np = pred.cpu().numpy()
            base_np = base_t.cpu().numpy()
            y_np = y.cpu().numpy()
            batch_size = pred_np.shape[0]
            for b in range(batch_size):
                sample = samples[offset + b]
                source = np.nan_to_num(sic[int(sample["sic_index"])] / 100.0, nan=0.0, posinf=0.0, neginf=0.0)
                for h_idx, horizon in enumerate(HORIZONS):
                    row = {
                        "source_date": str(sample["date"]),
                        "horizon_days": int(horizon),
                    }
                    row.update(metrics(pred_np[b, h_idx], base_np[b, h_idx], y_np[b, h_idx], source, mask_np))
                    row["delta_mae_vs_base"] = row["refiner_mae"] - row["base_mae"]
                    row["delta_rmse_vs_base"] = row["refiner_rmse"] - row["base_rmse"]
                    row["delta_iou15_vs_base"] = row["refiner_iou15"] - row["base_iou15"]
                    rows.append(row)
            offset += batch_size
    return float(np.mean(losses)) if losses else float("nan"), rows


def mean(values: list[float]) -> float:
    finite = [value for value in values if value == value]
    return float(sum(finite) / len(finite)) if finite else float("nan")


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_summary(path: Path, config: dict[str, object], history: list[dict[str, float]], split_rows: dict[str, list[dict[str, object]]]) -> None:
    best = min(history, key=lambda row: row["val_loss"])
    lines = [
        "# GFS-Style Refiner",
        "",
        f"- Base ensemble: `{config['base_name']}`",
        f"- Primary model: `{config['primary_model']}`",
        f"- Secondary model: `{config['secondary_model']}`",
        f"- Primary weight: `{config['primary_weight']}`",
        f"- Epochs: `{config['epochs']}`",
        f"- Model: `{path.parent / 'model.pt'}`",
        "",
        "## Loss",
        "",
        f"- Train: `{history[-1]['train_loss']:.6f}`",
        f"- Val: `{history[-1]['val_loss']:.6f}`",
        f"- Best epoch: `{int(best['epoch'])}`",
        f"- Best val: `{best['val_loss']:.6f}`",
        "",
        "## Skill vs Base Ensemble",
        "",
        "| Split | Rows | dMAE | dRMSE | dIoU15 | MAE wins | RMSE wins | IoU wins |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split, rows in split_rows.items():
        dmae = [float(row["delta_mae_vs_base"]) for row in rows]
        drmse = [float(row["delta_rmse_vs_base"]) for row in rows]
        diou = [float(row["delta_iou15_vs_base"]) for row in rows]
        lines.append(
            f"| {split} | {len(rows)} | {mean(dmae):.4f} | {mean(drmse):.4f} | {mean(diou):.4f} | "
            f"{sum(1 for value in dmae if value < 0)}/{len(rows)} | "
            f"{sum(1 for value in drmse if value < 0)}/{len(rows)} | "
            f"{sum(1 for value in diou if value > 0)}/{len(rows)} |"
        )
    lines.extend(["", "## Notes", "", "- Negative dMAE/dRMSE means the refiner beats the base ensemble.", "- Positive dIoU15 means the refiner improves the 15% ice-edge overlap.", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary-model", type=Path, default=ROOT / "data" / "reports" / "gfs_style_cnn_experiments" / "dilated_short_focus_delta035_60ep" / "model.pt")
    parser.add_argument("--secondary-model", type=Path, default=ROOT / "data" / "reports" / "gfs_style_cnn_experiments" / "unet_front_loaded_delta035_60ep" / "model.pt")
    parser.add_argument("--primary-weight", type=float, default=0.5)
    parser.add_argument("--base-name", default="current_mean_ensemble")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-delta", type=float, default=0.20)
    parser.add_argument("--horizon-weight-mode", choices=["uniform", "short_focus", "front_loaded"], default="short_focus")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sic, gfs, _static, mask_np, samples, skipped = load_data(SIC_ZARR, GFS_ZARR, 3)
    samples = sorted(samples, key=lambda sample: str(sample["date"]))
    base_predictions = compute_base_predictions(samples, args.primary_model, args.secondary_model, args.primary_weight, device)
    splits = split_samples(samples)
    horizon_weights = make_horizon_weights(args.horizon_weight_mode)
    mask = torch.from_numpy(mask_np.astype("float32"))[None, None, :, :]

    loaders = {}
    split_samples_map = {}
    for split, indices in splits.items():
        split_samples_map[split] = subset(samples, indices)
        dataset = RefinerDataset(
            sic,
            gfs,
            split_samples_map[split],
            base_predictions[indices],
            horizon_weights,
        )
        loaders[split] = DataLoader(dataset, batch_size=args.batch_size, shuffle=(split == "train"))

    model = ForecastRefinerCNN(in_channels=36, out_channels=len(HORIZONS), base_start_channel=1, max_delta=args.max_delta).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    history = []
    best_state = None
    best_val = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for x, y, _base, horizon_weights_t in loaders["train"]:
            x = x.to(device)
            y = y.to(device)
            horizon_weights_t = horizon_weights_t.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            loss = masked_refiner_loss(pred, y, mask.to(device), horizon_weights_t)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        train_loss = float(np.mean(losses))
        val_loss, _ = evaluate(model, loaders["val"], mask, device, sic, split_samples_map["val"])
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"epoch={epoch} train_loss={train_loss:.6f} val_loss={val_loss:.6f}", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "base_name": args.base_name,
        "primary_model": str(args.primary_model),
        "secondary_model": str(args.secondary_model),
        "primary_weight": args.primary_weight,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "max_delta": args.max_delta,
        "horizon_weight_mode": args.horizon_weight_mode,
        "input_channels": 36,
        "train_samples": len(split_samples_map["train"]),
        "val_samples": len(split_samples_map["val"]),
        "test_samples": len(split_samples_map["test"]),
        "skipped": skipped,
    }
    torch.save({"model_state_dict": model.state_dict(), "config": config}, args.out_dir / "model.pt")
    (args.out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    write_csv(args.out_dir / "history.csv", history)

    split_rows = {}
    for split, loader in loaders.items():
        _loss, rows = evaluate(model, loader, mask, device, sic, split_samples_map[split])
        split_rows[split] = rows
        write_csv(args.out_dir / f"{split}_metrics.csv", rows)
    write_summary(args.out_dir / "summary.md", config, history, split_rows)
    print(f"summary={args.out_dir / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
