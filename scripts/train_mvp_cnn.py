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


ROOT = Path(".")
ZARR = ROOT / "data" / "processed" / "mvp_barents_kara.zarr"
OUT_DIR = ROOT / "data" / "reports" / "mvp_cnn"
ICE_THRESHOLD = 15.0
ICE_THRESHOLD_NORM = ICE_THRESHOLD / 100.0
HORIZONS = range(1, 8)
DEFAULT_SIC_HISTORY_DAYS = 3


class IceWindowDataset(Dataset):
    def __init__(
        self,
        arrays: dict[str, np.ndarray],
        indices: list[int],
        target_weights: np.ndarray,
        sic_history_days: int,
        feature_set: str,
    ) -> None:
        self.arrays = arrays
        self.indices = indices
        self.target_weights = target_weights
        self.sic_history_days = sic_history_days
        self.feature_set = feature_set

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        i = self.indices[item]
        sic = self.arrays["sic"]
        features = [
            np.nan_to_num(sic[i - offset] / 100.0, nan=0.0, posinf=0.0, neginf=0.0)
            for offset in reversed(range(self.sic_history_days))
        ]
        if self.feature_set == "full":
            features.extend(
                [
                    np.nan_to_num(self.arrays["u10"][i] / 20.0, nan=0.0, posinf=0.0, neginf=0.0),
                    np.nan_to_num(self.arrays["v10"][i] / 20.0, nan=0.0, posinf=0.0, neginf=0.0),
                    np.nan_to_num((self.arrays["t2m"][i] - 273.15) / 30.0, nan=0.0, posinf=0.0, neginf=0.0),
                    np.nan_to_num((self.arrays["sst"][i] - 273.15) / 10.0, nan=0.0, posinf=0.0, neginf=0.0),
                ]
            )
        x = np.stack(features).astype("float32")
        y = np.stack([np.nan_to_num(sic[i + h] / 100.0, nan=0.0, posinf=0.0, neginf=0.0) for h in HORIZONS]).astype(
            "float32"
        )
        weights = np.array([self.target_weights[i + h] for h in HORIZONS], dtype="float32")
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(weights)


class ResidualForecastCNN(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, sic_history_days: int = DEFAULT_SIC_HISTORY_DAYS) -> None:
        super().__init__()
        self.current_sic_channel = sic_history_days - 1
        self.max_delta = 0.5
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 48, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 48, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, out_channels, kernel_size=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        current_sic = x[:, self.current_sic_channel : self.current_sic_channel + 1, :, :]
        delta = torch.tanh(self.net(x)) * self.max_delta
        return torch.clamp(current_sic + delta, 0.0, 1.0)


class ResidualDilatedForecastCNN(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, sic_history_days: int = DEFAULT_SIC_HISTORY_DAYS) -> None:
        super().__init__()
        self.current_sic_channel = sic_history_days - 1
        self.max_delta = 0.5
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 40, kernel_size=3, padding=1),
            nn.GroupNorm(4, 40),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(40, 40, kernel_size=3, padding=dilation, dilation=dilation),
                    nn.GroupNorm(4, 40),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(40, 40, kernel_size=3, padding=dilation, dilation=dilation),
                    nn.GroupNorm(4, 40),
                )
                for dilation in (1, 2, 4, 2, 1)
            ]
        )
        self.head = nn.Conv2d(40, out_channels, kernel_size=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        current_sic = x[:, self.current_sic_channel : self.current_sic_channel + 1, :, :]
        features = self.stem(x)
        for block in self.blocks:
            features = torch.relu(features + block(features))
        delta = torch.tanh(self.head(features)) * self.max_delta
        return torch.clamp(current_sic + delta, 0.0, 1.0)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(4, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(4, out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualUNetForecast(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        sic_history_days: int = DEFAULT_SIC_HISTORY_DAYS,
        base_channels: int = 24,
    ) -> None:
        super().__init__()
        self.current_sic_channel = sic_history_days - 1
        self.max_delta = 0.5
        self.enc1 = ConvBlock(in_channels, base_channels)
        self.enc2 = ConvBlock(base_channels, base_channels * 2)
        self.enc3 = ConvBlock(base_channels * 2, base_channels * 4)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(base_channels * 4, base_channels * 8)
        self.up3 = nn.ConvTranspose2d(base_channels * 8, base_channels * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(base_channels * 8, base_channels * 4)
        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(base_channels * 4, base_channels * 2)
        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base_channels * 2, base_channels)
        self.head = nn.Conv2d(base_channels, out_channels, kernel_size=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    @staticmethod
    def crop_like(skip: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        _, _, target_h, target_w = target.shape
        return skip[:, :, :target_h, :target_w]

    @staticmethod
    def pad_to(x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff_h = target.shape[-2] - x.shape[-2]
        diff_w = target.shape[-1] - x.shape[-1]
        if diff_h or diff_w:
            x = F.pad(x, (0, diff_w, 0, diff_h))
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        current_sic = x[:, self.current_sic_channel : self.current_sic_channel + 1, :, :]
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        d3 = self.up3(b)
        d3 = self.pad_to(d3, e3)
        d3 = self.dec3(torch.cat([d3, self.crop_like(e3, d3)], dim=1))
        d2 = self.up2(d3)
        d2 = self.pad_to(d2, e2)
        d2 = self.dec2(torch.cat([d2, self.crop_like(e2, d2)], dim=1))
        d1 = self.up1(d2)
        d1 = self.pad_to(d1, e1)
        d1 = self.dec1(torch.cat([d1, self.crop_like(e1, d1)], dim=1))

        delta = torch.tanh(self.head(d1)) * self.max_delta
        return torch.clamp(current_sic + delta, 0.0, 1.0)


class ConvGRUCell(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int) -> None:
        super().__init__()
        self.gates = nn.Conv2d(in_channels + hidden_channels, hidden_channels * 2, kernel_size=3, padding=1)
        self.candidate = nn.Conv2d(in_channels + hidden_channels, hidden_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        combined = torch.cat([x, hidden], dim=1)
        reset, update = torch.chunk(torch.sigmoid(self.gates(combined)), 2, dim=1)
        candidate = torch.tanh(self.candidate(torch.cat([x, reset * hidden], dim=1)))
        return (1.0 - update) * hidden + update * candidate


class ConvLSTMCell(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int) -> None:
        super().__init__()
        self.gates = nn.Conv2d(in_channels + hidden_channels, hidden_channels * 4, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, hidden: torch.Tensor, cell: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        combined = torch.cat([x, hidden], dim=1)
        input_gate, forget_gate, output_gate, candidate = torch.chunk(self.gates(combined), 4, dim=1)
        input_gate = torch.sigmoid(input_gate)
        forget_gate = torch.sigmoid(forget_gate)
        output_gate = torch.sigmoid(output_gate)
        candidate = torch.tanh(candidate)
        cell = forget_gate * cell + input_gate * candidate
        hidden = output_gate * torch.tanh(cell)
        return hidden, cell


class HorizonConvGRUForecast(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        sic_history_days: int = DEFAULT_SIC_HISTORY_DAYS,
        hidden_channels: int = 40,
    ) -> None:
        super().__init__()
        if out_channels != len(HORIZONS):
            raise ValueError("HorizonConvGRUForecast expects one output channel per configured horizon")
        self.current_sic_channel = sic_history_days - 1
        self.sic_history_days = sic_history_days
        self.max_delta = 0.35
        self.step_channels = sic_history_days + 3
        if in_channels < sic_history_days + len(HORIZONS) * 3:
            raise ValueError("HorizonConvGRUForecast expects SIC history plus GFS U10/V10/T2M horizon channels")
        self.encoder = nn.Sequential(
            nn.Conv2d(self.step_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(4, hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(4, hidden_channels),
            nn.ReLU(inplace=True),
        )
        self.cell = ConvGRUCell(hidden_channels, hidden_channels)
        self.head = nn.Conv2d(hidden_channels, 1, kernel_size=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def horizon_features(self, x: torch.Tensor, horizon_index: int) -> torch.Tensor:
        sic_history = x[:, : self.sic_history_days]
        u_start = self.sic_history_days
        v_start = u_start + len(HORIZONS)
        t_start = v_start + len(HORIZONS)
        met = torch.cat(
            [
                x[:, u_start + horizon_index : u_start + horizon_index + 1],
                x[:, v_start + horizon_index : v_start + horizon_index + 1],
                x[:, t_start + horizon_index : t_start + horizon_index + 1],
            ],
            dim=1,
        )
        return torch.cat([sic_history, met], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        current_sic = x[:, self.current_sic_channel : self.current_sic_channel + 1]
        hidden = torch.zeros(
            x.shape[0],
            self.cell.candidate.out_channels,
            x.shape[-2],
            x.shape[-1],
            dtype=x.dtype,
            device=x.device,
        )
        preds = []
        for horizon_index in range(len(HORIZONS)):
            encoded = self.encoder(self.horizon_features(x, horizon_index))
            hidden = self.cell(encoded, hidden)
            delta = torch.tanh(self.head(hidden)) * self.max_delta
            preds.append(torch.clamp(current_sic + delta, 0.0, 1.0))
        return torch.cat(preds, dim=1)


class HorizonConvGRUAuxEdgeForecast(HorizonConvGRUForecast):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        sic_history_days: int = DEFAULT_SIC_HISTORY_DAYS,
        hidden_channels: int = 40,
    ) -> None:
        super().__init__(in_channels, out_channels, sic_history_days, hidden_channels)
        self.aux_edge_head = nn.Conv2d(hidden_channels, 1, kernel_size=1)
        nn.init.zeros_(self.aux_edge_head.weight)
        nn.init.zeros_(self.aux_edge_head.bias)

    def forward_with_aux(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        current_sic = x[:, self.current_sic_channel : self.current_sic_channel + 1]
        hidden = torch.zeros(
            x.shape[0],
            self.cell.candidate.out_channels,
            x.shape[-2],
            x.shape[-1],
            dtype=x.dtype,
            device=x.device,
        )
        preds = []
        edge_logits = []
        for horizon_index in range(len(HORIZONS)):
            encoded = self.encoder(self.horizon_features(x, horizon_index))
            hidden = self.cell(encoded, hidden)
            delta = torch.tanh(self.head(hidden)) * self.max_delta
            preds.append(torch.clamp(current_sic + delta, 0.0, 1.0))
            edge_logits.append(self.aux_edge_head(hidden))
        return torch.cat(preds, dim=1), torch.cat(edge_logits, dim=1)


class HorizonConvLSTMForecast(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        sic_history_days: int = DEFAULT_SIC_HISTORY_DAYS,
        hidden_channels: int = 40,
    ) -> None:
        super().__init__()
        if out_channels != len(HORIZONS):
            raise ValueError("HorizonConvLSTMForecast expects one output channel per configured horizon")
        self.current_sic_channel = sic_history_days - 1
        self.sic_history_days = sic_history_days
        self.max_delta = 0.35
        self.step_channels = sic_history_days + 3
        if in_channels < sic_history_days + len(HORIZONS) * 3:
            raise ValueError("HorizonConvLSTMForecast expects SIC history plus GFS U10/V10/T2M horizon channels")
        self.encoder = nn.Sequential(
            nn.Conv2d(self.step_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(4, hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(4, hidden_channels),
            nn.ReLU(inplace=True),
        )
        self.cell = ConvLSTMCell(hidden_channels, hidden_channels)
        self.head = nn.Conv2d(hidden_channels, 1, kernel_size=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def horizon_features(self, x: torch.Tensor, horizon_index: int) -> torch.Tensor:
        sic_history = x[:, : self.sic_history_days]
        u_start = self.sic_history_days
        v_start = u_start + len(HORIZONS)
        t_start = v_start + len(HORIZONS)
        met = torch.cat(
            [
                x[:, u_start + horizon_index : u_start + horizon_index + 1],
                x[:, v_start + horizon_index : v_start + horizon_index + 1],
                x[:, t_start + horizon_index : t_start + horizon_index + 1],
            ],
            dim=1,
        )
        return torch.cat([sic_history, met], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        current_sic = x[:, self.current_sic_channel : self.current_sic_channel + 1]
        shape = (
            x.shape[0],
            self.cell.gates.out_channels // 4,
            x.shape[-2],
            x.shape[-1],
        )
        hidden = torch.zeros(shape, dtype=x.dtype, device=x.device)
        cell = torch.zeros(shape, dtype=x.dtype, device=x.device)
        preds = []
        for horizon_index in range(len(HORIZONS)):
            encoded = self.encoder(self.horizon_features(x, horizon_index))
            hidden, cell = self.cell(encoded, hidden, cell)
            delta = torch.tanh(self.head(hidden)) * self.max_delta
            preds.append(torch.clamp(current_sic + delta, 0.0, 1.0))
        return torch.cat(preds, dim=1)


def build_model(
    model_name: str,
    in_channels: int,
    out_channels: int,
    sic_history_days: int,
) -> nn.Module:
    if model_name == "residual_cnn":
        return ResidualForecastCNN(in_channels, out_channels, sic_history_days)
    if model_name == "residual_dilated_cnn":
        return ResidualDilatedForecastCNN(in_channels, out_channels, sic_history_days)
    if model_name == "residual_unet":
        return ResidualUNetForecast(in_channels, out_channels, sic_history_days)
    if model_name == "horizon_conv_gru":
        return HorizonConvGRUForecast(in_channels, out_channels, sic_history_days)
    if model_name == "horizon_conv_gru_aux_edge":
        return HorizonConvGRUAuxEdgeForecast(in_channels, out_channels, sic_history_days)
    if model_name == "horizon_conv_lstm":
        return HorizonConvLSTMForecast(in_channels, out_channels, sic_history_days)
    raise ValueError(f"unknown model: {model_name}")


def make_indices(split: np.ndarray, split_name: str, sic_history_days: int = DEFAULT_SIC_HISTORY_DAYS) -> list[int]:
    indices = []
    for i in range(sic_history_days - 1, len(split) - max(HORIZONS)):
        target_splits = split[i + 1 : i + max(HORIZONS) + 1]
        if np.all(target_splits == split_name):
            indices.append(i)
    return indices


def month_from_date(date: str) -> int:
    return int(date[5:7])


def season_from_month(month: int) -> str:
    if month in (12, 1, 2, 3, 4):
        return "winter_growth"
    if month in (5, 6, 7):
        return "melt"
    if month in (8, 9):
        return "minimum"
    return "freeze_up"


def make_target_weights(times: np.ndarray, enabled: bool) -> np.ndarray:
    if not enabled:
        return np.ones(len(times), dtype="float32")
    season_weights = {
        "winter_growth": 1.35,
        "melt": 1.00,
        "minimum": 0.70,
        "freeze_up": 1.80,
    }
    weights = []
    for value in times:
        month = month_from_date(str(value)[:10])
        weights.append(season_weights[season_from_month(month)])
    arr = np.array(weights, dtype="float32")
    return arr / float(arr.mean())


def weighted_denominator(mask: torch.Tensor, weights: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
    return mask.sum() * weights.sum()


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    diff = (pred - target) * mask
    loss = diff * diff * weights
    return loss.sum() / weighted_denominator(mask, weights, pred)


def masked_mae(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    diff = torch.abs(pred - target) * mask * weights
    return diff.sum() / weighted_denominator(mask, weights, pred)


def soft_ice_probability(sic: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid((sic - ICE_THRESHOLD_NORM) * 40.0)


def masked_soft_dice_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    pred_ice = soft_ice_probability(pred) * mask
    target_ice = (target >= ICE_THRESHOLD_NORM).float() * mask
    intersection = (pred_ice * target_ice).sum(dim=(0, 2, 3))
    denom = pred_ice.sum(dim=(0, 2, 3)) + target_ice.sum(dim=(0, 2, 3))
    dice = (2.0 * intersection + 1.0) / (denom + 1.0)
    horizon_weights = weights.mean(dim=0).flatten()
    horizon_weights = horizon_weights / horizon_weights.sum()
    return ((1.0 - dice) * horizon_weights).sum()


def masked_bce_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    pred_ice = soft_ice_probability(pred).clamp(1e-4, 1.0 - 1e-4)
    target_ice = (target >= ICE_THRESHOLD_NORM).float()
    bce = F.binary_cross_entropy(pred_ice, target_ice, reduction="none") * mask * weights
    return bce.sum() / weighted_denominator(mask, weights, pred)


def forecast_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    weights: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    mse = masked_mse(pred, target, mask, weights)
    mae = masked_mae(pred, target, mask, weights)
    dice = masked_soft_dice_loss(pred, target, mask, weights)
    bce = masked_bce_loss(pred, target, mask, weights)
    loss = 0.45 * mse + 0.35 * mae + 0.15 * dice + 0.05 * bce
    parts = {
        "mse": float(mse.detach().cpu()),
        "mae": float(mae.detach().cpu()),
        "dice": float(dice.detach().cpu()),
        "bce": float(bce.detach().cpu()),
    }
    return loss, parts


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    mask_np: np.ndarray,
    device: torch.device,
) -> dict[int, dict[str, float]]:
    model.eval()
    mask = mask_np.astype(bool)
    sums = {
        h: {"abs": 0.0, "sq": 0.0, "n": 0, "intersection": 0, "union": 0, "true_count": 0, "pred_count": 0}
        for h in HORIZONS
    }
    for batch in loader:
        x, y = batch[0], batch[1]
        pred = model(x.to(device)).cpu().numpy() * 100.0
        true = y.numpy() * 100.0
        for h in HORIZONS:
            p = pred[:, h - 1, :, :][:, mask]
            t = true[:, h - 1, :, :][:, mask]
            valid = np.isfinite(p) & np.isfinite(t)
            err = p[valid] - t[valid]
            sums[h]["abs"] += float(np.abs(err).sum())
            sums[h]["sq"] += float((err * err).sum())
            sums[h]["n"] += int(valid.sum())
            pred_ice = (p >= ICE_THRESHOLD) & valid
            true_ice = (t >= ICE_THRESHOLD) & valid
            sums[h]["intersection"] += int(np.logical_and(pred_ice, true_ice).sum())
            sums[h]["union"] += int(np.logical_or(pred_ice, true_ice).sum())
            sums[h]["true_count"] += int(true_ice.sum())
            sums[h]["pred_count"] += int(pred_ice.sum())

    metrics = {}
    for h, row in sums.items():
        dice_den = row["true_count"] + row["pred_count"]
        metrics[h] = {
            "mae": row["abs"] / row["n"],
            "rmse": float(np.sqrt(row["sq"] / row["n"])),
            "iou_ice_15": row["intersection"] / row["union"] if row["union"] else float("nan"),
            "dice_ice_15": 2 * row["intersection"] / dice_den if dice_den else float("nan"),
            "n_pixels": row["n"],
        }
    return metrics


@torch.no_grad()
def evaluate_persistence(
    loader: DataLoader,
    mask_np: np.ndarray,
    sic_history_days: int = DEFAULT_SIC_HISTORY_DAYS,
) -> dict[int, dict[str, float]]:
    mask = mask_np.astype(bool)
    sums = {
        h: {"abs": 0.0, "sq": 0.0, "n": 0, "intersection": 0, "union": 0, "true_count": 0, "pred_count": 0}
        for h in HORIZONS
    }
    for batch in loader:
        x, y = batch[0], batch[1]
        current = x[:, sic_history_days - 1, :, :].numpy() * 100.0
        true = y.numpy() * 100.0
        for h in HORIZONS:
            p = current[:, mask]
            t = true[:, h - 1, :, :][:, mask]
            valid = np.isfinite(p) & np.isfinite(t)
            err = p[valid] - t[valid]
            sums[h]["abs"] += float(np.abs(err).sum())
            sums[h]["sq"] += float((err * err).sum())
            sums[h]["n"] += int(valid.sum())
            pred_ice = (p >= ICE_THRESHOLD) & valid
            true_ice = (t >= ICE_THRESHOLD) & valid
            sums[h]["intersection"] += int(np.logical_and(pred_ice, true_ice).sum())
            sums[h]["union"] += int(np.logical_or(pred_ice, true_ice).sum())
            sums[h]["true_count"] += int(true_ice.sum())
            sums[h]["pred_count"] += int(pred_ice.sum())

    metrics = {}
    for h, row in sums.items():
        dice_den = row["true_count"] + row["pred_count"]
        metrics[h] = {
            "mae": row["abs"] / row["n"],
            "rmse": float(np.sqrt(row["sq"] / row["n"])),
            "iou_ice_15": row["intersection"] / row["union"] if row["union"] else float("nan"),
            "dice_ice_15": 2 * row["intersection"] / dice_den if dice_den else float("nan"),
            "n_pixels": row["n"],
        }
    return metrics


def load_arrays() -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    ds = xr.open_zarr(ZARR, consolidated=True)
    arrays = {
        "sic": ds["SIC"].values.astype("float32"),
        "u10": ds["U10_ERA5"].values.astype("float32"),
        "v10": ds["V10_ERA5"].values.astype("float32"),
        "t2m": ds["T2M_ERA5"].values.astype("float32"),
        "sst": ds["SST_ERA5"].values.astype("float32"),
    }
    split = np.array([str(value) for value in ds["split"].values], dtype=object)
    mask = ds["VALID_ICE_MASK"].values.astype(bool)
    times = ds.time.values
    ds.close()
    return arrays, split, mask, times


def write_reports(
    history: list[dict[str, float]],
    metrics_by_split: dict[str, dict[int, dict[str, float]]],
    persistence_by_split: dict[str, dict[int, dict[str, float]]],
    config: dict[str, object],
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["epoch", "train_loss", "train_mse", "train_mae", "train_dice", "train_bce", "val_rmse_mean"],
        )
        writer.writeheader()
        writer.writerows(history)

    rows = []
    for split_name, metrics in metrics_by_split.items():
        for h, row in metrics.items():
            rows.append(
                {
                    "split": split_name,
                    "horizon_days": h,
                    "mae": row["mae"],
                    "rmse": row["rmse"],
                    "iou_ice_15": row["iou_ice_15"],
                    "dice_ice_15": row["dice_ice_15"],
                    "n_pixels": row["n_pixels"],
                }
            )
    with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["split", "horizon_days", "mae", "rmse", "iou_ice_15", "dice_ice_15", "n_pixels"],
        )
        writer.writeheader()
        writer.writerows(rows)

    comparison_rows = []
    for split_name, metrics in metrics_by_split.items():
        for h, row in metrics.items():
            base = persistence_by_split[split_name][h]
            comparison_rows.append(
                {
                    "split": split_name,
                    "horizon_days": h,
                    "cnn_mae": row["mae"],
                    "persistence_mae": base["mae"],
                    "mae_delta": row["mae"] - base["mae"],
                    "cnn_rmse": row["rmse"],
                    "persistence_rmse": base["rmse"],
                    "rmse_delta": row["rmse"] - base["rmse"],
                    "cnn_iou_ice_15": row["iou_ice_15"],
                    "persistence_iou_ice_15": base["iou_ice_15"],
                    "iou_delta": row["iou_ice_15"] - base["iou_ice_15"],
                }
            )
    with (out_dir / "comparison_vs_persistence.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "split",
                "horizon_days",
                "cnn_mae",
                "persistence_mae",
                "mae_delta",
                "cnn_rmse",
                "persistence_rmse",
                "rmse_delta",
                "cnn_iou_ice_15",
                "persistence_iou_ice_15",
                "iou_delta",
            ],
        )
        writer.writeheader()
        writer.writerows(comparison_rows)

    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    lines = [
        "# MVP CNN Metrics",
        "",
        f"Model: `{config['model']}`.",
        "",
        f"- SIC history days: `{config['sic_history_days']}`",
        f"- Feature set: `{config['feature_set']}`",
        f"- Horizons: `1..7` days",
        f"- Device: `{config['device']}`",
        f"- Epochs run: `{len(history)}`",
        "- Loss: `0.45*MSE + 0.35*MAE + 0.15*soft Dice + 0.05*BCE`",
        f"- Regime weights enabled: `{config['regime_weights_enabled']}`",
        "",
        "## Metrics",
        "",
        "| Split | Horizon | MAE | RMSE | IoU | Dice |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['split']} | +{row['horizon_days']} | {row['mae']:.4f} | {row['rmse']:.4f} | "
            f"{row['iou_ice_15']:.4f} | {row['dice_ice_15']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Comparison Vs Persistence",
            "",
            "Negative deltas mean the CNN is better.",
            "",
            "| Split | Horizon | MAE Delta | RMSE Delta | IoU Delta |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in comparison_rows:
        lines.append(
            f"| {row['split']} | +{row['horizon_days']} | {row['mae_delta']:.4f} | "
            f"{row['rmse_delta']:.4f} | {row['iou_delta']:.4f} |"
        )
    lines.extend(["", "## Notes", "", "- Metrics are computed only inside `VALID_ICE_MASK`.", ""])
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--enable-regime-weights", action="store_true")
    parser.add_argument("--disable-regime-weights", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--sic-history-days", type=int, default=DEFAULT_SIC_HISTORY_DAYS)
    parser.add_argument("--model", choices=["residual_cnn", "residual_dilated_cnn", "residual_unet"], default="residual_cnn")
    parser.add_argument("--feature-set", choices=["full", "sic_only"], default="full")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    regime_weights_enabled = args.enable_regime_weights and not args.disable_regime_weights

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    arrays, split, mask_np, times = load_arrays()
    target_weights = make_target_weights(times, enabled=regime_weights_enabled)
    train_idx = make_indices(split, "train", args.sic_history_days)
    val_idx = make_indices(split, "val", args.sic_history_days)
    test_idx = make_indices(split, "test", args.sic_history_days)
    print(f"indices: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}", flush=True)
    input_channels = {"full": args.sic_history_days + 4, "sic_only": args.sic_history_days}[args.feature_set]

    train_loader = DataLoader(
        IceWindowDataset(arrays, train_idx, target_weights, args.sic_history_days, args.feature_set),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        IceWindowDataset(arrays, val_idx, target_weights, args.sic_history_days, args.feature_set),
        batch_size=args.batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        IceWindowDataset(arrays, test_idx, target_weights, args.sic_history_days, args.feature_set),
        batch_size=args.batch_size,
        shuffle=False,
    )

    model = build_model(
        args.model,
        in_channels=input_channels,
        out_channels=len(HORIZONS),
        sic_history_days=args.sic_history_days,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    mask = torch.from_numpy(mask_np.astype("float32")).to(device)[None, None, :, :]

    best_state = None
    best_val = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        part_sums = {"mse": 0.0, "mae": 0.0, "dice": 0.0, "bce": 0.0}
        batches = 0
        for x, y, sample_weights in train_loader:
            x = x.to(device)
            y = y.to(device)
            sample_weights = sample_weights.to(device)[:, :, None, None]
            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            loss, parts = forecast_loss(pred, y, mask, sample_weights)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach().cpu())
            for key, value in parts.items():
                part_sums[key] += value
            batches += 1

        val_metrics = evaluate_model(model, val_loader, mask_np, device)
        val_rmse_mean = float(np.mean([row["rmse"] for row in val_metrics.values()]))
        train_loss = loss_sum / max(batches, 1)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_mse": part_sums["mse"] / max(batches, 1),
            "train_mae": part_sums["mae"] / max(batches, 1),
            "train_dice": part_sums["dice"] / max(batches, 1),
            "train_bce": part_sums["bce"] / max(batches, 1),
            "val_rmse_mean": val_rmse_mean,
        }
        history.append(row)
        print(
            f"epoch={epoch} train_loss={train_loss:.6f} train_mae={row['train_mae']:.6f} "
            f"val_rmse_mean={val_rmse_mean:.4f}",
            flush=True,
        )
        if val_rmse_mean < best_val:
            best_val = val_rmse_mean
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "sic_history_days": args.sic_history_days,
                "horizons": list(HORIZONS),
                "input_channels": input_channels,
                "model": args.model,
                "feature_set": args.feature_set,
                "max_delta_normalized_sic": model.max_delta,
                "regime_weights_enabled": regime_weights_enabled,
            },
        },
        out_dir / "model.pt",
    )

    metrics_by_split = {
        "val": evaluate_model(model, val_loader, mask_np, device),
        "test": evaluate_model(model, test_loader, mask_np, device),
    }
    persistence_by_split = {
        "val": evaluate_persistence(val_loader, mask_np, args.sic_history_days),
        "test": evaluate_persistence(test_loader, mask_np, args.sic_history_days),
    }
    write_reports(
        history,
        metrics_by_split,
        persistence_by_split,
        {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "device": str(device),
            "train_samples": len(train_idx),
            "val_samples": len(val_idx),
            "test_samples": len(test_idx),
            "regime_weights_enabled": regime_weights_enabled,
            "sic_history_days": args.sic_history_days,
            "model": args.model,
            "feature_set": args.feature_set,
        },
        out_dir,
    )
    for split_name, metrics in metrics_by_split.items():
        for h, row in metrics.items():
            base = persistence_by_split[split_name][h]
            print(
                f"{split_name} +{h}: MAE={row['mae']:.4f} RMSE={row['rmse']:.4f} "
                f"IoU={row['iou_ice_15']:.4f} Dice={row['dice_ice_15']:.4f} "
                f"(vs persistence dMAE={row['mae'] - base['mae']:.4f} dRMSE={row['rmse'] - base['rmse']:.4f})",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
