from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(".")
OUT_DIR = ROOT / "data" / "reports" / "gfs_style_ensemble"


def main() -> int:
    payload = {
        "name": "gfs_style_mean_ensemble",
        "mode": "mean",
        "primary_model": {
            "name": "residual_dilated_cnn_short_focus_delta035_60ep",
            "path": "data/reports/gfs_style_cnn_experiments/dilated_short_focus_delta035_60ep/model.pt",
            "role": "best single model by seasonal adapter benchmark",
        },
        "secondary_model": {
            "name": "residual_unet_front_loaded_delta035_60ep",
            "path": "data/reports/gfs_style_cnn_experiments/unet_front_loaded_delta035_60ep/model.pt",
            "role": "strong complementary candidate with stable win counts",
        },
        "benchmark": {
            "source_dates": 8,
            "rows": 56,
            "mean_style_minus_adapter_dmae": -0.5744,
            "mean_style_minus_adapter_drmse": -0.9620,
            "mean_style_minus_adapter_diou15": 0.0418,
            "mae_wins_vs_adapter": "36/56",
            "rmse_wins_vs_adapter": "38/56",
            "iou_wins_vs_adapter": "37/56",
            "mean_dmae_vs_persistence": -0.3850,
            "mean_drmse_vs_persistence": -1.4370,
            "mean_diou15_vs_persistence": 0.0553,
        },
        "notes": [
            "This is currently the best operational candidate by average seasonal benchmark metrics.",
            "The promoted single model remains data/reports/gfs_style_cnn/model.pt for simple single-model inference.",
            "Use scripts/build_gfs_style_ensemble.py or scripts/run_gfs_style_ensemble_batch.py for ensemble forecast/backtest generation.",
        ],
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "best_config.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {OUT_DIR / 'best_config.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
