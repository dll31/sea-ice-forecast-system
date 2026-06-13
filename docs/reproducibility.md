# Reproducibility

## Environment

Install backend and scientific dependencies:

```powershell
pip install -r web\backend\requirements.txt
```

Install frontend dependencies:

```powershell
cd web\frontend
npm ci
```

## Required Data

Raw and processed datasets are not included in the repository. Prepare or mount:

```text
data/raw/
data/processed/
data/reports/
web/data/
site/data/
```

The main processed datasets expected by the training and operational scripts are
Zarr stores with SIC history and GFS forecast fields for the Barents-Kara
region.

## Data Preparation

Typical commands:

```powershell
python scripts\download_osi_saf.py --start YYYY-MM-DD --end YYYY-MM-DD
python scripts\download_gfs.py --start YYYY-MM-DD --end YYYY-MM-DD --cycle 00 --source aws
python scripts\qc_osi_saf_download.py
python scripts\qc_gfs_download.py
python scripts\build_gfs_zarr.py --overwrite
python scripts\qc_gfs_zarr.py
```

## Training

Example model training commands:

```powershell
python scripts\train_gfs_style_cnn.py --model residual_dilated_cnn --epochs 60 --lr 0.00003 --horizon-weight-mode short_focus --max-delta 0.35
python scripts\train_gfs_style_cnn.py --model residual_unet --epochs 60 --lr 0.00003 --horizon-weight-mode front_loaded --max-delta 0.35
python scripts\train_gfs_style_cnn.py --model horizon_conv_gru --epochs 60 --lr 0.00003 --horizon-weight-mode short_focus --max-delta 0.35
```

## Evaluation

```powershell
python scripts\evaluate_scientific_baselines.py --bootstrap 2000
python scripts\summarize_model_ablation.py --bootstrap 2000
python scripts\analyze_weak_regime_errors.py --overwrite
```

The compact results used for the public model claims are stored in `reports/`.
