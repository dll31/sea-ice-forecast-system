from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import xarray as xr


ROOT = Path(__file__).resolve().parents[2]
SIC_ZARR = ROOT / "data" / "processed" / "barents_kara_full.zarr"
TMP_ZARR = ROOT / "data" / "processed" / "barents_kara_full.refresh_tmp.zarr"
BACKUP_ZARR = ROOT / "data" / "processed" / "barents_kara_full.refresh_backup.zarr"
DATASET_START = "2022-05-01"


def date_string(value: object) -> str:
    return str(value)[:10]


def run_step(args: list[str]) -> None:
    print(f"{sys.executable} {' '.join(args)}", flush=True)
    result = subprocess.run([sys.executable, *args], cwd=ROOT, text=True, check=False)
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def zarr_has_operational_history(path: Path, source_date: str, history_days: int) -> bool:
    if not path.exists():
        return False
    ds = xr.open_zarr(path, consolidated=True)
    try:
        dates = [date_string(value) for value in ds.time.values]
    finally:
        ds.close()
    if source_date not in dates:
        return False
    index = dates.index(source_date)
    return index >= history_days - 1


def zarr_last_date(path: Path) -> str | None:
    if not path.exists():
        return None
    ds = xr.open_zarr(path, consolidated=True)
    try:
        if len(ds.time) == 0:
            return None
        return date_string(ds.time.values[-1])
    finally:
        ds.close()


def replace_zarr_atomically(tmp: Path, target: Path, backup: Path) -> None:
    if backup.exists():
        shutil.rmtree(backup)
    if target.exists():
        target.rename(backup)
    try:
        tmp.rename(target)
    except Exception:
        if target.exists():
            shutil.rmtree(target)
        if backup.exists():
            backup.rename(target)
        raise
    if backup.exists():
        shutil.rmtree(backup)


def main() -> int:
    parser = argparse.ArgumentParser(description="Ensure the full-region SIC Zarr contains the requested source date.")
    parser.add_argument("--date", required=True, help="Forecast source date YYYY-MM-DD")
    parser.add_argument("--zarr", type=Path, default=SIC_ZARR)
    parser.add_argument("--history-days", type=int, default=3)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    source_date = datetime.strptime(args.date, "%Y-%m-%d").date()
    source_date_str = source_date.isoformat()

    if zarr_has_operational_history(args.zarr, source_date_str, args.history_days):
        print(f"SIC source already contains {source_date_str} with {args.history_days} history days: {args.zarr}", flush=True)
        return 0

    history_start = source_date - timedelta(days=args.history_days - 1)
    last_date_str = zarr_last_date(args.zarr)
    if last_date_str is None:
        download_start = DATASET_START
    else:
        last_date = datetime.strptime(last_date_str, "%Y-%m-%d").date()
        download_start = min(last_date + timedelta(days=1), history_start).isoformat()

    if not args.skip_download:
        run_step(
            [
                "scripts/download_osi_saf.py",
                "--start",
                download_start,
                "--end",
                source_date_str,
                "--retries",
                str(args.retries),
            ]
        )
        run_step(["scripts/rebuild_osi_saf_inventory.py"])

    if TMP_ZARR.exists():
        shutil.rmtree(TMP_ZARR)
    run_step(
        [
            "scripts/build_mvp_zarr.py",
            "--region",
            "full",
            "--start",
            DATASET_START,
            "--end",
            source_date_str,
            "--sic-only",
            "--output",
            str(TMP_ZARR),
            "--overwrite",
        ]
    )

    if not zarr_has_operational_history(TMP_ZARR, source_date_str, args.history_days):
        raise SystemExit(f"temporary SIC Zarr does not contain required date/history: {TMP_ZARR}")

    replace_zarr_atomically(TMP_ZARR, args.zarr, BACKUP_ZARR)
    print(f"SIC source updated through {source_date_str}: {args.zarr}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
