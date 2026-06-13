from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import date, datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VALID_CYCLES = {"00", "06", "12", "18"}


class StepError(RuntimeError):
    def __init__(self, args: list[str], returncode: int) -> None:
        self.args_list = args
        self.returncode = returncode
        super().__init__(f"Command failed with exit code {returncode}: {sys.executable} {' '.join(args)}")


def parse_date(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()


def command_text(args: list[str]) -> str:
    return f"{sys.executable} {' '.join(args)}"


def run_step(args: list[str], *, check: bool = True) -> int:
    print(command_text(args), flush=True)
    result = subprocess.run([sys.executable, *args], cwd=ROOT, text=True, check=False)
    if check and result.returncode != 0:
        raise StepError(args, result.returncode)
    return int(result.returncode)


def check_step(args: list[str]) -> bool:
    return run_step(args, check=False) == 0


def download_gfs(source_date: str, cycle: str, source: str, retries: int) -> None:
    args = [
        "scripts/download_gfs.py",
        "--start",
        source_date,
        "--end",
        source_date,
        "--cycle",
        cycle,
        "--retries",
        str(retries),
    ]
    if source == "aws":
        args.extend(["--source", "aws"])
        run_step(args)
        return
    if source == "nomads":
        try:
            run_step(args)
            return
        except StepError:
            print("NOMADS download failed; retrying with AWS backfill.", flush=True)
            aws_args = [
                "scripts/download_gfs.py",
                "--start",
                source_date,
                "--end",
                source_date,
                "--cycle",
                cycle,
                "--source",
                "aws",
                "--retries",
                str(retries),
            ]
            run_step(aws_args)
            return
    raise ValueError(f"unsupported source: {source}")


def run_pipeline(args: argparse.Namespace) -> None:
    source_date = parse_date(args.date).isoformat()
    cycle = str(args.cycle)
    if cycle not in VALID_CYCLES:
        raise SystemExit(f"--cycle must be one of {sorted(VALID_CYCLES)}")

    run_step(["site/scripts/update_sic_source.py", "--date", source_date, "--retries", str(args.retries)])
    run_step(["site/scripts/check_refresh_date.py", "--date", source_date])
    download_gfs(source_date, cycle, args.source, args.retries)
    run_step(["scripts/qc_gfs_download.py"])
    run_step(["scripts/validate_gfs_grib_reader.py"])
    run_step(["scripts/build_gfs_zarr.py", "--overwrite"])
    run_step(["scripts/qc_gfs_zarr.py"])
    run_step(
        [
            "scripts/build_gfs_zarr.py",
            "--target-zarr",
            "data/processed/barents_kara_full.zarr",
            "--out",
            "data/processed/gfs_barents_kara_full_forecasts.zarr",
            "--report",
            "data/reports/gfs_full_region_zarr_summary.md",
            "--overwrite",
        ]
    )
    run_step(
        [
            "scripts/qc_gfs_zarr.py",
            "--zarr",
            "data/processed/gfs_barents_kara_full_forecasts.zarr",
            "--target-zarr",
            "data/processed/barents_kara_full.zarr",
            "--report",
            "data/reports/gfs_full_region_zarr_qc_summary.md",
        ]
    )

    legacy_available = check_step(
        [
            "site/scripts/check_refresh_date.py",
            "--date",
            source_date,
            "--zarr",
            "data/processed/mvp_barents_kara.zarr",
        ]
    )
    if legacy_available and not args.skip_legacy:
        run_step(["scripts/predict_mvp_cnn_gfs_adapter.py", "--source-date", source_date])
        if (ROOT / "data" / "reports" / "gfs_style_cnn" / "model.pt").exists():
            run_step(["scripts/predict_gfs_style_cnn.py", "--source-date", source_date])
    elif args.skip_legacy:
        print("Skipping legacy MVP/GFS-style forecasts because --skip-legacy was passed.", flush=True)
    else:
        print(
            f"Skipping legacy MVP/GFS-style forecasts because {source_date} is not available in data/processed/mvp_barents_kara.zarr.",
            flush=True,
        )

    run_step(
        [
            "scripts/predict_full_region_learned_selector.py",
            "--source-date",
            source_date,
            "--out-dir",
            "data/reports/gfs_style_full_region/selector_forecasts_calibrated",
            "--enable-open-water-postprocess",
        ]
    )
    run_step(["scripts/validate_operational_forecasts.py"])
    run_step(["site/scripts/export_site_data.py"])
    run_step(["site/scripts/export_site_data.py", "--out-dir", "web/data"])
    print(f"Dashboard data refreshed for {source_date} cycle {cycle}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the daily SIC/GFS/model/dashboard refresh pipeline.")
    parser.add_argument("--date", default=datetime.now().strftime("%Y-%m-%d"), help="Forecast source date YYYY-MM-DD")
    parser.add_argument("--cycle", default=os.environ.get("FORECAST_CYCLE", "00"), choices=sorted(VALID_CYCLES))
    parser.add_argument("--source", default=os.environ.get("FORECAST_SOURCE", "nomads"), choices=["nomads", "aws"])
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--skip-legacy", action="store_true", help="Skip legacy MVP/GFS-style forecast generation.")
    args = parser.parse_args()

    run_pipeline(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
