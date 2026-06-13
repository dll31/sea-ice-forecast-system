from __future__ import annotations

import argparse
from datetime import date, datetime
from pathlib import Path

import cdsapi


VARS = [
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "2m_temperature",
    "sea_surface_temperature",
]

REGION_PRESETS = {
    "mvp": {
        "area": [81, 29, 69, 76],
        "output_dir": Path("data") / "raw" / "era5",
    },
    "full": {
        "area": [83, 19, 67, 91],
        "output_dir": Path("data") / "raw" / "era5_full",
    },
}


def parse_date(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()


def month_iter(start: date, end: date):
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        yield year, month
        month += 1
        if month == 13:
            year += 1
            month = 1


def days_for_month(year: int, month: int, start: date, end: date) -> list[str]:
    first = date(year, month, 1)
    next_month = date(year + (month == 12), 1 if month == 12 else month + 1, 1)
    last = next_month.fromordinal(next_month.toordinal() - 1)
    lo = max(first, start)
    hi = min(last, end)
    return [f"{d:02d}" for d in range(lo.day, hi.day + 1)]


def main() -> int:
    parser = argparse.ArgumentParser(description="Submit ERA5 monthly downloads for Barents-Kara datasets.")
    parser.add_argument("--start", default="2022-05-01")
    parser.add_argument("--end", default="2026-04-25")
    parser.add_argument("--root", default=".")
    parser.add_argument("--region", choices=["mvp", "full"], default="mvp")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--north", type=float)
    parser.add_argument("--west", type=float)
    parser.add_argument("--south", type=float)
    parser.add_argument("--east", type=float)
    parser.add_argument("--min-existing-size-mb", type=float, default=10.0)
    args = parser.parse_args()

    root = Path(args.root).resolve()
    start = parse_date(args.start)
    end = parse_date(args.end)
    preset = REGION_PRESETS[args.region]
    output_dir = args.output_dir or preset["output_dir"]
    output_dir = output_dir if output_dir.is_absolute() else root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    area = list(preset["area"])
    min_existing_size = int(args.min_existing_size_mb * 1024 * 1024)
    custom_area_values = [args.north, args.west, args.south, args.east]
    if any(value is not None for value in custom_area_values):
        if not all(value is not None for value in custom_area_values):
            raise SystemExit("Pass all custom area bounds: --north --west --south --east")
        area = [args.north, args.west, args.south, args.east]

    cds_config = Path.home() / ".cdsapirc"
    if not cds_config.exists():
        raise SystemExit(
            "CDS credentials not found. Create %USERPROFILE%\\.cdsapirc with your CDS API url/key, "
            "then rerun this script."
        )

    client = cdsapi.Client()
    for year, month in month_iter(start, end):
        target = output_dir / f"era5_single_levels_{year}_{month:02d}.nc"
        if target.exists() and target.stat().st_size > 0:
            if target.stat().st_size >= min_existing_size:
                print(f"exists {target}")
                continue
            print(f"remove incomplete {target} size={target.stat().st_size}")
            target.unlink()

        request = {
            "product_type": ["reanalysis"],
            "variable": VARS,
            "year": [str(year)],
            "month": [f"{month:02d}"],
            "day": days_for_month(year, month, start, end),
            "time": [f"{h:02d}:00" for h in range(24)],
            "data_format": "netcdf",
            "download_format": "unarchived",
            "area": area,
        }
        print(f"retrieve {year}-{month:02d} -> {target}")
        client.retrieve("reanalysis-era5-single-levels", request, str(target))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
