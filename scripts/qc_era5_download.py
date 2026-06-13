from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

import xarray as xr


ROOT = Path(".")
START = date(2022, 5, 1)
END = date(2026, 4, 25)
EXPECTED_VARS = {"u10", "v10", "t2m", "sst"}


def month_iter(start: date, end: date):
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        yield year, month
        month += 1
        if month == 13:
            year += 1
            month = 1


def expected_path(year: int, month: int) -> Path:
    return ROOT / "data" / "raw" / "era5" / f"era5_single_levels_{year}_{month:02d}.nc"


def expected_hours(year: int, month: int) -> tuple[str, str, int]:
    first = date(year, month, 1)
    next_month = date(year + (month == 12), 1 if month == 12 else month + 1, 1)
    last = next_month.fromordinal(next_month.toordinal() - 1)
    lo = max(first, START)
    hi = min(last, END)
    n_days = hi.toordinal() - lo.toordinal() + 1
    return f"{lo.isoformat()}T00:00:00", f"{hi.isoformat()}T23:00:00", n_days * 24


def main() -> int:
    rows = []
    issues = []
    total_size = 0
    for year, month in month_iter(START, END):
        path = expected_path(year, month)
        if not path.exists():
            rows.append([f"{year}-{month:02d}", str(path), "", "", "", "missing", "file not found"])
            issues.append(f"missing {year}-{month:02d}")
            continue
        total_size += path.stat().st_size
        expected_start, expected_end, expected_n = expected_hours(year, month)
        try:
            ds = xr.open_dataset(path)
            vars_found = set(ds.data_vars)
            n_time = int(ds.sizes["valid_time"])
            start_time = str(ds.valid_time.values[0])
            end_time = str(ds.valid_time.values[-1])
            status = "ok"
            notes = ""
            if vars_found != EXPECTED_VARS:
                status = "bad_vars"
                notes += f"vars={sorted(vars_found)} "
            if n_time != expected_n:
                status = "bad_time_count"
                notes += f"n_time={n_time}, expected={expected_n} "
            if not start_time.startswith(expected_start) or not end_time.startswith(expected_end):
                status = "bad_time_range"
                notes += f"range={start_time}..{end_time}, expected={expected_start}..{expected_end} "
            rows.append([f"{year}-{month:02d}", str(path), n_time, start_time, end_time, status, notes])
            if status != "ok":
                issues.append(f"{year}-{month:02d}: {status} {notes}")
            ds.close()
        except Exception as exc:
            rows.append([f"{year}-{month:02d}", str(path), "", "", "", "failed_read", repr(exc)])
            issues.append(f"{year}-{month:02d}: failed_read {exc!r}")

    reports = ROOT / "data" / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    csv_path = reports / "era5_qc_inventory.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["month", "path", "n_valid_time", "start_time", "end_time", "status", "notes"])
        writer.writerows(rows)

    report = reports / "era5_qc_summary.md"
    report.write_text(
        "\n".join(
            [
                "# ERA5 Download QC Summary",
                "",
                "## Период и регион",
                "",
                "- Period: `2022-05-01 - 2026-04-25`",
                "- Requested area: `north 81, west 29, south 69, east 76`",
                "- Variables: `u10`, `v10`, `t2m`, `sst`",
                "",
                "## Покрытие",
                "",
                f"- Expected monthly files: `{len(rows)}`",
                f"- OK monthly files: `{sum(1 for row in rows if row[5] == 'ok')}`",
                f"- Issues: `{len(issues)}`",
                f"- Total size: `{total_size / (1024 ** 3):.2f} GiB`",
                "",
                "## Итог",
                "",
                "- ERA5 raw monthly files: `готовы`." if not issues else "- ERA5 raw monthly files: `не готовы`.",
                "",
                "## Issues",
                "",
                *(f"- {issue}" for issue in issues),
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"months={len(rows)} issues={len(issues)}")
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
