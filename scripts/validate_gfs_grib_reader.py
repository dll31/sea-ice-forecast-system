from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path


ROOT = Path(".")
QC_INVENTORY = ROOT / "data" / "reports" / "gfs_qc_inventory.csv"
REPORT_CSV = ROOT / "data" / "reports" / "gfs_grib_reader_inventory.csv"
REPORT_MD = ROOT / "data" / "reports" / "gfs_grib_reader_summary.md"


def configure_ecmwflibs() -> str:
    import ecmwflibs

    lib_dir = Path(ecmwflibs.__file__).parent
    os.environ.setdefault("ECCODES_PYTHON_USE_FINDLIBS", "1")
    os.environ["PATH"] = str(lib_dir) + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(lib_dir))
    return str(lib_dir)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return [row for row in csv.DictReader(f) if row.get("ok") == "1"]


def stats_for_file(path: Path) -> tuple[dict[str, float], list[str]]:
    import xarray as xr

    issues = []
    stats: dict[str, float] = {}
    try:
        ds10 = xr.open_dataset(
            path,
            engine="cfgrib",
            backend_kwargs={
                "indexpath": "",
                "filter_by_keys": {"typeOfLevel": "heightAboveGround", "level": 10},
            },
        )
        for var in ["u10", "v10"]:
            if var not in ds10:
                issues.append(f"missing_{var}")
            else:
                arr = ds10[var]
                stats[f"{var}_min"] = float(arr.min())
                stats[f"{var}_max"] = float(arr.max())
                stats[f"{var}_mean"] = float(arr.mean())
        stats["latitude_size"] = int(ds10.sizes["latitude"])
        stats["longitude_size"] = int(ds10.sizes["longitude"])
        stats["lat_min"] = float(ds10.latitude.min())
        stats["lat_max"] = float(ds10.latitude.max())
        stats["lon_min"] = float(ds10.longitude.min())
        stats["lon_max"] = float(ds10.longitude.max())
        ds10.close()
    except Exception as exc:
        issues.append(f"read_10m_failed:{type(exc).__name__}:{exc}")

    try:
        ds2 = xr.open_dataset(
            path,
            engine="cfgrib",
            backend_kwargs={
                "indexpath": "",
                "filter_by_keys": {"typeOfLevel": "heightAboveGround", "level": 2},
            },
        )
        if "t2m" not in ds2:
            issues.append("missing_t2m")
        else:
            arr = ds2["t2m"]
            stats["t2m_min"] = float(arr.min())
            stats["t2m_max"] = float(arr.max())
            stats["t2m_mean"] = float(arr.mean())
        ds2.close()
    except Exception as exc:
        issues.append(f"read_2m_failed:{type(exc).__name__}:{exc}")

    for var in ["u10", "v10"]:
        if f"{var}_min" in stats and (stats[f"{var}_min"] < -80 or stats[f"{var}_max"] > 80):
            issues.append(f"{var}_range_suspicious")
    if "t2m_min" in stats and (stats["t2m_min"] < 180 or stats["t2m_max"] > 330):
        issues.append("t2m_range_suspicious")

    return stats, issues


def write_csv(rows: list[dict[str, object]]) -> None:
    REPORT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "source_date",
        "cycle",
        "forecast_hour",
        "valid_date",
        "path",
        "latitude_size",
        "longitude_size",
        "lat_min",
        "lat_max",
        "lon_min",
        "lon_max",
        "u10_min",
        "u10_max",
        "u10_mean",
        "v10_min",
        "v10_max",
        "v10_mean",
        "t2m_min",
        "t2m_max",
        "t2m_mean",
        "issues",
        "ok",
    ]
    with REPORT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(rows: list[dict[str, object]], lib_dir: str) -> None:
    total = len(rows)
    ok = sum(1 for row in rows if row["ok"] == "1")
    issue_rows = [row for row in rows if row["ok"] != "1"]
    lines = [
        "# GFS GRIB Reader Validation",
        "",
        f"- ecCodes library dir: `{lib_dir}`",
        f"- Input QC inventory: `{QC_INVENTORY}`",
        f"- Output inventory: `{REPORT_CSV}`",
        f"- Rows: `{total}`",
        f"- OK rows: `{ok}`",
        f"- Issue rows: `{len(issue_rows)}`",
        "",
        "## Variables",
        "",
        "- `u10`, `v10`: read from `heightAboveGround=10`.",
        "- `t2m`: read from `heightAboveGround=2`.",
        "",
        "## Row Issues",
        "",
    ]
    if issue_rows:
        for row in issue_rows:
            lines.append(f"- `{row['source_date']} {row['forecast_hour']}`: {row['issues']}")
    else:
        lines.append("- none")
    lines.extend(
        [
            "",
            "## Result",
            "",
            "- GFS GRIB reader: `ready for processing`." if not issue_rows else "- GFS GRIB reader: `not ready`.",
            "",
        ]
    )
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, default=QC_INVENTORY)
    args = parser.parse_args()

    lib_dir = configure_ecmwflibs()
    rows = []
    for row in read_rows(args.inventory):
        stats, issues = stats_for_file(Path(row["path"]))
        out = {
            "source_date": row["source_date"],
            "cycle": row["cycle"],
            "forecast_hour": row["forecast_hour"],
            "valid_date": row["valid_date"],
            "path": row["path"],
            **stats,
            "issues": ";".join(issues),
            "ok": "1" if not issues else "0",
        }
        rows.append(out)
        print(f"{row['source_date']} {row['forecast_hour']}: {'ok' if not issues else ';'.join(issues)}", flush=True)

    write_csv(rows)
    write_summary(rows, lib_dir)
    issue_count = sum(1 for row in rows if row["ok"] != "1")
    print(f"issues={issue_count} summary={REPORT_MD}", flush=True)
    return 1 if issue_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
