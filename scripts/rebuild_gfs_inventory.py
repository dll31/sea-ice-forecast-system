from __future__ import annotations

import csv
import hashlib
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path


ROOT = Path(".")
RAW_DIR = ROOT / "data" / "raw" / "gfs"
REPORT = ROOT / "data" / "reports" / "gfs_download_inventory.csv"
PATTERN = re.compile(r"gfs\.t(?P<cycle>\d{2})z\.pgrb2\.0p25\.f(?P<lead>\d{3})\.barents_kara\.grib2$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def looks_like_html(path: Path) -> bool:
    with path.open("rb") as f:
        head = f.read(512).lstrip().lower()
    return head.startswith(b"<!doctype html") or head.startswith(b"<html") or b"<title>" in head


def main() -> int:
    rows = []
    for date_dir in sorted(RAW_DIR.glob("gfs.*")):
        if not date_dir.is_dir():
            continue
        ymd = date_dir.name.replace("gfs.", "")
        try:
            source_date = datetime.strptime(ymd, "%Y%m%d").date()
        except ValueError:
            continue
        for path in sorted(date_dir.glob("*/*.barents_kara.grib2")):
            match = PATTERN.match(path.name)
            if not match:
                continue
            cycle = match.group("cycle")
            lead = int(match.group("lead"))
            valid_date = source_date + timedelta(days=lead // 24)
            size = path.stat().st_size
            status = "exists" if size > 0 and not looks_like_html(path) else "failed"
            rows.append(
                {
                    "source_date": source_date.isoformat(),
                    "cycle": cycle,
                    "forecast_hour": f"f{lead:03d}",
                    "valid_date": valid_date.isoformat(),
                    "url": "rebuilt_from_local_raw",
                    "path": str(path),
                    "size_bytes": size,
                    "sha256": sha256_file(path) if status == "exists" else "",
                    "status": status,
                    "error": "" if status == "exists" else "invalid_local_file",
                    "downloaded_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
                }
            )

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "source_date",
        "cycle",
        "forecast_hour",
        "valid_date",
        "url",
        "path",
        "size_bytes",
        "sha256",
        "status",
        "error",
        "downloaded_at_utc",
    ]
    with REPORT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    failed = sum(1 for row in rows if row["status"] != "exists")
    print(f"rows={len(rows)} failed={failed} inventory={REPORT}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
