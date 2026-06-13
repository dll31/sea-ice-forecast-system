from __future__ import annotations

import csv
import hashlib
import re
from datetime import date, datetime
from pathlib import Path


ROOT = Path(".")
SWITCH = date(2023, 4, 25)
PATTERN = re.compile(r"ice_conc_nh_polstere-100_amsr2_(\d{8})1200\.nc$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def product_for_day(day: date) -> str:
    return "OSI-408-a" if day >= SWITCH else "OSI-408"


def main() -> int:
    output = ROOT / "data" / "reports" / "download_inventory.csv"
    rows = []
    for directory in [
        ROOT / "data" / "raw" / "osi_saf" / "osi_408",
        ROOT / "data" / "raw" / "osi_saf" / "osi_408a",
    ]:
        for path in directory.glob("*.nc"):
            match = PATTERN.match(path.name)
            if not match:
                continue
            day = datetime.strptime(match.group(1), "%Y%m%d").date()
            rows.append(
                [
                    day.isoformat(),
                    "OSI SAF",
                    product_for_day(day),
                    "SIC",
                    str(path.resolve()),
                    path.stat().st_size,
                    sha256_file(path),
                    "downloaded",
                    "rebuilt from local files",
                ]
            )
    rows.sort(key=lambda row: row[0])
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "date",
                "source",
                "product_id",
                "variable",
                "local_path",
                "file_size_bytes",
                "checksum_sha256",
                "status",
                "notes",
            ]
        )
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
