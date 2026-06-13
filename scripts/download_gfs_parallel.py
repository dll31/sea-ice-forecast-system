from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta
from pathlib import Path

from download_gfs import (
    LEADS,
    build_aws_url,
    build_nomads_url,
    date_range,
    download,
    download_aws_filtered,
    output_path,
    parse_date,
    sha256_file,
)


REPORT = Path("data") / "reports" / "gfs_download_inventory.csv"


def download_task(source_date, cycle: str, lead: int, source: str, retries: int, overwrite: bool) -> dict[str, object]:
    valid_date = source_date + timedelta(days=lead // 24)
    path = output_path(source_date, cycle, lead)
    if source == "nomads":
        url = build_nomads_url(source_date, cycle, lead)
        status, error = download(url, path, retries, overwrite)
    else:
        status, error, url = download_aws_filtered(source_date, cycle, lead, path, retries, overwrite)
    size = path.stat().st_size if path.exists() else 0
    digest = sha256_file(path) if path.exists() and size > 0 else ""
    return {
        "source_date": source_date.isoformat(),
        "cycle": cycle,
        "forecast_hour": f"f{lead:03d}",
        "valid_date": valid_date.isoformat(),
        "url": url,
        "path": str(path),
        "size_bytes": size,
        "sha256": digest,
        "status": status,
        "error": error,
        "downloaded_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }


def write_inventory(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--cycle", default="00", choices=["00", "06", "12", "18"])
    parser.add_argument("--source", default="aws", choices=["aws", "nomads"])
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--inventory", type=Path, default=REPORT)
    args = parser.parse_args()

    tasks = [
        (source_date, args.cycle, lead, args.source, args.retries, args.overwrite)
        for source_date in date_range(parse_date(args.start), parse_date(args.end))
        for lead in LEADS
    ]
    rows = []
    ok = 0
    failed = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = [executor.submit(download_task, *task) for task in tasks]
        for i, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            rows.append(row)
            if row["status"] in {"downloaded", "exists"}:
                ok += 1
            else:
                failed += 1
            print(
                f"[{i}/{len(tasks)}] {row['source_date']} {row['cycle']} {row['forecast_hour']}: "
                f"{row['status']} size={row['size_bytes']} error={row['error']}",
                flush=True,
            )
    rows.sort(key=lambda row: (str(row["source_date"]), str(row["cycle"]), str(row["forecast_hour"])))
    write_inventory(rows, args.inventory)
    print(f"ok={ok} failed={failed} inventory={args.inventory}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
