from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from ftplib import FTP, error_perm
from pathlib import Path


FTP_HOST = "osisaf.met.no"
FTP_BASE = "/archive/ice/conc_amsr"
FILENAME_TEMPLATE = "ice_conc_nh_polstere-100_amsr2_{yyyymmdd}1200.nc"
PRODUCT_SWITCH_DATE = date(2023, 4, 25)


@dataclass(frozen=True)
class DownloadItem:
    day: date
    product_id: str
    remote_path: str
    local_path: Path


def parse_date(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()


def daterange(start: date, end: date):
    current = start
    while current <= end:
        yield current
        current += timedelta(days=1)


def product_for_day(day: date) -> str:
    return "OSI-408-a" if day >= PRODUCT_SWITCH_DATE else "OSI-408"


def local_dir_for_product(root: Path, product_id: str) -> Path:
    name = "osi_408a" if product_id == "OSI-408-a" else "osi_408"
    return root / "data" / "raw" / "osi_saf" / name


def build_item(root: Path, day: date) -> DownloadItem:
    product_id = product_for_day(day)
    yyyymmdd = day.strftime("%Y%m%d")
    filename = FILENAME_TEMPLATE.format(yyyymmdd=yyyymmdd)
    remote_path = f"{FTP_BASE}/{day:%Y}/{day:%m}/{filename}"
    local_path = local_dir_for_product(root, product_id) / filename
    return DownloadItem(day, product_id, remote_path, local_path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_inventory(path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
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


def append_inventory(path: Path, item: DownloadItem, status: str, notes: str = "") -> None:
    checksum = ""
    size = ""
    if item.local_path.exists():
        size = str(item.local_path.stat().st_size)
        if status in {"downloaded", "exists"}:
            checksum = sha256_file(item.local_path)
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                item.day.isoformat(),
                "OSI SAF",
                item.product_id,
                "SIC",
                str(item.local_path),
                size,
                checksum,
                status,
                notes,
            ]
        )


def remote_size(ftp: FTP, remote_path: str) -> int | None:
    try:
        return ftp.size(remote_path)
    except Exception:
        return None


def download_one_on_connection(ftp: FTP, item: DownloadItem, inventory: Path, overwrite: bool) -> str:
    item.local_path.parent.mkdir(parents=True, exist_ok=True)

    expected_size = remote_size(ftp, item.remote_path)
    if item.local_path.exists() and not overwrite:
        if expected_size is None or item.local_path.stat().st_size == expected_size:
            append_inventory(inventory, item, "exists")
            return "exists"
        item.local_path.unlink()

    tmp = item.local_path.with_suffix(item.local_path.suffix + ".part")
    if tmp.exists():
        tmp.unlink()

    try:
        with tmp.open("wb") as f:
            ftp.retrbinary(f"RETR {item.remote_path}", f.write)
        tmp.replace(item.local_path)
        append_inventory(inventory, item, "downloaded")
        return "downloaded"
    except error_perm as exc:
        if tmp.exists():
            tmp.unlink()
        append_inventory(inventory, item, "missing", str(exc))
        return "missing"
    except Exception as exc:
        if tmp.exists():
            tmp.unlink()
        append_inventory(inventory, item, "failed", repr(exc))
        return "failed"


def download_one(item: DownloadItem, inventory: Path, overwrite: bool, retries: int) -> str:
    last_status = "failed"
    for attempt in range(1, retries + 1):
        try:
            with FTP(FTP_HOST, timeout=90) as ftp:
                ftp.login()
                status = download_one_on_connection(ftp, item, inventory, overwrite)
            if status != "failed":
                return status
            last_status = status
        except Exception as exc:
            append_inventory(inventory, item, "failed", f"attempt {attempt}/{retries}: {exc!r}")
            last_status = "failed"
        if attempt < retries:
            time.sleep(min(30, 3 * attempt))
    return last_status


def main() -> int:
    parser = argparse.ArgumentParser(description="Download OSI SAF AMSR2 NH SIC files for the MVP dataset.")
    parser.add_argument("--start", default="2022-05-01")
    parser.add_argument("--end", default="2026-04-25")
    parser.add_argument("--root", default=".")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Download at most N dates; 0 means no limit.")
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    root = Path(args.root).resolve()
    start = parse_date(args.start)
    end = parse_date(args.end)
    inventory = root / "data" / "reports" / "download_inventory.csv"
    ensure_inventory(inventory)

    items = [build_item(root, day) for day in daterange(start, end)]
    if args.limit:
        items = items[: args.limit]

    counts = {"downloaded": 0, "exists": 0, "missing": 0, "failed": 0}
    for i, item in enumerate(items, start=1):
        status = download_one(item, inventory, args.overwrite, args.retries)
        counts[status] = counts.get(status, 0) + 1
        print(f"[{i}/{len(items)}] {item.day} {item.product_id} {status} {item.local_path.name}", flush=True)

    print("summary", counts)
    return 1 if counts.get("failed") else 0


if __name__ == "__main__":
    sys.exit(main())
