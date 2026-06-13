from __future__ import annotations

import argparse
import csv
import hashlib
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(".")
RAW_DIR = ROOT / "data" / "raw" / "gfs"
REPORT = ROOT / "data" / "reports" / "gfs_download_inventory.csv"
BASE_URL = "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl"
AWS_BASE_URL = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
LEADS = (24, 48, 72, 96, 120, 144, 168)
BBOX = {
    "leftlon": 14,
    "rightlon": 94,
    "toplat": 82,
    "bottomlat": 67,
}


def parse_date(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()


def date_range(start: date, end: date) -> list[date]:
    days = []
    current = start
    while current <= end:
        days.append(current)
        current += timedelta(days=1)
    return days


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_nomads_url(source_date: date, cycle: str, lead: int) -> str:
    ymd = source_date.strftime("%Y%m%d")
    query = {
        "file": f"gfs.t{cycle}z.pgrb2.0p25.f{lead:03d}",
        "var_UGRD": "on",
        "var_VGRD": "on",
        "var_TMP": "on",
        "lev_10_m_above_ground": "on",
        "lev_2_m_above_ground": "on",
        "subregion": "",
        "leftlon": str(BBOX["leftlon"]),
        "rightlon": str(BBOX["rightlon"]),
        "toplat": str(BBOX["toplat"]),
        "bottomlat": str(BBOX["bottomlat"]),
        "dir": f"/gfs.{ymd}/{cycle}/atmos",
    }
    encoded = []
    for key, value in query.items():
        if key == "dir":
            value = value.replace("/", "%2F")
        encoded.append(f"{key}={value}")
    return f"{BASE_URL}?{'&'.join(encoded)}"


def build_aws_url(source_date: date, cycle: str, lead: int, suffix: str = "") -> str:
    ymd = source_date.strftime("%Y%m%d")
    return f"{AWS_BASE_URL}/gfs.{ymd}/{cycle}/atmos/gfs.t{cycle}z.pgrb2.0p25.f{lead:03d}{suffix}"


def output_path(source_date: date, cycle: str, lead: int) -> Path:
    ymd = source_date.strftime("%Y%m%d")
    return RAW_DIR / f"gfs.{ymd}" / cycle / f"gfs.t{cycle}z.pgrb2.0p25.f{lead:03d}.barents_kara.grib2"


def looks_like_html(path: Path) -> bool:
    with path.open("rb") as f:
        head = f.read(512).lstrip().lower()
    return head.startswith(b"<!doctype html") or head.startswith(b"<html") or b"<title>" in head


def fetch_text(url: str, retries: int) -> tuple[str | None, str]:
    last_error = ""
    for attempt in range(1, retries + 1):
        try:
            request = Request(url, headers={"User-Agent": "magic-sic-mvp/1.0"})
            with urlopen(request, timeout=90) as response:
                return response.read().decode("utf-8"), ""
        except HTTPError as exc:
            last_error = f"http_{exc.code}"
            if exc.code == 404:
                break
        except URLError as exc:
            last_error = f"url_error:{exc.reason}"
        except TimeoutError:
            last_error = "timeout"
        if attempt < retries:
            time.sleep(min(2 * attempt, 10))
    return None, last_error


def wanted_idx_line(parts: list[str]) -> bool:
    if len(parts) < 5:
        return False
    variable = parts[3]
    level = parts[4]
    return (variable == "TMP" and level == "2 m above ground") or (
        variable in {"UGRD", "VGRD"} and level == "10 m above ground"
    )


def parse_idx_ranges(idx_text: str) -> list[tuple[int, int | None, str]]:
    lines = []
    for raw_line in idx_text.splitlines():
        parts = raw_line.split(":")
        if len(parts) < 5:
            continue
        try:
            start = int(parts[1])
        except ValueError:
            continue
        lines.append((start, raw_line, parts))

    selected = []
    for i, (start, raw_line, parts) in enumerate(lines):
        if wanted_idx_line(parts):
            next_start = lines[i + 1][0] if i + 1 < len(lines) else None
            end = next_start - 1 if next_start is not None else None
            selected.append((start, end, raw_line))
    return selected


def download_range(url: str, start: int, end: int | None, retries: int) -> tuple[bytes | None, str]:
    range_value = f"bytes={start}-" if end is None else f"bytes={start}-{end}"
    last_error = ""
    for attempt in range(1, retries + 1):
        try:
            request = Request(
                url,
                headers={
                    "User-Agent": "magic-sic-mvp/1.0",
                    "Range": range_value,
                },
            )
            with urlopen(request, timeout=120) as response:
                return response.read(), ""
        except HTTPError as exc:
            last_error = f"http_{exc.code}"
            if exc.code == 404:
                break
        except URLError as exc:
            last_error = f"url_error:{exc.reason}"
        except TimeoutError:
            last_error = "timeout"
        if attempt < retries:
            time.sleep(min(2 * attempt, 10))
    return None, last_error


def grib_message_length(head: bytes) -> int | None:
    if len(head) < 16 or not head.startswith(b"GRIB"):
        return None
    return int.from_bytes(head[8:16], "big")


def find_grib_message_range(url: str, idx_start: int, retries: int, search_window: int = 5_000_000) -> tuple[tuple[int, int] | None, str]:
    head, error = download_range(url, idx_start, idx_start + 15, retries)
    if head is None:
        return None, f"head:{error}"
    if head.startswith(b"GRIB"):
        length = grib_message_length(head)
        if length is None:
            return None, "bad_grib_header"
        return (idx_start, idx_start + length - 1), ""

    scan_start = max(0, idx_start - search_window)
    scan, error = download_range(url, scan_start, idx_start + 15, retries)
    if scan is None:
        return None, f"scan:{error}"
    rel = scan.rfind(b"GRIB")
    if rel < 0:
        return None, "grib_signature_not_found_near_idx_offset"

    grib_start = scan_start + rel
    header = scan[rel : rel + 16]
    if len(header) < 16:
        header, error = download_range(url, grib_start, grib_start + 15, retries)
        if header is None:
            return None, f"header:{error}"
    length = grib_message_length(header)
    if length is None:
        return None, "bad_grib_header"
    return (grib_start, grib_start + length - 1), ""


def merge_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not ranges:
        return []
    merged = []
    for start, end in sorted(ranges):
        if not merged or start > merged[-1][1] + 1:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    return merged


def download(url: str, path: Path, retries: int, overwrite: bool) -> tuple[str, str]:
    if path.exists() and path.stat().st_size > 0 and not overwrite:
        if looks_like_html(path):
            path.unlink()
        else:
            return "exists", ""

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    last_error = ""
    for attempt in range(1, retries + 1):
        try:
            request = Request(url, headers={"User-Agent": "magic-sic-mvp/1.0"})
            with urlopen(request, timeout=90) as response:
                data = response.read()
            tmp_path.write_bytes(data)
            if tmp_path.stat().st_size == 0:
                last_error = "empty_response"
                tmp_path.unlink(missing_ok=True)
            elif looks_like_html(tmp_path):
                last_error = "html_response"
                tmp_path.unlink(missing_ok=True)
            else:
                tmp_path.replace(path)
                return "downloaded", ""
        except HTTPError as exc:
            last_error = f"http_{exc.code}"
            if exc.code == 404:
                break
        except URLError as exc:
            last_error = f"url_error:{exc.reason}"
        except TimeoutError:
            last_error = "timeout"
        if attempt < retries:
            time.sleep(min(2 * attempt, 10))
    tmp_path.unlink(missing_ok=True)
    return "failed", last_error


def download_aws_filtered(source_date: date, cycle: str, lead: int, path: Path, retries: int, overwrite: bool) -> tuple[str, str, str]:
    data_url = build_aws_url(source_date, cycle, lead)
    idx_url = build_aws_url(source_date, cycle, lead, ".idx")

    if path.exists() and path.stat().st_size > 0 and not overwrite:
        if looks_like_html(path):
            path.unlink()
        else:
            return "exists", "", idx_url

    idx_text, idx_error = fetch_text(idx_url, retries)
    if idx_text is None:
        return "failed", f"idx_{idx_error}", idx_url

    idx_ranges = parse_idx_ranges(idx_text)
    if len(idx_ranges) != 3:
        labels = ";".join(line for _, _, line in idx_ranges)
        return "failed", f"expected_3_messages_got_{len(idx_ranges)}:{labels}", idx_url

    grib_ranges = []
    for start, _, _line in idx_ranges:
        grib_range, error = find_grib_message_range(data_url, start, retries)
        if grib_range is None:
            return "failed", f"resolve_grib_range_{start}:{error}", idx_url
        grib_ranges.append(grib_range)
    ranges = merge_ranges(grib_ranges)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.unlink(missing_ok=True)
    with tmp_path.open("wb") as f:
        for start, end in ranges:
            data, error = download_range(data_url, start, end, retries)
            if data is None:
                tmp_path.unlink(missing_ok=True)
                return "failed", f"range_{start}_{end}:{error}", idx_url
            f.write(data)

    if tmp_path.stat().st_size == 0:
        tmp_path.unlink(missing_ok=True)
        return "failed", "empty_response", idx_url
    if looks_like_html(tmp_path):
        tmp_path.unlink(missing_ok=True)
        return "failed", "html_response", idx_url

    tmp_path.replace(path)
    return "downloaded", "", idx_url


def write_inventory(rows: list[dict[str, object]]) -> None:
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", required=True, help="Source date YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="Source date YYYY-MM-DD")
    parser.add_argument("--cycle", default="00", choices=["00", "06", "12", "18"])
    parser.add_argument("--source", default="nomads", choices=["nomads", "aws"])
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    start = parse_date(args.start)
    end = parse_date(args.end)
    rows = []
    ok = 0
    failed = 0
    for source_date in date_range(start, end):
        for lead in LEADS:
            valid_date = source_date + timedelta(days=lead // 24)
            path = output_path(source_date, args.cycle, lead)
            if args.source == "nomads":
                url = build_nomads_url(source_date, args.cycle, lead)
                status, error = download(url, path, args.retries, args.overwrite)
            else:
                status, error, url = download_aws_filtered(source_date, args.cycle, lead, path, args.retries, args.overwrite)
            size = path.stat().st_size if path.exists() else 0
            digest = sha256_file(path) if path.exists() and size > 0 else ""
            row = {
                "source_date": source_date.isoformat(),
                "cycle": args.cycle,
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
            rows.append(row)
            if status in {"downloaded", "exists"}:
                ok += 1
            else:
                failed += 1
            print(
                f"{source_date} {args.cycle} f{lead:03d}: {status} size={size} error={error}",
                flush=True,
            )

    write_inventory(rows)
    print(f"ok={ok} failed={failed} inventory={REPORT}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
