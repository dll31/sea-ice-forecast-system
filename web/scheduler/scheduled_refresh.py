from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta
from ftplib import FTP, error_perm
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo


OSI_FTP_HOST = "osisaf.met.no"
OSI_FTP_BASE = "/archive/ice/conc_amsr"
NOMADS_BASE = "https://nomads.ncep.noaa.gov/pub/data/nccf/com/gfs/prod"
AWS_GFS_BASE = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
VALID_CYCLES = {"00", "06", "12", "18"}
STATUS_PATH = Path(os.environ.get("SIC_LOG_DIR", "logs")) / "scheduler_status.json"


def env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return int(value)


def log(message: str) -> None:
    print(f"[{datetime.now().isoformat(timespec='seconds')}] {message}", flush=True)


def utc_now() -> str:
    return datetime.now().astimezone().astimezone(ZoneInfo("UTC")).replace(microsecond=0).isoformat()


def write_status(**updates: Any) -> None:
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {}
    if STATUS_PATH.exists():
        try:
            current = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
            if isinstance(current, dict):
                payload.update(current)
        except (OSError, json.JSONDecodeError):
            payload = {}
    payload.update(updates)
    payload["updated_at_utc"] = utc_now()
    tmp = STATUS_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(STATUS_PATH)


def request_json(url: str, *, method: str = "GET", payload: dict[str, Any] | None = None, token: str = "") -> dict[str, Any]:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-Refresh-Token"] = token
    request = Request(url, data=body, method=method, headers=headers)
    with urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def head_ok(url: str, timeout: int = 20) -> bool:
    try:
        request = Request(url, method="HEAD", headers={"User-Agent": "magic-sic-scheduler/1.0"})
        with urlopen(request, timeout=timeout) as response:
            return 200 <= response.status < 400
    except HTTPError as exc:
        return exc.code in {200, 206}
    except (OSError, URLError, TimeoutError):
        return False


def osi_saf_exists(day: datetime) -> bool:
    filename = f"ice_conc_nh_polstere-100_amsr2_{day:%Y%m%d}1200.nc"
    remote_path = f"{OSI_FTP_BASE}/{day:%Y}/{day:%m}/{filename}"
    try:
        with FTP(OSI_FTP_HOST, timeout=30) as ftp:
            ftp.login()
            size = ftp.size(remote_path)
        return bool(size and size > 0)
    except error_perm:
        return False
    except OSError:
        return False


def nomads_gfs_exists(day: datetime, cycle: str) -> bool:
    url = f"{NOMADS_BASE}/gfs.{day:%Y%m%d}/{cycle}/atmos/gfs.t{cycle}z.pgrb2.0p25.f000"
    return head_ok(url)


def aws_gfs_exists(day: datetime, cycle: str) -> bool:
    idx_url = f"{AWS_GFS_BASE}/gfs.{day:%Y%m%d}/{cycle}/atmos/gfs.t{cycle}z.pgrb2.0p25.f024.idx"
    return head_ok(idx_url)


def gfs_exists(day: datetime, cycle: str, source: str) -> bool:
    if source == "aws":
        return aws_gfs_exists(day, cycle)
    if source == "nomads":
        return nomads_gfs_exists(day, cycle) or aws_gfs_exists(day, cycle)
    raise ValueError(f"unsupported source: {source}")


def find_latest_compatible_date(today: datetime, cycle: str, source: str, max_lookback_days: int) -> str | None:
    for offset in range(0, max_lookback_days + 1):
        candidate = today - timedelta(days=offset)
        if osi_saf_exists(candidate) and gfs_exists(candidate, cycle, source):
            return candidate.date().isoformat()
    return None


def read_jobs(backend_url: str) -> list[dict[str, Any]]:
    payload = request_json(f"{backend_url.rstrip('/')}/api/refresh/jobs")
    items = payload.get("items", [])
    return items if isinstance(items, list) else []


def has_duplicate_job(jobs: list[dict[str, Any]], date: str, cycle: str, source: str, include_running: bool = True) -> bool:
    blocked_statuses = {"succeeded"}
    if include_running:
        blocked_statuses.update({"queued", "running"})
    for job in jobs:
        if job.get("date") == date and job.get("cycle") == cycle and job.get("source") == source and job.get("status") in blocked_statuses:
            return True
    return False


def any_running_job(jobs: list[dict[str, Any]]) -> bool:
    return any(job.get("status") in {"queued", "running"} for job in jobs)


def start_refresh(backend_url: str, *, date: str, cycle: str, source: str, dry_run: bool, token: str) -> dict[str, Any]:
    return request_json(
        f"{backend_url.rstrip('/')}/api/refresh",
        method="POST",
        payload={"date": date, "cycle": cycle, "source": source, "dry_run": dry_run},
        token=token,
    )


def run_once(args: argparse.Namespace) -> int:
    if not args.enabled:
        log("scheduler disabled; set SCHEDULER_ENABLED=true to enable")
        write_status(enabled=False, state="disabled")
        return 0
    if args.cycle not in VALID_CYCLES:
        raise SystemExit(f"invalid cycle: {args.cycle}")

    tz = ZoneInfo(args.timezone)
    today = datetime.now(tz)
    date = args.date or find_latest_compatible_date(today, args.cycle, args.source, args.max_lookback_days)
    if not date:
        log(f"no compatible SIC/GFS date found in last {args.max_lookback_days} days")
        write_status(
            enabled=True,
            state="no_compatible_date",
            cycle=args.cycle,
            source=args.source,
            dry_run=args.dry_run,
            max_lookback_days=args.max_lookback_days,
            last_error=f"no compatible SIC/GFS date found in last {args.max_lookback_days} days",
        )
        return 2

    jobs = read_jobs(args.backend_url)
    if any_running_job(jobs):
        log("refresh job is already running; skip scheduler start")
        write_status(enabled=True, state="skipped_running_job", last_checked_date=date, cycle=args.cycle, source=args.source, dry_run=args.dry_run)
        return 0
    if has_duplicate_job(jobs, date, args.cycle, args.source):
        log(f"successful or active job already exists for {date} cycle {args.cycle} source {args.source}; skip")
        write_status(enabled=True, state="skipped_duplicate", last_checked_date=date, cycle=args.cycle, source=args.source, dry_run=args.dry_run)
        return 0

    log(f"starting refresh date={date} cycle={args.cycle} source={args.source} dry_run={args.dry_run}")
    payload = start_refresh(args.backend_url, date=date, cycle=args.cycle, source=args.source, dry_run=args.dry_run, token=args.refresh_token)
    log(f"started job_id={payload.get('job_id')} status={payload.get('status')}")
    write_status(
        enabled=True,
        state="started_job",
        last_started_job_id=payload.get("job_id"),
        last_started_date=date,
        cycle=args.cycle,
        source=args.source,
        dry_run=args.dry_run,
        last_error=None,
    )
    return 0


def seconds_until_next_run(schedule_time: str, timezone: str) -> float:
    hour_text, minute_text = schedule_time.split(":", 1)
    tz = ZoneInfo(timezone)
    now = datetime.now(tz)
    next_run = now.replace(hour=int(hour_text), minute=int(minute_text), second=0, microsecond=0)
    if next_run <= now:
        next_run += timedelta(days=1)
    return max(1.0, (next_run - now).total_seconds())


def next_run_iso(schedule_time: str, timezone: str) -> str:
    hour_text, minute_text = schedule_time.split(":", 1)
    tz = ZoneInfo(timezone)
    now = datetime.now(tz)
    next_run = now.replace(hour=int(hour_text), minute=int(minute_text), second=0, microsecond=0)
    if next_run <= now:
        next_run += timedelta(days=1)
    return next_run.isoformat()


def main() -> int:
    parser = argparse.ArgumentParser(description="Daily scheduler for SIC forecast refresh jobs.")
    parser.add_argument("--once", action="store_true", help="Run one scheduling decision and exit.")
    parser.add_argument("--date", default=os.environ.get("SCHEDULER_DATE", ""), help="Optional explicit forecast source date.")
    parser.add_argument("--enabled", action=argparse.BooleanOptionalAction, default=env_bool("SCHEDULER_ENABLED", True))
    parser.add_argument("--backend-url", default=os.environ.get("SCHEDULER_BACKEND_URL", "http://backend:8000"))
    parser.add_argument("--time", default=os.environ.get("SCHEDULER_TIME", "12:00"))
    parser.add_argument("--timezone", default=os.environ.get("SCHEDULER_TIMEZONE", "Europe/Moscow"))
    parser.add_argument("--cycle", default=os.environ.get("SCHEDULER_CYCLE", "00"), choices=sorted(VALID_CYCLES))
    parser.add_argument("--source", default=os.environ.get("SCHEDULER_SOURCE", "nomads"), choices=["nomads", "aws"])
    parser.add_argument("--max-lookback-days", type=int, default=env_int("SCHEDULER_MAX_LOOKBACK_DAYS", 10))
    parser.add_argument("--dry-run", action=argparse.BooleanOptionalAction, default=env_bool("SCHEDULER_DRY_RUN", True))
    parser.add_argument("--refresh-token", default=os.environ.get("SIC_REFRESH_TOKEN", ""))
    args = parser.parse_args()

    if args.once:
        write_status(
            enabled=args.enabled,
            state="once_starting",
            time=args.time,
            timezone=args.timezone,
            cycle=args.cycle,
            source=args.source,
            dry_run=args.dry_run,
        )
        return run_once(args)

    log(
        "scheduler started "
        f"enabled={args.enabled} time={args.time} timezone={args.timezone} cycle={args.cycle} "
        f"source={args.source} dry_run={args.dry_run}"
    )
    write_status(
        enabled=args.enabled,
        state="waiting",
        time=args.time,
        timezone=args.timezone,
        cycle=args.cycle,
        source=args.source,
        dry_run=args.dry_run,
        next_run_at=next_run_iso(args.time, args.timezone),
    )
    while True:
        sleep_seconds = seconds_until_next_run(args.time, args.timezone)
        write_status(state="waiting", next_run_at=next_run_iso(args.time, args.timezone))
        log(f"next scheduler check in {sleep_seconds / 3600:.2f} hours")
        time.sleep(sleep_seconds)
        try:
            write_status(state="checking", next_run_at=next_run_iso(args.time, args.timezone))
            run_once(args)
        except Exception as exc:
            log(f"scheduler run failed: {exc!r}")
            write_status(state="error", last_error=repr(exc), next_run_at=next_run_iso(args.time, args.timezone))


if __name__ == "__main__":
    raise SystemExit(main())
