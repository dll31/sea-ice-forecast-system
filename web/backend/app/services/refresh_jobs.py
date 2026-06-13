from __future__ import annotations

import json
import subprocess
import sys
import threading
from json import JSONDecodeError
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from web.backend.app.config import JOB_DIR, ROOT


RUNNING_STATUSES = {"queued", "running"}
FINAL_STATUSES = {"succeeded", "failed", "cancelled", "stale"}
STALE_AFTER = timedelta(hours=6)
DRY_RUN_STALE_AFTER = timedelta(minutes=1)


def utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def job_paths(job_id: str) -> tuple[Path, Path]:
    return JOB_DIR / f"{job_id}.json", JOB_DIR / f"{job_id}.log"


def read_job(job_id: str, *, refresh_stale: bool = True) -> dict[str, object] | None:
    if refresh_stale:
        mark_stale_jobs()
    meta_path, log_path = job_paths(job_id)
    if not meta_path.exists():
        return None
    job = read_job_meta(meta_path)
    if job is None:
        return None
    if log_path.exists():
        text = log_path.read_text(encoding="utf-8", errors="replace")
        job["log_tail"] = text[-8000:]
        job["current_step"] = infer_current_step(text)
        if job.get("status") in RUNNING_STATUSES and job.get("current_step") == "completed":
            job["status"] = "succeeded"
            job["finished_at_utc"] = utc_now()
            job["exit_code"] = 0
            write_job(job)
    return job


def list_jobs() -> list[dict[str, object]]:
    mark_stale_jobs()
    if not JOB_DIR.exists():
        return []
    rows = []
    for path in sorted(JOB_DIR.glob("*.json"), reverse=True):
        job = read_job(path.stem, refresh_stale=False)
        if job is not None:
            rows.append(job)
    return rows


def write_job(job: dict[str, object]) -> None:
    JOB_DIR.mkdir(parents=True, exist_ok=True)
    meta_path, _ = job_paths(str(job["job_id"]))
    tmp_path = meta_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(meta_path)


def read_job_meta(path: Path) -> dict[str, object] | None:
    try:
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            return None
        payload = json.loads(text)
    except (OSError, JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def parse_time(value: object) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def mark_stale_jobs() -> None:
    if not JOB_DIR.exists():
        return
    now = datetime.now(UTC)
    for path in JOB_DIR.glob("*.json"):
        job = read_job_meta(path)
        if job is None:
            continue
        if job.get("status") not in RUNNING_STATUSES:
            continue
        started = parse_time(job.get("started_at_utc"))
        stale_after = DRY_RUN_STALE_AFTER if job.get("dry_run") else STALE_AFTER
        old = started is None or now - started > stale_after
        if old:
            job["status"] = "stale"
            job["finished_at_utc"] = utc_now()
            job["exit_code"] = None
            job["stale_reason"] = "running_too_long"
            write_job(job)


def infer_current_step(log_text: str) -> str | None:
    patterns = [
        ("dry_run_validate_request", "dry-run step: validate request"),
        ("dry_run_check_artifacts", "dry-run step: check artifacts"),
        ("update_sic_source", "update_sic_source.py"),
        ("check_sic_date", "check_refresh_date.py"),
        ("download_gfs", "download_gfs.py"),
        ("qc_gfs_download", "qc_gfs_download.py"),
        ("validate_gfs_grib_reader", "validate_gfs_grib_reader.py"),
        ("build_gfs_zarr", "build_gfs_zarr.py"),
        ("qc_gfs_zarr", "qc_gfs_zarr.py"),
        ("predict_gfs_adapter", "predict_mvp_cnn_gfs_adapter.py"),
        ("predict_gfs_style", "predict_gfs_style_cnn.py"),
        ("predict_full_region_selector", "predict_full_region_learned_selector.py"),
        ("export_web_data", "export_site_data.py"),
    ]
    current = None
    for line in log_text.splitlines():
        for step, marker in patterns:
            if marker in line:
                current = step
        if "Dashboard data refreshed" in line:
            current = "completed"
        if "dry-run completed" in line:
            current = "completed"
    return current


def dry_run_command(date: str, cycle: str, source: str) -> list[str]:
    script = (
        "import time; "
        f"print('dry-run refresh date={date} cycle={cycle} source={source}', flush=True); "
        "print('dry-run step: validate request', flush=True); "
        "time.sleep(0.1); "
        "print('dry-run step: check artifacts', flush=True); "
        "time.sleep(0.1); "
        "print('dry-run completed', flush=True)"
    )
    return [sys.executable, "-c", script]


def start_refresh_job(date: str, cycle: str, source: str, *, dry_run: bool = False) -> dict[str, object]:
    mark_stale_jobs()
    job_id = f"refresh-{date}-{cycle}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid4().hex[:8]}"
    command = (
        dry_run_command(date, cycle, source)
        if dry_run
        else [
            sys.executable,
            "scripts/refresh_daily.py",
            "--date",
            date,
            "--cycle",
            cycle,
            "--source",
            source,
        ]
    )
    job = {
        "job_id": job_id,
        "status": "running",
        "date": date,
        "cycle": cycle,
        "source": source,
        "command": command,
        "dry_run": dry_run,
        "started_at_utc": utc_now(),
        "finished_at_utc": None,
        "exit_code": None,
    }
    write_job(job)
    _, log_path = job_paths(job_id)
    log_file = log_path.open("w", encoding="utf-8", errors="replace")
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        text=True,
    )
    job["pid"] = process.pid
    write_job(job)
    thread = threading.Thread(target=monitor_process, args=(job_id, process, log_file), daemon=True)
    thread.start()
    return job


def monitor_process(job_id: str, process: subprocess.Popen[str], log_file) -> None:
    returncode = process.wait()
    log_file.close()
    job = read_job(job_id, refresh_stale=False) or {"job_id": job_id}
    job["status"] = "succeeded" if returncode == 0 else "failed"
    job["finished_at_utc"] = utc_now()
    job["exit_code"] = int(returncode)
    write_job(job)
