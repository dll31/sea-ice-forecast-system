from __future__ import annotations

import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from web.backend.app.main import app


def main() -> int:
    client = TestClient(app)
    checks = [
        "/api/health",
        "/api/status",
        "/api/metrics",
        "/api/models",
        "/api/forecasts?model=full_region_selector_calibrated&date=2026-04-24",
        "/api/forecasts/full_region_selector_calibrated/2026-04-24/horizons/1/map?layer=prediction",
        "/api/refresh/jobs",
    ]
    for path in checks:
        response = client.get(path)
        print(f"{path}: {response.status_code}", flush=True)
        response.raise_for_status()
    active_jobs = [
        row
        for row in client.get("/api/refresh/jobs").json().get("items", [])
        if row.get("status") == "running"
    ]
    if active_jobs:
        print(f"/api/refresh dry-run: skipped, active job {active_jobs[0]['job_id']}", flush=True)
        print("backend smoke test ok", flush=True)
        return 0

    response = client.post(
        "/api/refresh",
        json={"date": "2026-04-24", "cycle": "00", "source": "aws", "dry_run": True},
    )
    print(f"/api/refresh dry-run: {response.status_code}", flush=True)
    response.raise_for_status()
    job_id = response.json()["job_id"]
    job = {}
    for _ in range(30):
        job_response = client.get(f"/api/refresh/jobs/{job_id}")
        job_response.raise_for_status()
        job = job_response.json()
        if job.get("status") != "running":
            break
        time.sleep(0.1)
    if job.get("status") != "succeeded":
        raise RuntimeError(f"dry-run job did not succeed: {job}")
    print(f"/api/refresh/jobs/{job_id}: {job['status']}", flush=True)
    print("backend smoke test ok", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
