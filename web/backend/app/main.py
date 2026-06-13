from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from web.backend.app.config import APP_VERSION, LOG_DIR, REFRESH_TOKEN
from web.backend.app.services.artifact_store import ArtifactNotFound, read_json
from web.backend.app.services.forecast_store import forecast_catalog, forecast_map
from web.backend.app.services.refresh_jobs import list_jobs, read_job, start_refresh_job


DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class RefreshRequest(BaseModel):
    date: str
    cycle: Literal["00", "06", "12", "18"] = "00"
    source: Literal["nomads", "aws"] = "aws"
    dry_run: bool = False


app = FastAPI(title="SIC Forecast Backend", version=APP_VERSION)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def require_date(value: str) -> str:
    if not DATE_RE.match(value):
        raise HTTPException(status_code=400, detail="date must use YYYY-MM-DD format")
    return value


def require_refresh_token(token: str | None) -> None:
    if not REFRESH_TOKEN:
        return
    if token != REFRESH_TOKEN:
        raise HTTPException(status_code=403, detail="invalid refresh token")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "sic-forecast-web", "version": APP_VERSION}


@app.get("/api/status")
def status() -> dict[str, object]:
    try:
        payload = read_json("refresh_status.json")
    except ArtifactNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    payload["backend_version"] = APP_VERSION
    return payload


@app.get("/api/scheduler/status")
def scheduler_status() -> dict[str, object]:
    path = LOG_DIR / "scheduler_status.json"
    if not path.exists():
        return {"enabled": None, "state": "unknown", "message": "scheduler status file has not been written yet"}
    try:
        import json

        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=f"failed to read scheduler status: {exc}") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=500, detail="scheduler status payload is invalid")
    return payload


@app.get("/api/metrics")
def metrics() -> dict[str, object]:
    try:
        payload = read_json("metrics.json")
    except ArtifactNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return payload


@app.get("/api/models")
def models() -> dict[str, object]:
    try:
        cards = read_json("model_cards.json")
    except ArtifactNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"items": cards}


@app.get("/api/forecasts")
def forecasts(model: str | None = None, date: str | None = None) -> dict[str, object]:
    if date is not None:
        require_date(date)
    return forecast_catalog(model=model, date=date)


@app.get("/api/forecasts/{model}/{date}/horizons/{horizon}/map")
def map_data(model: str, date: str, horizon: int, layer: str | None = Query(default=None)) -> dict[str, object]:
    require_date(date)
    if horizon < 1 or horizon > 7:
        raise HTTPException(status_code=400, detail="horizon must be in 1..7")
    try:
        payload = forecast_map(model, date, horizon)
    except ArtifactNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if payload is None:
        raise HTTPException(status_code=404, detail="forecast map not found")
    if layer:
        layers = payload.get("layers", [])
        selected = [row for row in layers if row.get("id") == layer]
        if not selected:
            raise HTTPException(status_code=404, detail=f"layer not found: {layer}")
        payload = dict(payload)
        payload["layers"] = selected
    return payload


@app.post("/api/refresh")
def refresh(request: RefreshRequest, x_refresh_token: str | None = Header(default=None)) -> dict[str, object]:
    require_refresh_token(x_refresh_token)
    require_date(request.date)
    running = [job for job in list_jobs() if job.get("status") == "running"]
    if running:
        raise HTTPException(status_code=409, detail={"message": "refresh job is already running", "job": running[0]})
    job = start_refresh_job(request.date, request.cycle, request.source, dry_run=request.dry_run)
    return {"job_id": job["job_id"], "status": job["status"]}


@app.get("/api/refresh/jobs")
def refresh_jobs() -> dict[str, object]:
    return {"items": list_jobs()}


@app.get("/api/refresh/jobs/{job_id}")
def refresh_job(job_id: str) -> dict[str, object]:
    job = read_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return job


@app.get("/api/logs/latest")
def latest_log() -> dict[str, object]:
    jobs = list_jobs()
    if not jobs:
        raise HTTPException(status_code=404, detail="no jobs found")
    return jobs[0]


@app.get("/api/logs/{job_id}")
def job_log(job_id: str) -> dict[str, object]:
    job = read_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return job
