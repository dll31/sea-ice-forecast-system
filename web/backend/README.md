# Backend

Target stack:

```text
FastAPI
Pydantic
Uvicorn
```

This folder will contain the production API service.

Responsibilities:

- forecast catalog API;
- map data API;
- metrics/model cards API;
- refresh job API;
- logs/status API;
- health checks.

The backend may read existing project artifacts from `data/` while the system is migrated, but it should not reuse `site/server.py` as production code.

## Current API Scaffold

Implemented endpoints:

```text
GET  /api/health
GET  /api/status
GET  /api/forecasts
GET  /api/forecasts/{model}/{date}/horizons/{horizon}/map
GET  /api/metrics
GET  /api/models
POST /api/refresh
GET  /api/refresh/jobs
GET  /api/refresh/jobs/{job_id}
GET  /api/logs/latest
GET  /api/logs/{job_id}
```

Install backend dependencies:

```powershell
pip install -r web\backend\requirements.txt
```

Run from project root:

```powershell
uvicorn web.backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

During migration, the backend first reads artifacts from `web/data` and falls back to `site/data`.

Export current artifacts into production web data:

```powershell
python site\scripts\export_site_data.py --out-dir web\data
```

Run smoke test:

```powershell
python web\backend\scripts\smoke_test_api.py
```

Refresh API notes:

- `POST /api/refresh` supports `dry_run: true` for frontend/API testing without running the heavy pipeline.
- only one `running` refresh job is allowed at a time;
- job metadata is written to `logs/jobs/*.json`;
- job logs are written to `logs/jobs/*.log`;
- stale `running` jobs are recovered automatically;
- set `SIC_REFRESH_TOKEN` to require `X-Refresh-Token` for refresh requests.
