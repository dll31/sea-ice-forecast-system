# Deployment

## Docker Compose

Create the environment file:

```powershell
Copy-Item .env.example .env
```

Build and start the services:

```powershell
docker compose up --build
```

Open the dashboard:

```text
http://127.0.0.1:8080
```

Backend health endpoint:

```text
http://127.0.0.1:8000/api/health
```

## Services

- `backend`: FastAPI service for metrics, forecasts, models, refresh jobs, and logs.
- `frontend`: React/TypeScript dashboard served by Nginx.
- `scheduler`: daily refresh scheduler that calls the backend refresh API.

## Volumes

The compose file mounts runtime data and logs:

```text
./web/data  -> /app/web/data
./site/data -> /app/site/data
./data      -> /app/data
./logs      -> /app/logs
```

These folders are intentionally excluded from Git and are represented by
`.gitkeep` placeholders.

## Scheduler

The scheduler checks OSI SAF and GFS availability, selects the latest compatible
date, skips duplicate or running jobs, and starts a refresh request. The default
configuration uses dry-run mode:

```text
SCHEDULER_DRY_RUN=true
```

Set `SCHEDULER_DRY_RUN=false` only when the full scientific runtime and required
data volumes are available.
