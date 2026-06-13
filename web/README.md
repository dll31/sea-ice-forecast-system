# Web Application

Production web application for the sea-ice forecasting system.

## Structure

```text
web/
  frontend/   React + TypeScript + Vite dashboard
  backend/    FastAPI API service
  scheduler/  Daily refresh scheduler
  data/       Generated web-ready artifacts; not committed
```

## Local Development

Backend:

```powershell
pip install -r web\backend\requirements.txt
uvicorn web.backend.app.main:app --host 127.0.0.1 --port 8001 --reload
```

Frontend:

```powershell
cd web\frontend
npm ci
npm run dev
```

Open:

```text
http://127.0.0.1:5173
```

## Docker

```powershell
docker compose up --build
```

Open:

```text
http://127.0.0.1:8080
```
