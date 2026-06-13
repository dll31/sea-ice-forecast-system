# Frontend

React + TypeScript + Vite dashboard for the sea-ice forecasting system.

## Development

```powershell
npm.cmd install
npm.cmd run dev
```

The Vite development server proxies `/api` to:

```text
http://127.0.0.1:8001
```

Start the backend separately:

```powershell
uvicorn web.backend.app.main:app --host 127.0.0.1 --port 8001 --reload
```

## Production Build

```powershell
npm.cmd run lint
npm.cmd run build
```

The Docker image builds the static bundle and serves it through nginx. Runtime API calls to `/api` are proxied to the backend service.
