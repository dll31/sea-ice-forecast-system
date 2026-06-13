# Sea Ice Forecast System

Short-term sea ice concentration (SIC) forecasting system for the Barents-Kara
shelf region. The project combines machine-learning models, scientific
verification reports, a REST backend, a React dashboard, and an operational
refresh scheduler.

## Main Capabilities

- Forecast SIC for horizons +1..+7 days.
- Use SIC history together with GFS U10, V10, and T2M forecast fields.
- Compare the selected model against persistence, climatology, anomaly
  persistence, and a GFS Adapter baseline.
- Serve forecasts, maps, metrics, model cards, refresh jobs, and scheduler
  status through a FastAPI backend.
- Display forecast maps, layer comparison, metrics, scientific validation, and
  refresh controls in a React/TypeScript dashboard.
- Run the web application with Docker Compose.

## Repository Structure

```text
web/          Backend, frontend, scheduler, and web runtime code.
scripts/      Data download, quality control, training, prediction, and evaluation scripts.
models/final/ Final trained model weights and a manifest.
docs/         Public method, deployment, and reproducibility documentation.
reports/      Compact scientific reports used to support the model claims.
data/         Runtime data mount point; raw data are not committed.
logs/         Runtime logs mount point; logs are not committed.
```

## Quick Start

Create an environment file:

```powershell
Copy-Item .env.example .env
```

Build and run the web application:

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

## Data Boundary

Raw OSI SAF and GFS data, processed Zarr datasets, generated forecast maps, and
operational logs are intentionally excluded from the repository. They should be
downloaded or mounted into `data/`, `web/data/`, `site/data/`, and `logs/` at
runtime.

## Final Model

The selected forecasting system is a horizon-dependent ensemble:

- horizon +1: ConvGRU Model;
- horizons +2..+7: Weighted Hybrid Model;
- Weighted Hybrid Model = 0.65 Spatial Ensemble + 0.35 Edge-Aware Ensemble;
- Spatial Ensemble = Dilated CNN Model + U-Net Model;
- Edge-Aware Ensemble = Edge-Aware Dilated CNN Model + Edge-Aware U-Net Model.

Final weights are stored in `models/final/`. See `docs/model_card.md` and
`models/final/model_manifest.json`.

## Documentation

- `docs/methodology.md` - task formulation, data, baselines, model family, and metrics.
- `docs/model_card.md` - final model, test protocol, results, and limitations.
- `docs/reproducibility.md` - commands and data requirements for reproducing the pipeline.
- `docs/deployment.md` - Docker Compose deployment and operational refresh notes.
- `docs/web_application.md` - backend API and dashboard capabilities.
