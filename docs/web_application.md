# Web Application

## Purpose

The web application converts model forecasts and scientific validation results
into an interactive analytical dashboard. It is intended for forecast browsing,
model comparison, metric inspection, scientific validation, and operational
refresh monitoring.

## Backend API

The backend exposes REST endpoints for:

- service health and system status;
- forecast catalog and map layers;
- metrics and model cards;
- refresh job creation and job history;
- scheduler status and job logs.

The refresh endpoint validates date format, forecast cycle, data source, horizon
ranges, and optional refresh token.

## Frontend Dashboard

The dashboard contains the main sections:

- overview;
- forecasts;
- metrics;
- scientific validation;
- models;
- refresh.

The forecast viewer supports model/date/horizon selection, SIC fields,
ice-edge overlays, comparison mode, valid-area masks, layer statistics, and a
derived confidence layer based on model disagreement.

## Operational Refresh

The refresh interface supports manual and dry-run refresh jobs. The operational
sequence checks SIC availability, downloads GFS fields, performs quality
control, builds aligned forecast inputs, runs the selected model, exports
web-ready data, and updates the dashboard artifacts.
