import { useCallback, useEffect, useMemo, useState } from "react";
import { api, ForecastCatalogItem, ForecastMapData, Health, MetricsPayload, ModelCard, RefreshJob, RefreshStatus, SchedulerStatus } from "./api/client";
import { ForecastViewer } from "./components/ForecastViewer";
import { MetricsDashboard } from "./components/MetricsDashboard";
import { RefreshDashboard } from "./components/RefreshDashboard";
import { ScientificValidation } from "./components/ScientificValidation";

type View = "overview" | "forecasts" | "metrics" | "validation" | "models" | "refresh";

const views: View[] = ["overview", "forecasts", "metrics", "validation", "models", "refresh"];

const navItems: Array<[View, string]> = [
  ["overview", "Обзор"],
  ["forecasts", "Прогнозы"],
  ["metrics", "Метрики"],
  ["validation", "Валидация"],
  ["models", "Модели"],
  ["refresh", "Обновление"],
];

const pageTitles: Record<View, string> = {
  overview: "Обзор системы",
  forecasts: "Каталог прогнозов",
  metrics: "Метрики и сравнение",
  validation: "Научная валидация",
  models: "Модели",
  refresh: "Оперативное обновление",
};

function formatDateTime(value?: string | null) {
  if (!value) return "n/a";
  return value.replace("T", " ").replace("+00:00", " UTC");
}

function viewFromHash(): View {
  const hash = window.location.hash.replace("#", "");
  return views.includes(hash as View) ? (hash as View) : "overview";
}

export function App() {
  const [view, setView] = useState<View>(() => viewFromHash());
  const [health, setHealth] = useState<Health | null>(null);
  const [status, setStatus] = useState<RefreshStatus | null>(null);
  const [schedulerStatus, setSchedulerStatus] = useState<SchedulerStatus | null>(null);
  const [forecasts, setForecasts] = useState<ForecastCatalogItem[]>([]);
  const [metrics, setMetrics] = useState<MetricsPayload | null>(null);
  const [models, setModels] = useState<ModelCard[]>([]);
  const [jobs, setJobs] = useState<RefreshJob[]>([]);
  const [selectedModel, setSelectedModel] = useState("full_region_selector_calibrated");
  const [selectedDate, setSelectedDate] = useState("");
  const [selectedHorizon, setSelectedHorizon] = useState(1);
  const [selectedLayer, setSelectedLayer] = useState("prediction");
  const [mapData, setMapData] = useState<ForecastMapData | null>(null);
  const [mapLoading, setMapLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    setError(null);
    try {
      const [healthData, statusData, schedulerData, forecastsData, metricsData, modelsData, jobsData] = await Promise.all([
        api.health(),
        api.status(),
        api.schedulerStatus(),
        api.forecasts(),
        api.metrics(),
        api.models(),
        api.jobs(),
      ]);
      setHealth(healthData);
      setStatus(statusData);
      setSchedulerStatus(schedulerData);
      setForecasts(forecastsData.items);
      setMetrics(metricsData);
      setModels(modelsData.items);
      setJobs(jobsData.items);
      setSelectedDate((current) => current || statusData.latest_full_region_selector_date || "");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, []);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  useEffect(() => {
    const handleHashChange = () => setView(viewFromHash());
    window.addEventListener("hashchange", handleHashChange);
    return () => window.removeEventListener("hashchange", handleHashChange);
  }, []);

  function navigate(nextView: View) {
    if (view === nextView) return;
    window.location.hash = nextView;
    setView(nextView);
  }

  const operationalForecasts = useMemo(
    () => forecasts.filter((item) => item.model === status?.operational_model),
    [forecasts, status?.operational_model],
  );
  const modelOptions = useMemo(() => Array.from(new Set(forecasts.map((item) => item.model))), [forecasts]);
  const dateOptions = useMemo(
    () => forecasts.filter((item) => item.model === selectedModel),
    [forecasts, selectedModel],
  );
  const selectedForecast = useMemo(
    () => forecasts.find((item) => item.model === selectedModel && item.source_date === selectedDate) || dateOptions[0] || operationalForecasts[0] || forecasts[0],
    [dateOptions, forecasts, operationalForecasts, selectedDate, selectedModel],
  );

  useEffect(() => {
    if (!selectedForecast) return;
    if (selectedModel !== selectedForecast.model) {
      setSelectedModel(selectedForecast.model);
    }
    if (selectedDate !== selectedForecast.source_date) {
      setSelectedDate(selectedForecast.source_date);
    }
    if (!selectedForecast.horizons.includes(selectedHorizon)) {
      setSelectedHorizon(selectedForecast.horizons[0] || 1);
    }
    if (!selectedForecast.layers.some((layer) => layer.id === selectedLayer)) {
      setSelectedLayer(selectedForecast.layers[0]?.id || "prediction");
    }
  }, [selectedDate, selectedForecast, selectedHorizon, selectedLayer, selectedModel]);

  useEffect(() => {
    if (!selectedForecast || !selectedDate) return;
    setMapLoading(true);
    setMapData(null);
    setError(null);
    api
      .forecastMap(selectedForecast.model, selectedDate, selectedHorizon)
      .then(setMapData)
      .catch((err) => setError(err instanceof Error ? err.message : String(err)))
      .finally(() => setMapLoading(false));
  }, [selectedDate, selectedForecast, selectedHorizon]);

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">SIC</div>
          <div>
            <h1>Sea-Ice Forecast</h1>
            <p>Панель ледовой обстановки</p>
          </div>
        </div>
        <nav>
          {navItems.map(([id, label]) => (
            <button key={id} className={view === id ? "active" : ""} onClick={() => navigate(id)}>
              {label}
            </button>
          ))}
        </nav>
      </aside>

      <main className="content">
        <header className="topbar">
          <div>
            <h2>{pageTitles[view]}</h2>
            <p>Рабочее приложение для просмотра прогнозов, метрик моделей и состояния ежедневного обновления.</p>
          </div>
          <button className="secondary" onClick={() => void loadAll()}>
            Обновить статус
          </button>
        </header>

        {error && <div className="alert">{error}</div>}

        {view === "overview" && (
          <section className="grid">
            <article className="panel">
              <h3>Backend</h3>
              <dl>
                <dt>Статус</dt>
                <dd>{health?.status || "loading"}</dd>
                <dt>Версия</dt>
                <dd>{health?.version || "n/a"}</dd>
                <dt>Сервис</dt>
                <dd>{health?.service || "n/a"}</dd>
              </dl>
            </article>
            <article className="panel">
              <h3>Оперативный прогноз</h3>
              <dl>
                <dt>Модель</dt>
                <dd>{status?.operational_model || "n/a"}</dd>
                <dt>Переменная</dt>
                <dd>{status?.operational_variable || "n/a"}</dd>
                <dt>Последняя дата</dt>
                <dd>{status?.latest_full_region_selector_date || "n/a"}</dd>
              </dl>
            </article>
            <article className="panel">
              <h3>Ежедневное обновление</h3>
              <dl>
                <dt>Состояние</dt>
                <dd>{schedulerStatus?.state || "n/a"}</dd>
                <dt>Следующий запуск</dt>
                <dd>{formatDateTime(schedulerStatus?.next_run_at)}</dd>
                <dt>Режим</dt>
                <dd>{schedulerStatus?.dry_run ? "проверочный" : "боевой"}</dd>
              </dl>
            </article>
            <article className="panel">
              <h3>Экспорт данных</h3>
              <dl>
                <dt>Сформировано</dt>
                <dd>{formatDateTime(status?.generated_at_utc)}</dd>
                <dt>Дат прогноза</dt>
                <dd>{status?.full_region_selector_dates?.length ?? 0}</dd>
                <dt>Дат GFS</dt>
                <dd>{status?.gfs_forecast_dates?.length ?? 0}</dd>
              </dl>
            </article>
          </section>
        )}

        {view === "forecasts" && (
          <ForecastViewer
            forecasts={forecasts}
            modelOptions={modelOptions}
            dateOptions={dateOptions}
            selectedForecast={selectedForecast}
            selectedModel={selectedModel}
            selectedDate={selectedDate}
            selectedHorizon={selectedHorizon}
            selectedLayer={selectedLayer}
            mapData={mapData}
            mapLoading={mapLoading}
            onModelChange={setSelectedModel}
            onDateChange={setSelectedDate}
            onHorizonChange={setSelectedHorizon}
            onLayerChange={setSelectedLayer}
          />
        )}

        {view === "models" && (
          <section className="cards">
            {models.map((model) => (
              <article className="panel model-card" key={model.id}>
                <h3>{model.name}</h3>
                <p className="muted">{model.role}</p>
                <dl>
                  <dt>Входы</dt>
                  <dd>{model.inputs}</dd>
                  <dt>Выход</dt>
                  <dd>{model.output}</dd>
                  <dt>Описание</dt>
                  <dd>{model.description}</dd>
                </dl>
              </article>
            ))}
          </section>
        )}

        {view === "metrics" && <MetricsDashboard metrics={metrics} />}

        {view === "validation" && <ScientificValidation metrics={metrics} />}

        {view === "refresh" && <RefreshDashboard status={status} schedulerStatus={schedulerStatus} metrics={metrics} jobs={jobs} onReload={loadAll} />}
      </main>
    </div>
  );
}
