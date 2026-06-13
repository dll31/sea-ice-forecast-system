export type Health = {
  status: string;
  service: string;
  version: string;
};

export type RefreshStatus = {
  generated_at_utc: string;
  operational_model: string;
  operational_variable: string;
  latest_full_region_selector_date: string | null;
  full_region_selector_dates: string[];
  latest_gfs_forecast_date: string | null;
  gfs_forecast_dates: string[];
  qc_status: string;
  backend_version?: string;
};

export type SchedulerStatus = {
  enabled: boolean | null;
  state: string;
  time?: string;
  timezone?: string;
  cycle?: string;
  source?: string;
  dry_run?: boolean;
  next_run_at?: string;
  updated_at_utc?: string;
  last_checked_date?: string;
  last_started_date?: string;
  last_started_job_id?: string;
  last_error?: string | null;
  message?: string;
};

export type ForecastCatalogItem = {
  model: string;
  label: string;
  source_date: string;
  kind: string;
  horizons: number[];
  layers: Array<{ id: string; label: string; unit: string }>;
};

export type ForecastMapLayer = {
  id: string;
  label: string;
  unit: string;
  values: Array<Array<number | null>>;
};

export type ForecastMapOverlay = {
  id: string;
  label: string;
  color: string;
  width: number;
  segments: Array<Array<[number, number]>>;
};

export type ForecastMapData = {
  model: string;
  source_date: string;
  horizon: number;
  valid_time: string | null;
  height: number;
  width: number;
  lat_min?: number;
  lat_max?: number;
  lon_min?: number;
  lon_max?: number;
  view_lat_min?: number;
  view_lat_max?: number;
  view_lon_min?: number;
  view_lon_max?: number;
  lat: Array<Array<number | null>>;
  lon: Array<Array<number | null>>;
  layers: ForecastMapLayer[];
  overlays: ForecastMapOverlay[];
};

export type ModelCard = {
  id: string;
  name: string;
  role: string;
  inputs: string;
  output: string;
  description: string;
  limitation: string;
};

export type MetricsPayload = {
  generated_at_utc: string;
  summary?: Record<string, unknown>;
  historical?: Array<Record<string, unknown>>;
  gfs_model_comparison?: Array<Record<string, unknown>>;
  final_selector?: {
    promoted_model?: string;
    default_branch?: string;
    weak_branch?: string;
    rule?: string;
    summary?: Array<Record<string, unknown>>;
  };
  science?: {
    scientific_baselines_ci?: Array<Record<string, unknown>>;
    ablation_summary?: Array<Record<string, unknown>>;
    ablation_incremental_ci?: Array<Record<string, unknown>>;
  };
  operational_validation?: {
    summary?: Record<string, unknown>;
    rows?: Array<Record<string, unknown>>;
  };
};

export type RefreshJob = {
  job_id: string;
  status: "queued" | "running" | "succeeded" | "failed" | "cancelled" | "stale";
  date: string;
  cycle: string;
  source: string;
  dry_run?: boolean;
  started_at_utc?: string;
  finished_at_utc?: string | null;
  exit_code?: number | null;
  current_step?: string | null;
  log_tail?: string;
};

export type RefreshStartPayload = {
  date: string;
  cycle: "00" | "06" | "12" | "18";
  source: "aws" | "nomads";
  dry_run: boolean;
  token?: string;
};

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
  });
  if (!response.ok) {
    const text = await response.text();
    throw new Error(`${response.status} ${response.statusText}: ${text}`);
  }
  return (await response.json()) as T;
}

export const api = {
  health: () => request<Health>("/api/health"),
  status: () => request<RefreshStatus>("/api/status"),
  schedulerStatus: () => request<SchedulerStatus>("/api/scheduler/status"),
  forecasts: (model?: string, date?: string) => {
    const params = new URLSearchParams();
    if (model) params.set("model", model);
    if (date) params.set("date", date);
    const suffix = params.toString() ? `?${params.toString()}` : "";
    return request<{ items: ForecastCatalogItem[] }>(`/api/forecasts${suffix}`);
  },
  metrics: () => request<MetricsPayload>("/api/metrics"),
  models: () => request<{ items: ModelCard[] }>("/api/models"),
  jobs: () => request<{ items: RefreshJob[] }>("/api/refresh/jobs"),
  job: (jobId: string) => request<RefreshJob>(`/api/refresh/jobs/${jobId}`),
  forecastMap: (model: string, date: string, horizon: number, layer?: string) => {
    const params = new URLSearchParams();
    if (layer) params.set("layer", layer);
    const suffix = params.toString() ? `?${params.toString()}` : "";
    return request<ForecastMapData>(`/api/forecasts/${model}/${date}/horizons/${horizon}/map${suffix}`);
  },
  startRefresh: ({ date, cycle, source, dry_run, token }: RefreshStartPayload) =>
    request<{ job_id: string; status: string }>("/api/refresh", {
      method: "POST",
      headers: token ? { "X-Refresh-Token": token } : undefined,
      body: JSON.stringify({ date, cycle, source, dry_run }),
    }),
  startDryRunRefresh: (date: string, cycle: string, source: string) =>
    api.startRefresh({ date, cycle: cycle as RefreshStartPayload["cycle"], source: source as RefreshStartPayload["source"], dry_run: true }),
};
