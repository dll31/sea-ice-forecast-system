import { useEffect, useMemo, useState } from "react";
import { api, MetricsPayload, RefreshJob, RefreshStatus, RefreshStartPayload, SchedulerStatus } from "../api/client";

type Props = {
  status: RefreshStatus | null;
  schedulerStatus: SchedulerStatus | null;
  metrics: MetricsPayload | null;
  jobs: RefreshJob[];
  onReload: () => Promise<void>;
};

const stepLabels: Record<string, string> = {
  dry_run_validate_request: "Проверка параметров запроса",
  dry_run_check_artifacts: "Проверка доступности артефактов",
  update_sic_source: "Обновление источника SIC",
  check_sic_date: "Проверка наличия SIC-даты",
  download_gfs: "Загрузка прогноза GFS",
  qc_gfs_download: "Контроль качества GFS-файлов",
  validate_gfs_grib_reader: "Проверка чтения GRIB",
  build_gfs_zarr: "Построение Zarr с GFS-полями",
  qc_gfs_zarr: "Контроль качества GFS Zarr",
  predict_gfs_adapter: "Расчет прогноза адаптерной модели",
  predict_gfs_style: "Расчет GFS-ориентированной модели",
  predict_full_region_selector: "Расчет итоговой модели",
  export_web_data: "Экспорт данных для приложения",
  completed: "Завершено",
};

const pipelineSteps = [
  "update_sic_source",
  "check_sic_date",
  "download_gfs",
  "qc_gfs_download",
  "validate_gfs_grib_reader",
  "build_gfs_zarr",
  "qc_gfs_zarr",
  "predict_full_region_selector",
  "export_web_data",
];

function formatDateTime(value?: string | null) {
  if (!value) return "n/a";
  return value.replace("T", " ").replace("+00:00", " UTC");
}

function todayIso() {
  return new Date().toISOString().slice(0, 10);
}

function statusLabel(status: RefreshJob["status"]) {
  const labels: Record<RefreshJob["status"], string> = {
    queued: "в очереди",
    running: "выполняется",
    succeeded: "успешно",
    failed: "ошибка",
    cancelled: "отменено",
    stale: "зависло",
  };
  return labels[status] || status;
}

function schedulerStateLabel(state?: string) {
  const labels: Record<string, string> = {
    waiting: "ожидает расписание",
    checking: "проверяет доступные даты",
    started_job: "запустил обновление",
    skipped_duplicate: "пропущено: прогноз уже есть",
    skipped_running_job: "пропущено: уже идет обновление",
    no_compatible_date: "нет совместимой даты",
    disabled: "отключен",
    error: "ошибка",
    unknown: "нет данных",
  };
  return labels[state || "unknown"] || state || "нет данных";
}

function explainFailure(job: RefreshJob | null) {
  const log = job?.log_tail || "";
  if (!log) return "Журнал выполнения пока пуст.";
  if (log.includes("check_refresh_date.py")) return "Не найдена SIC-дата в обработанном наборе данных или проверка даты завершилась ошибкой.";
  if (log.includes("download_gfs.py") || log.includes("http_403")) return "Не удалось загрузить GFS. Для архивных дат обычно нужен источник AWS.";
  if (log.includes("validate_gfs_grib_reader.py") || log.includes("ecCodes") || log.includes("cfgrib")) return "Проблема чтения GRIB: нужно проверить ecCodes/cfgrib/ecmwflibs.";
  if (log.includes("build_gfs_zarr.py")) return "Ошибка построения GFS Zarr. Нужно проверить совместимость сетки и входных GRIB-файлов.";
  if (log.includes("predict_full_region_learned_selector.py")) return "Ошибка расчета итоговой модели. Нужно проверить веса модели и входные GFS-поля.";
  if (log.includes("export_site_data.py")) return "Ошибка экспорта данных для приложения.";
  return "Пайплайн завершился с ошибкой. Последние строки журнала ниже помогут определить проблемный шаг.";
}

function stepState(step: string, currentStep?: string | null, jobStatus?: RefreshJob["status"]) {
  if (jobStatus === "succeeded") return "done";
  if (jobStatus === "failed" || jobStatus === "stale") return step === currentStep ? "failed" : "pending";
  if (!currentStep) return "pending";
  const currentIndex = pipelineSteps.indexOf(currentStep);
  const stepIndex = pipelineSteps.indexOf(step);
  if (currentStep === "completed") return "done";
  if (stepIndex < currentIndex) return "done";
  if (stepIndex === currentIndex) return "active";
  return "pending";
}

function StatusBadge({ status }: { status: RefreshJob["status"] }) {
  return <span className={`badge badge-${status}`}>{statusLabel(status)}</span>;
}

function num(row: Record<string, unknown> | undefined, key: string) {
  const value = row?.[key];
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function str(row: Record<string, unknown> | undefined, key: string) {
  const value = row?.[key];
  return typeof value === "string" ? value : "";
}

function fmt(value: number | null, digits = 2) {
  return value === null ? "n/a" : value.toFixed(digits);
}

export function RefreshDashboard({ status, schedulerStatus, metrics, jobs, onReload }: Props) {
  const [date, setDate] = useState(status?.latest_full_region_selector_date || todayIso());
  const [cycle, setCycle] = useState<RefreshStartPayload["cycle"]>("00");
  const [source, setSource] = useState<RefreshStartPayload["source"]>("nomads");
  const [dryRun, setDryRun] = useState(false);
  const [token, setToken] = useState("");
  const [localJobs, setLocalJobs] = useState<RefreshJob[]>(jobs);
  const [activeJobId, setActiveJobId] = useState(jobs[0]?.job_id || "");
  const [activeJob, setActiveJob] = useState<RefreshJob | null>(jobs[0] || null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setLocalJobs(jobs);
    if (!activeJobId && jobs[0]) {
      setActiveJobId(jobs[0].job_id);
      setActiveJob(jobs[0]);
    }
  }, [activeJobId, jobs]);

  useEffect(() => {
    if (!status?.latest_full_region_selector_date) return;
    setDate((current) => current || status.latest_full_region_selector_date || todayIso());
  }, [status?.latest_full_region_selector_date]);

  useEffect(() => {
    if (!activeJobId) return;
    let cancelled = false;
    async function poll() {
      try {
        const job = await api.job(activeJobId);
        if (cancelled) return;
        setActiveJob(job);
        const jobsData = await api.jobs();
        if (cancelled) return;
        setLocalJobs(jobsData.items);
        if (job.status === "running" || job.status === "queued") {
          window.setTimeout(poll, 2500);
        } else {
          await onReload();
        }
      } catch (err) {
        if (!cancelled) setError(err instanceof Error ? err.message : String(err));
      }
    }
    void poll();
    return () => {
      cancelled = true;
    };
  }, [activeJobId, onReload]);

  const runningJob = useMemo(
    () => localJobs.find((job) => job.status === "running" || job.status === "queued") || null,
    [localJobs],
  );
  const latestSuccessful = useMemo(
    () => localJobs.find((job) => job.status === "succeeded") || null,
    [localJobs],
  );
  const latestFailed = useMemo(
    () => localJobs.find((job) => job.status === "failed" || job.status === "stale") || null,
    [localJobs],
  );
  const currentStep = activeJob?.current_step || null;
  const operationalValidation = metrics?.operational_validation;
  const validationRows = (operationalValidation?.rows || []) as Array<Record<string, unknown>>;
  const validationSummary = operationalValidation?.summary || {};
  const latestValidationRows = useMemo(
    () => validationRows.slice().sort((a, b) => `${str(b, "source_date")}-${num(b, "horizon") ?? 0}`.localeCompare(`${str(a, "source_date")}-${num(a, "horizon") ?? 0}`)).slice(0, 14),
    [validationRows],
  );

  async function startRefresh() {
    setBusy(true);
    setError(null);
    try {
      const started = await api.startRefresh({ date, cycle, source, dry_run: dryRun, token: token.trim() || undefined });
      setActiveJobId(started.job_id);
      const job = await api.job(started.job_id);
      setActiveJob(job);
      const jobsData = await api.jobs();
      setLocalJobs(jobsData.items);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="refresh-view">
      <article className="panel refresh-status-panel">
        <div className="panel-title-row">
          <div>
            <h3>Автоматическое обновление</h3>
            <p className="muted">Планировщик ежедневно ищет последнюю дату, для которой одновременно доступны наблюдения OSI SAF и прогноз GFS, затем запускает полный расчет.</p>
          </div>
          <span className={`badge ${schedulerStatus?.state === "error" ? "badge-failed" : "badge-succeeded"}`}>
            {schedulerStateLabel(schedulerStatus?.state)}
          </span>
        </div>
        <dl>
          <dt>Режим</dt>
          <dd>{schedulerStatus?.dry_run ? "проверочный" : "боевой"}</dd>
          <dt>Расписание</dt>
          <dd>{schedulerStatus?.time || "n/a"} {schedulerStatus?.timezone || ""}</dd>
          <dt>Следующий запуск</dt>
          <dd>{formatDateTime(schedulerStatus?.next_run_at)}</dd>
          <dt>Источник GFS</dt>
          <dd>{schedulerStatus?.source || "n/a"}, цикл {schedulerStatus?.cycle || "n/a"} UTC</dd>
          <dt>Последнее обновление статуса</dt>
          <dd>{formatDateTime(schedulerStatus?.updated_at_utc)}</dd>
          {schedulerStatus?.last_error && (
            <>
              <dt>Последняя ошибка</dt>
              <dd>{schedulerStatus.last_error}</dd>
            </>
          )}
        </dl>
      </article>

      <article className="panel refresh-form-panel">
        <div className="panel-title-row">
          <div>
            <h3>Ручной запуск</h3>
            <p className="muted">Используется для внепланового обновления или проверки. Backend не позволит запустить второй процесс, пока уже идет расчет.</p>
          </div>
          {runningJob && <StatusBadge status={runningJob.status} />}
        </div>

        {error && <div className="alert compact">{error}</div>}

        <div className="refresh-form">
          <label>
            Дата прогноза
            <input type="date" value={date} onChange={(event) => setDate(event.target.value)} />
          </label>
          <label>
            Цикл GFS
            <select value={cycle} onChange={(event) => setCycle(event.target.value as RefreshStartPayload["cycle"])}>
              <option value="00">00 UTC</option>
              <option value="06">06 UTC</option>
              <option value="12">12 UTC</option>
              <option value="18">18 UTC</option>
            </select>
          </label>
          <label>
            Источник GFS
            <select value={source} onChange={(event) => setSource(event.target.value as RefreshStartPayload["source"])}>
              <option value="nomads">NOMADS с fallback на AWS</option>
              <option value="aws">AWS backfill</option>
            </select>
          </label>
          <label>
            Refresh token
            <input type="password" value={token} onChange={(event) => setToken(event.target.value)} placeholder="если задан SIC_REFRESH_TOKEN" />
          </label>
          <label className="check-row">
            <input type="checkbox" checked={dryRun} onChange={(event) => setDryRun(event.target.checked)} />
            Проверочный запуск без тяжелого пайплайна
          </label>
        </div>

        <div className="refresh-actions">
          <button className="primary" disabled={busy || !!runningJob || !date} onClick={() => void startRefresh()}>
            {busy ? "Запуск..." : dryRun ? "Проверить запуск" : "Запустить полный пайплайн"}
          </button>
          <button className="secondary" onClick={() => void onReload()}>Обновить статусы</button>
        </div>
      </article>

      <article className="panel refresh-status-panel">
        <h3>Состояние данных</h3>
        <dl>
          <dt>Оперативная модель</dt>
          <dd>{status?.operational_model || "n/a"}</dd>
          <dt>Последняя дата прогноза</dt>
          <dd>{status?.latest_full_region_selector_date || "n/a"}</dd>
          <dt>Последняя GFS-дата</dt>
          <dd>{status?.latest_gfs_forecast_date || "n/a"}</dd>
          <dt>Контроль качества</dt>
          <dd>{status?.qc_status || "n/a"}</dd>
          <dt>Последний успешный запуск</dt>
          <dd>{latestSuccessful ? `${latestSuccessful.date} ${latestSuccessful.cycle} UTC` : "n/a"}</dd>
          <dt>Последняя проблема</dt>
          <dd>{latestFailed ? `${latestFailed.date}: ${statusLabel(latestFailed.status)}` : "нет"}</dd>
        </dl>
      </article>

      <article className="panel refresh-progress-panel">
        <div className="panel-title-row">
          <div>
            <h3>Ход пайплайна</h3>
            <p className="muted">{activeJob ? `${activeJob.date}, цикл ${activeJob.cycle} UTC, источник ${activeJob.source}` : "Нет выбранного job."}</p>
          </div>
          {activeJob && <StatusBadge status={activeJob.status} />}
        </div>
        <div className="pipeline-steps">
          {pipelineSteps.map((step) => (
            <div key={step} className={`pipeline-step ${stepState(step, currentStep, activeJob?.status)}`}>
              <span />
              <strong>{stepLabels[step]}</strong>
            </div>
          ))}
        </div>
        {activeJob?.status === "failed" && <div className="alert compact">{explainFailure(activeJob)}</div>}
      </article>

      <article className="panel refresh-jobs-panel">
        <h3>Оперативная валидация</h3>
        <p className="muted">Метрики считаются автоматически, когда для горизонтов прогноза появляются фактические наблюдения OSI SAF.</p>
        <div className="metric-strip">
          <div><span>Оценено горизонтов</span><strong>{String(validationSummary.evaluated_rows ?? 0)}</strong></div>
          <div><span>Ожидают факт</span><strong>{String(validationSummary.pending_rows ?? 0)}</strong></div>
          <div><span>Средний MAE</span><strong>{fmt(num(validationSummary, "mean_mae"))}</strong></div>
          <div><span>Средний RMSE</span><strong>{fmt(num(validationSummary, "mean_rmse"))}</strong></div>
          <div><span>IoU кромки 15%</span><strong>{fmt(num(validationSummary, "mean_iou15"), 3)}</strong></div>
          <div><span>Ошибка кромки</span><strong>{fmt(num(validationSummary, "mean_edge_distance_km"))} км</strong></div>
        </div>
        <table>
          <thead>
            <tr>
              <th>Дата прогноза</th>
              <th>Факт</th>
              <th>Горизонт</th>
              <th>Статус</th>
              <th>MAE</th>
              <th>RMSE</th>
              <th>Bias</th>
              <th>IoU15</th>
              <th>Кромка, км</th>
            </tr>
          </thead>
          <tbody>
            {latestValidationRows.map((row) => (
              <tr key={`${str(row, "source_date")}-${str(row, "valid_date")}-${num(row, "horizon")}`}>
                <td>{str(row, "source_date")}</td>
                <td>{str(row, "valid_date")}</td>
                <td>+{num(row, "horizon") ?? "n/a"}</td>
                <td>{str(row, "status") === "evaluated" ? "оценено" : "ожидает факт"}</td>
                <td>{fmt(num(row, "mae"))}</td>
                <td>{fmt(num(row, "rmse"))}</td>
                <td>{fmt(num(row, "bias"))}</td>
                <td>{fmt(num(row, "iou15"), 3)}</td>
                <td>{fmt(num(row, "edge_distance_km"))}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </article>

      <article className="panel refresh-jobs-panel">
        <h3>История запусков</h3>
        <table>
          <thead>
            <tr>
              <th>Статус</th>
              <th>Дата</th>
              <th>Цикл</th>
              <th>Источник</th>
              <th>Режим</th>
              <th>Шаг</th>
              <th>Старт</th>
            </tr>
          </thead>
          <tbody>
            {localJobs.slice(0, 12).map((job) => (
              <tr key={job.job_id} className={activeJobId === job.job_id ? "selected-row" : ""} onClick={() => setActiveJobId(job.job_id)}>
                <td><StatusBadge status={job.status} /></td>
                <td>{job.date}</td>
                <td>{job.cycle}</td>
                <td>{job.source}</td>
                <td>{job.dry_run ? "проверка" : "полный"}</td>
                <td>{job.current_step ? stepLabels[job.current_step] || job.current_step : "n/a"}</td>
                <td>{formatDateTime(job.started_at_utc)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </article>

      <article className="panel refresh-log-panel">
        <div className="panel-title-row">
          <div>
            <h3>Журнал выполнения</h3>
            <p className="muted">{activeJob?.job_id || "Job не выбран"}</p>
          </div>
          {activeJob?.exit_code !== undefined && activeJob?.exit_code !== null && <span className="data-stamp">exit code: {activeJob.exit_code}</span>}
        </div>
        <pre>{activeJob?.log_tail || "Журнал появится после запуска job."}</pre>
      </article>
    </section>
  );
}
