import { useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import type { MetricsPayload } from "../api/client";
import { EChartPanel } from "./EChartPanel";

type Row = Record<string, unknown>;
type MetricKey = "mae" | "rmse" | "iou15" | "dice";
type DatasetKey = "historical" | "gfs" | "selector";

const metricInfo: Record<MetricKey, { label: string; unit: string; direction: "min" | "max"; description: string }> = {
  mae: {
    label: "MAE",
    unit: "п.п.",
    direction: "min",
    description: "Средняя абсолютная ошибка концентрации морского льда. Показывает типичный размер ошибки в процентных пунктах.",
  },
  rmse: {
    label: "RMSE",
    unit: "п.п.",
    direction: "min",
    description: "Среднеквадратичная ошибка. Сильнее штрафует крупные промахи, поэтому хорошо показывает риск локально больших ошибок прогноза.",
  },
  iou15: {
    label: "IoU15",
    unit: "0..1",
    direction: "max",
    description: "Пересечение над объединением для ледовой маски с порогом SIC 15%. Оценивает совпадение зон льда.",
  },
  dice: {
    label: "Dice15",
    unit: "0..1",
    direction: "max",
    description: "Коэффициент Dice для ледовой маски с порогом SIC 15%. Близок к IoU, но мягче к частичному совпадению областей.",
  },
};

const runLabels: Record<string, string> = {
  regime_aware_selector_aux_edge_v2: "Режимно-зависимый селектор с кромкой",
  regime_aware_selector_v1: "Режимно-зависимый селектор v1",
  open_water_penalty: "Калибровка открытой воды",
  persistence: "Инерционный прогноз",
  horizon_conv_gru_aux_edge_w004_35ep: "ConvGRU с учетом кромки",
  dilated_short_focus_delta035_60ep: "Ветвь слабого ледового сезона",
};

const splitLabels: Record<string, string> = {
  val: "Валидационная выборка",
  test: "Тестовая выборка",
  test_weak_sep_oct: "Слабый сезон: сентябрь-октябрь",
  test_winter_mar_apr: "Зимний сезон: март-апрель",
};

const baselineLabels: Record<string, string> = {
  persistence: "Инерционный прогноз",
  climatology: "Климатологический базовый алгоритм",
  anomaly_climatology: "Климатология аномалий",
  adapter: "GFS-адаптер",
};

const gfsModelLabels: Record<string, string> = {
  persistence: "Инерционный прогноз",
  gfs_adapter: "GFS-адаптер",
  gfs_style: "GFS-style CNN",
};

function num(row: Row, key: string): number | null {
  const value = row[key];
  if (typeof value === "number" && Number.isFinite(value)) return value;
  if (typeof value === "string") {
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  }
  return null;
}

function str(row: Row, key: string): string {
  const value = row[key];
  return typeof value === "string" ? value : String(value ?? "");
}

function fmt(value: number | null, digits = 3) {
  return value === null ? "n/a" : value.toFixed(digits);
}

function labelRun(run: string) {
  return runLabels[run] || run;
}

function labelSplit(split: string) {
  return splitLabels[split] || split;
}

function labelBaseline(value: string) {
  return baselineLabels[value] || value;
}

function historicalMetricKey(prefix: "cnn" | "persistence", metric: MetricKey) {
  return metric === "dice" ? null : `${prefix}_${metric}`;
}

function historicalDeltaKey(metric: MetricKey) {
  return metric === "dice" ? null : `${metric === "iou15" ? "iou" : metric}_delta`;
}

function selectorMetricKey(metric: MetricKey) {
  return `mean_${metric === "iou15" ? "iou" : metric}`;
}

function average(values: Array<number | null>) {
  const finite = values.filter((value): value is number => value !== null && Number.isFinite(value));
  return finite.length ? finite.reduce((sum, value) => sum + value, 0) / finite.length : null;
}

function groupByHorizon(rows: Row[], modelKeys: string[], metric: MetricKey) {
  const horizons = Array.from(new Set(rows.map((row) => num(row, "horizon")).filter((value): value is number => value !== null))).sort((a, b) => a - b);
  return horizons.map((horizon) => {
    const horizonRows = rows.filter((row) => num(row, "horizon") === horizon);
    const result: Record<string, number | null> = { horizon };
    modelKeys.forEach((model) => {
      result[model] = average(horizonRows.map((row) => num(row, `${model}_${metric}`)));
    });
    return result;
  });
}

function isImprovement(metric: MetricKey, delta: number | null) {
  if (delta === null) return false;
  return metricInfo[metric].direction === "min" ? delta < 0 : delta > 0;
}

function rowsToCsv(rows: Array<Record<string, string | number | null>>) {
  if (!rows.length) return "";
  const keys = Object.keys(rows[0]);
  const escape = (value: string | number | null) => {
    if (value === null) return "";
    const text = String(value);
    return /[",\n;]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
  };
  return [keys.join(";"), ...rows.map((row) => keys.map((key) => escape(row[key])).join(";"))].join("\n");
}

function downloadCsv(filename: string, rows: Array<Record<string, string | number | null>>) {
  const blob = new Blob([rowsToCsv(rows)], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}

function bestSelectorRow(rows: Row[], metric: MetricKey) {
  const key = selectorMetricKey(metric);
  const sorted = rows
    .filter((row) => num(row, key) !== null)
    .sort((a, b) => {
      const av = num(a, key) ?? 0;
      const bv = num(b, key) ?? 0;
      return metricInfo[metric].direction === "min" ? av - bv : bv - av;
    });
  return sorted[0] || null;
}

type Props = {
  metrics: MetricsPayload | null;
};

export function MetricsDashboard({ metrics }: Props) {
  const [dataset, setDataset] = useState<DatasetKey>("selector");
  const [historicalSplit, setHistoricalSplit] = useState("test");
  const [metric, setMetric] = useState<MetricKey>("rmse");
  const [selectorMetric, setSelectorMetric] = useState<MetricKey>("rmse");

  const historicalSplits = useMemo(
    () => Array.from(new Set((metrics?.historical || []).map((row) => str(row, "split")).filter(Boolean))),
    [metrics],
  );
  const historicalRows = useMemo(
    () => (metrics?.historical || []).filter((row) => str(row, "split") === historicalSplit),
    [historicalSplit, metrics],
  );
  const finalSummary = metrics?.final_selector?.summary || [];
  const selectorSplits = useMemo(
    () => Array.from(new Set(finalSummary.map((row) => str(row, "split")).filter(Boolean))),
    [finalSummary],
  );
  const selectorRuns = useMemo(
    () => Array.from(new Set(finalSummary.map((row) => str(row, "run")).filter(Boolean))),
    [finalSummary],
  );
  const gfsRows = metrics?.gfs_model_comparison || [];
  const gfsGroupedRows = useMemo(() => groupByHorizon(gfsRows, ["persistence", "gfs_adapter", "gfs_style"], metric), [gfsRows, metric]);

  const historicalOption = useMemo<EChartsOption>(() => {
    const modelKey = historicalMetricKey("cnn", metric);
    const persistenceKey = historicalMetricKey("persistence", metric);
    return {
      tooltip: { trigger: "axis" },
      legend: { top: 0 },
      grid: { left: 58, right: 24, bottom: 42, top: 46 },
      xAxis: { type: "category", name: "Горизонт", data: historicalRows.map((row) => `+${num(row, "horizon")}`) },
      yAxis: { type: "value", name: `${metricInfo[metric].label}, ${metricInfo[metric].unit}` },
      series: [
        { name: "Сверточная модель", type: "line", smooth: true, data: historicalRows.map((row) => (modelKey ? num(row, modelKey) : null)) },
        { name: "Инерционный прогноз", type: "line", smooth: true, data: historicalRows.map((row) => (persistenceKey ? num(row, persistenceKey) : null)) },
      ],
    };
  }, [historicalRows, metric]);

  const historicalDeltaOption = useMemo<EChartsOption>(() => {
    const key = historicalDeltaKey(metric);
    return {
      tooltip: { trigger: "axis" },
      grid: { left: 58, right: 24, bottom: 42, top: 30 },
      xAxis: { type: "category", name: "Горизонт", data: historicalRows.map((row) => `+${num(row, "horizon")}`) },
      yAxis: { type: "value", name: `Разница ${metricInfo[metric].label}` },
      series: [{ name: "Модель - инерционный прогноз", type: "bar", data: historicalRows.map((row) => (key ? num(row, key) : null)) }],
    };
  }, [historicalRows, metric]);

  const selectorOption = useMemo<EChartsOption>(() => {
    const key = selectorMetricKey(selectorMetric);
    const preferredRuns = ["regime_aware_selector_aux_edge_v2", "regime_aware_selector_v1", "open_water_penalty", "persistence"];
    const plottedRuns = preferredRuns.filter((run) => selectorRuns.includes(run));
    return {
      tooltip: { trigger: "axis" },
      legend: { top: 0 },
      grid: { left: 58, right: 20, bottom: 92, top: 54 },
      xAxis: { type: "category", data: selectorSplits.map(labelSplit), axisLabel: { rotate: 18 } },
      yAxis: { type: "value", name: `${metricInfo[selectorMetric].label}, ${metricInfo[selectorMetric].unit}` },
      series: plottedRuns.map((run) => ({
        name: labelRun(run),
        type: "bar",
        data: selectorSplits.map((split) => {
          const row = finalSummary.find((item) => str(item, "run") === run && str(item, "split") === split);
          return row ? num(row, key) : null;
        }),
      })),
    };
  }, [finalSummary, selectorMetric, selectorRuns, selectorSplits]);

  const gfsOption = useMemo<EChartsOption>(() => ({
    tooltip: { trigger: "axis" },
    legend: { top: 0 },
    grid: { left: 58, right: 24, bottom: 42, top: 46 },
    xAxis: { type: "category", name: "Горизонт", data: gfsGroupedRows.map((row) => `+${row.horizon}`) },
    yAxis: { type: "value", name: `${metricInfo[metric].label}, ${metricInfo[metric].unit}` },
    series: ["persistence", "gfs_adapter", "gfs_style"].map((model) => ({
      name: gfsModelLabels[model],
      type: "line",
      smooth: true,
      data: gfsGroupedRows.map((row) => row[model]),
    })),
  }), [gfsGroupedRows, metric]);

  const ciRows = useMemo(
    () => (metrics?.science?.scientific_baselines_ci || []).filter((row) => str(row, "scope") === "all" && str(row, "metric") === metric),
    [metric, metrics],
  );
  const ciOption = useMemo<EChartsOption>(() => ({
    tooltip: { trigger: "axis" },
    legend: { top: 0 },
    grid: { left: 170, right: 24, bottom: 48, top: 42 },
    xAxis: { type: "value", name: `Разница ${metricInfo[metric].label}` },
    yAxis: { type: "category", data: ciRows.map((row) => labelBaseline(str(row, "baseline"))) },
    series: [
      { name: "Нижняя граница", type: "bar", data: ciRows.map((row) => num(row, "ci_low")) },
      { name: "Средняя разница", type: "bar", data: ciRows.map((row) => num(row, "mean_delta")) },
      { name: "Верхняя граница", type: "bar", data: ciRows.map((row) => num(row, "ci_high")) },
    ],
  }), [ciRows, metric]);

  const selectorTableRows = useMemo(() => finalSummary.map((row) => ({
    run: labelRun(str(row, "run")),
    split: labelSplit(str(row, "split")),
    mae: num(row, "mean_mae"),
    rmse: num(row, "mean_rmse"),
    iou15: num(row, "mean_iou"),
    dice: num(row, "mean_dice"),
  })), [finalSummary]);

  const historicalTableRows = useMemo(() => historicalRows.map((row) => ({
    horizon: num(row, "horizon"),
    model_mae: num(row, "cnn_mae"),
    persistence_mae: num(row, "persistence_mae"),
    delta_mae: num(row, "mae_delta"),
    model_rmse: num(row, "cnn_rmse"),
    persistence_rmse: num(row, "persistence_rmse"),
    delta_rmse: num(row, "rmse_delta"),
    model_iou15: num(row, "cnn_iou15"),
    persistence_iou15: num(row, "persistence_iou15"),
    delta_iou15: num(row, "iou_delta"),
  })), [historicalRows]);

  if (!metrics) {
    return <section className="panel"><h3>Метрики</h3><p className="muted">Загрузка метрик...</p></section>;
  }

  const selector = metrics.final_selector;
  const summary = metrics.summary?.final_selector as Record<string, unknown> | undefined;
  const activeMetric = metricInfo[metric];
  const activeSelectorMetric = metricInfo[selectorMetric];
  const bestSelector = bestSelectorRow(finalSummary, selectorMetric);
  const historicalWinCount = historicalRows.filter((row) => isImprovement(metric, num(row, historicalDeltaKey(metric) || ""))).length;
  const gfsStyleWins = gfsRows.filter((row) => {
    const style = num(row, `gfs_style_${metric}`);
    const adapter = num(row, `gfs_adapter_${metric}`);
    if (style === null || adapter === null) return false;
    return metricInfo[metric].direction === "min" ? style < adapter : style > adapter;
  }).length;

  return (
    <section className="metrics-view">
      <article className="panel metrics-summary">
        <div className="panel-title-row">
          <div>
            <h3>Метрики качества прогноза</h3>
            <p>
              Страница объединяет историческую проверку, сравнение с базовыми алгоритмами и оценку итогового селектора.
              Эти таблицы и графики можно использовать как основу раздела с экспериментальными результатами.
            </p>
          </div>
          <span className="data-stamp">Обновлено: {metrics.generated_at_utc?.replace("T", " ").replace("+00:00", " UTC")}</span>
        </div>
        <div className="metric-kpis">
          <div><span>Итоговая модель</span><strong>{labelRun(selector?.promoted_model || "n/a")}</strong></div>
          <div><span>Средний RMSE</span><strong>{fmt(typeof summary?.v2_mean_rmse === "number" ? summary.v2_mean_rmse : null)}</strong></div>
          <div><span>Средний MAE</span><strong>{fmt(typeof summary?.v2_mean_mae === "number" ? summary.v2_mean_mae : null)}</strong></div>
        </div>
      </article>

      <article className="panel metrics-controls">
        <h3>Параметры анализа</h3>
        <label>
          Набор результатов
          <select value={dataset} onChange={(event) => setDataset(event.target.value as DatasetKey)}>
            <option value="selector">Итоговый селектор</option>
            <option value="historical">Историческая CNN-модель</option>
            <option value="gfs">Оперативные GFS-входы</option>
          </select>
        </label>
        <label>
          Историческая выборка
          <select value={historicalSplit} onChange={(event) => setHistoricalSplit(event.target.value)}>
            {historicalSplits.map((split) => <option key={split} value={split}>{labelSplit(split)}</option>)}
          </select>
        </label>
        <label>
          Метрика для графиков по горизонту
          <select value={metric} onChange={(event) => setMetric(event.target.value as MetricKey)}>
            {(["mae", "rmse", "iou15"] as MetricKey[]).map((key) => <option key={key} value={key}>{metricInfo[key].label}</option>)}
          </select>
        </label>
        <label>
          Метрика итогового селектора
          <select value={selectorMetric} onChange={(event) => setSelectorMetric(event.target.value as MetricKey)}>
            {(["mae", "rmse", "iou15", "dice"] as MetricKey[]).map((key) => <option key={key} value={key}>{metricInfo[key].label}</option>)}
          </select>
        </label>
      </article>

      <article className="panel metric-explainers">
        <h3>Интерпретация</h3>
        <div>
          <strong>{activeMetric.label}</strong>
          <span>{activeMetric.description} Направление улучшения: {activeMetric.direction === "min" ? "меньше лучше" : "больше лучше"}.</span>
        </div>
        <div>
          <strong>Вывод по текущему срезу</strong>
          <span>
            На выборке `{labelSplit(historicalSplit)}` модель лучше инерционного прогноза по {activeMetric.label} на {historicalWinCount} из {historicalRows.length} горизонтов.
            Для оперативных GFS-входов GFS-style модель лучше GFS-адаптера в {gfsStyleWins} из {gfsRows.length} случаев по выбранной метрике.
          </span>
        </div>
        {bestSelector && (
          <div>
            <strong>Лучший селектор по {activeSelectorMetric.label}</strong>
            <span>{labelRun(str(bestSelector, "run"))}, {labelSplit(str(bestSelector, "split"))}: {fmt(num(bestSelector, selectorMetricKey(selectorMetric)))}</span>
          </div>
        )}
      </article>

      {dataset === "selector" && (
        <>
          <EChartPanel
            title={`Итоговый селектор: ${activeSelectorMetric.label} по выборкам`}
            description="Сравнение продвигаемого селектора, вариантов калибровки и инерционного базового прогноза."
            option={selectorOption}
          />
          <EChartPanel
            title={`Bootstrap-интервалы относительно базовых алгоритмов: ${activeMetric.label}`}
            description="Если интервал целиком расположен в сторону улучшения, результат устойчивее к выбору тестовых дат."
            option={ciOption}
          />
        </>
      )}

      {dataset === "historical" && (
        <>
          <EChartPanel
            title={`${labelSplit(historicalSplit)}: ${activeMetric.label} по горизонту`}
            description={`Сравнение исторической сверточной модели с инерционным прогнозом. Для ${activeMetric.label}: ${activeMetric.direction === "min" ? "меньше лучше" : "больше лучше"}.`}
            option={historicalOption}
          />
          <EChartPanel
            title={`Разница ${activeMetric.label} относительно инерционного прогноза`}
            description="Для MAE/RMSE отрицательная разница означает улучшение. Для IoU15 положительная разница означает улучшение."
            option={historicalDeltaOption}
          />
        </>
      )}

      {dataset === "gfs" && (
        <>
          <EChartPanel
            title={`Оперативные GFS-входы: ${activeMetric.label} по горизонту`}
            description="Сравнение инерционного прогноза, GFS-адаптера и GFS-style модели на доступных оперативных датах."
            option={gfsOption}
          />
          <EChartPanel
            title={`Bootstrap-интервалы относительно базовых алгоритмов: ${activeMetric.label}`}
            description="Интервалы показывают устойчивость выигрыша итоговой модели относительно научных базовых алгоритмов."
            option={ciOption}
          />
        </>
      )}

      <article className="panel metrics-table metrics-summary">
        <div className="panel-title-row">
          <div>
            <h3>Таблица итогового селектора</h3>
            <p className="muted">Агрегированные значения по выборкам. Подходит для переноса в раздел результатов диссертации.</p>
          </div>
          <button className="secondary" onClick={() => downloadCsv("selector_metrics.csv", selectorTableRows)}>
            Скачать CSV
          </button>
        </div>
        <table>
          <thead>
            <tr>
              <th>Модель</th>
              <th>Выборка</th>
              <th>MAE</th>
              <th>RMSE</th>
              <th>IoU15</th>
              <th>Dice15</th>
            </tr>
          </thead>
          <tbody>
            {selectorTableRows.map((row) => (
              <tr key={`${row.run}-${row.split}`}>
                <td>{row.run}</td>
                <td>{row.split}</td>
                <td>{fmt(row.mae)}</td>
                <td>{fmt(row.rmse)}</td>
                <td>{fmt(row.iou15)}</td>
                <td>{fmt(row.dice)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </article>

      <article className="panel metrics-table metrics-summary">
        <div className="panel-title-row">
          <div>
            <h3>Историческое сравнение по горизонту</h3>
            <p className="muted">Разница считается как модель минус инерционный прогноз.</p>
          </div>
          <button className="secondary" onClick={() => downloadCsv("historical_horizon_metrics.csv", historicalTableRows)}>
            Скачать CSV
          </button>
        </div>
        <table>
          <thead>
            <tr>
              <th>Горизонт</th>
              <th>MAE модели</th>
              <th>MAE инерц.</th>
              <th>ΔMAE</th>
              <th>RMSE модели</th>
              <th>RMSE инерц.</th>
              <th>ΔRMSE</th>
              <th>IoU15 модели</th>
              <th>IoU15 инерц.</th>
              <th>ΔIoU15</th>
            </tr>
          </thead>
          <tbody>
            {historicalTableRows.map((row) => (
              <tr key={row.horizon}>
                <td>+{row.horizon}</td>
                <td>{fmt(row.model_mae)}</td>
                <td>{fmt(row.persistence_mae)}</td>
                <td className={isImprovement("mae", row.delta_mae) ? "metric-good" : "metric-bad"}>{fmt(row.delta_mae)}</td>
                <td>{fmt(row.model_rmse)}</td>
                <td>{fmt(row.persistence_rmse)}</td>
                <td className={isImprovement("rmse", row.delta_rmse) ? "metric-good" : "metric-bad"}>{fmt(row.delta_rmse)}</td>
                <td>{fmt(row.model_iou15)}</td>
                <td>{fmt(row.persistence_iou15)}</td>
                <td className={isImprovement("iou15", row.delta_iou15) ? "metric-good" : "metric-bad"}>{fmt(row.delta_iou15)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </article>
    </section>
  );
}
