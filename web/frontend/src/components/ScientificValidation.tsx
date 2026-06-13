import { useMemo } from "react";
import type { EChartsOption } from "echarts";
import type { MetricsPayload } from "../api/client";
import { EChartPanel } from "./EChartPanel";

type Row = Record<string, unknown>;

const baselineLabels: Record<string, string> = {
  persistence: "Инерционный прогноз",
  climatology: "Климатологический прогноз",
  anomaly_climatology: "Климатология аномалий",
  adapter: "GFS-адаптер",
};

const modelLabels: Record<string, string> = {
  adapter: "GFS-адаптер",
  dilated_single: "Расширенная сверточная модель",
  unet_front_loaded: "U-Net с ранней загрузкой признаков",
  current_mean_ensemble: "Усредненный ансамбль текущих моделей",
  edge_mean_ensemble: "Ансамбль моделей ледовой кромки",
  hybrid_current065_edge035: "Гибридный ансамбль 0.65/0.35",
  horizon_conv_gru: "ConvGRU по горизонту прогноза",
  horizon_conv_lstm: "ConvLSTM по горизонту прогноза",
  convgru_aux: "ConvGRU с дополнительными признаками",
  regime_aware_selector_aux_edge_v2: "Режимно-зависимый селектор с кромкой",
};

const stepLabels: Record<string, string> = {
  "adapter -> current mean ensemble": "GFS-адаптер -> усредненный ансамбль",
  "current mean -> 0.65/0.35 edge hybrid": "Усредненный ансамбль -> гибрид с моделью кромки",
  "0.65/0.35 hybrid -> +1 ConvGRU selector": "Гибрид -> селектор ConvGRU для +1 суток",
  "0.65/0.35 hybrid -> +1 ConvLSTM selector": "Гибрид -> селектор ConvLSTM для +1 суток",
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

function labelBaseline(value: string) {
  return baselineLabels[value] || value;
}

function labelModel(value: string) {
  return modelLabels[value] || value;
}

function labelStep(value: string) {
  return stepLabels[value] || value.replace("->", "->");
}

function fmt(value: number | null, digits = 3) {
  return value === null ? "n/a" : value.toFixed(digits);
}

function isUsefulDelta(metric: string, value: number | null) {
  if (value === null) return false;
  return metric === "iou15" ? value > 0 : value < 0;
}

function stableInterval(metric: string, low: number | null, high: number | null) {
  if (low === null || high === null) return "Недостаточно данных";
  if (metric === "iou15") {
    if (low > 0 && high > 0) return "Устойчивое улучшение";
    if (low < 0 && high < 0) return "Устойчивое ухудшение";
  } else {
    if (low < 0 && high < 0) return "Устойчивое улучшение";
    if (low > 0 && high > 0) return "Устойчивое ухудшение";
  }
  return "Неоднозначный интервал";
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

type Props = {
  metrics: MetricsPayload | null;
};

export function ScientificValidation({ metrics }: Props) {
  const ciRows = metrics?.science?.scientific_baselines_ci || [];
  const testCiRows = useMemo(
    () => ciRows.filter((row) => str(row, "scope") === "test"),
    [ciRows],
  );
  const allCiRows = useMemo(
    () => ciRows.filter((row) => str(row, "scope") === "all"),
    [ciRows],
  );
  const ablationRows = metrics?.science?.ablation_summary || [];
  const incrementalRows = metrics?.science?.ablation_incremental_ci || [];
  const bestAblations = useMemo(
    () => ablationRows
      .filter((row) => str(row, "model") !== "adapter")
      .sort((a, b) => (num(a, "mean_drmse") ?? 0) - (num(b, "mean_drmse") ?? 0))
      .slice(0, 8),
    [ablationRows],
  );

  const rmseCiRows = useMemo(() => testCiRows.filter((row) => str(row, "metric") === "rmse"), [testCiRows]);
  const iouCiRows = useMemo(() => testCiRows.filter((row) => str(row, "metric") === "iou15"), [testCiRows]);

  const ciOption = useMemo<EChartsOption>(() => ({
    tooltip: { trigger: "axis" },
    legend: { top: 0 },
    grid: { left: 176, right: 24, bottom: 44, top: 44 },
    xAxis: { type: "value", name: "Разница RMSE, п.п." },
    yAxis: { type: "category", data: rmseCiRows.map((row) => labelBaseline(str(row, "baseline"))) },
    series: [
      { name: "Нижняя граница", type: "bar", data: rmseCiRows.map((row) => num(row, "ci_low")) },
      { name: "Средняя разница", type: "bar", data: rmseCiRows.map((row) => num(row, "mean_delta")) },
      { name: "Верхняя граница", type: "bar", data: rmseCiRows.map((row) => num(row, "ci_high")) },
    ],
  }), [rmseCiRows]);

  const iouCiOption = useMemo<EChartsOption>(() => ({
    tooltip: { trigger: "axis" },
    legend: { top: 0 },
    grid: { left: 176, right: 24, bottom: 44, top: 44 },
    xAxis: { type: "value", name: "Разница IoU15" },
    yAxis: { type: "category", data: iouCiRows.map((row) => labelBaseline(str(row, "baseline"))) },
    series: [
      { name: "Нижняя граница", type: "bar", data: iouCiRows.map((row) => num(row, "ci_low")) },
      { name: "Средняя разница", type: "bar", data: iouCiRows.map((row) => num(row, "mean_delta")) },
      { name: "Верхняя граница", type: "bar", data: iouCiRows.map((row) => num(row, "ci_high")) },
    ],
  }), [iouCiRows]);

  const ablationOption = useMemo<EChartsOption>(() => ({
    tooltip: { trigger: "axis" },
    legend: { top: 0 },
    grid: { left: 72, right: 24, bottom: 116, top: 48 },
    xAxis: { type: "category", data: bestAblations.map((row) => labelModel(str(row, "model"))), axisLabel: { rotate: 28 } },
    yAxis: { type: "value", name: "Разница с GFS-адаптером" },
    series: [
      { name: "dRMSE", type: "bar", data: bestAblations.map((row) => num(row, "mean_drmse")) },
      { name: "dMAE", type: "bar", data: bestAblations.map((row) => num(row, "mean_dmae")) },
    ],
  }), [bestAblations]);

  const incrementalRmseRows = useMemo(
    () => incrementalRows.filter((row) => str(row, "metric") === "rmse"),
    [incrementalRows],
  );
  const incrementalOption = useMemo<EChartsOption>(() => ({
    tooltip: { trigger: "axis" },
    legend: { top: 0 },
    grid: { left: 70, right: 24, bottom: 124, top: 48 },
    xAxis: { type: "category", data: incrementalRmseRows.map((row) => labelStep(str(row, "step"))), axisLabel: { rotate: 24 } },
    yAxis: { type: "value", name: "Инкрементальная dRMSE" },
    series: [
      { name: "Средняя разница", type: "bar", data: incrementalRmseRows.map((row) => num(row, "mean_delta")) },
      { name: "Нижняя граница", type: "line", data: incrementalRmseRows.map((row) => num(row, "ci_low")) },
      { name: "Верхняя граница", type: "line", data: incrementalRmseRows.map((row) => num(row, "ci_high")) },
    ],
  }), [incrementalRmseRows]);

  if (!metrics) {
    return <section className="panel"><h3>Научная валидация</h3><p className="muted">Загрузка данных...</p></section>;
  }

  const selector = metrics.final_selector;
  const summary = metrics.summary?.final_selector as Record<string, unknown> | undefined;
  const validationRows = allCiRows.map((row) => ({
    scope: str(row, "scope"),
    baseline: labelBaseline(str(row, "baseline")),
    metric: str(row, "metric").toUpperCase(),
    mean_delta: num(row, "mean_delta"),
    ci_low: num(row, "ci_low"),
    ci_high: num(row, "ci_high"),
    conclusion: stableInterval(str(row, "metric"), num(row, "ci_low"), num(row, "ci_high")),
  }));
  const incrementalTableRows = incrementalRows.map((row) => ({
    step: labelStep(str(row, "step")),
    metric: str(row, "metric").toUpperCase(),
    mean_delta: num(row, "mean_delta"),
    ci_low: num(row, "ci_low"),
    ci_high: num(row, "ci_high"),
    conclusion: stableInterval(str(row, "metric"), num(row, "ci_low"), num(row, "ci_high")),
  }));
  const stableClaims = validationRows.filter((row) => row.conclusion === "Устойчивое улучшение").length;

  return (
    <section className="validation-view">
      <article className="panel validation-hero">
        <div className="panel-title-row">
          <div>
            <h3>Научная валидация</h3>
            <p>
              Раздел показывает, насколько итоговый алгоритм предсказания ледовой обстановки превосходит базовые подходы,
              какие компоненты архитектуры дают вклад и какие ограничения остаются для интерпретации результата.
            </p>
          </div>
          <span className="data-stamp">Устойчивых улучшений: {stableClaims}</span>
        </div>
      </article>

      <article className="panel validation-card">
        <h3>Экспериментальная постановка</h3>
        <p>
          Целевая величина - концентрация морского льда SIC на горизонте 1-7 суток для Баренцева и Карского морей.
          Качество оценивается по непрерывным ошибкам MAE/RMSE и по совпадению ледовой маски с порогом 15% через IoU15.
          Сравнение выполняется против инерционного прогноза, климатологических базовых алгоритмов и GFS-адаптера.
        </p>
      </article>

      <article className="panel validation-card">
        <h3>Данные и разбиение</h3>
        <dl>
          <dt>Горизонт</dt>
          <dd>1-7 суток</dd>
          <dt>Регион</dt>
          <dd>Баренцево и Карское моря, расширенная расчетная область</dd>
          <dt>Проверка</dt>
          <dd>Валидационная, тестовая, слабая сезонная и зимняя выборки</dd>
          <dt>Истина</dt>
          <dd>Спутниковая SIC, согласованная с сеткой прогноза</dd>
        </dl>
      </article>

      <article className="panel validation-card">
        <h3>Итоговая модель</h3>
        <dl>
          <dt>Селектор</dt>
          <dd>{labelModel(selector?.promoted_model || "n/a")}</dd>
          <dt>Основная ветвь</dt>
          <dd>{selector?.default_branch || "n/a"}</dd>
          <dt>Ветвь слабого сезона</dt>
          <dd>{selector?.weak_branch || "n/a"}</dd>
          <dt>Правило выбора</dt>
          <dd>{selector?.rule || "n/a"}</dd>
          <dt>Средний RMSE</dt>
          <dd>{fmt(typeof summary?.v2_mean_rmse === "number" ? summary.v2_mean_rmse : null)}</dd>
        </dl>
      </article>

      <article className="panel validation-card">
        <h3>Проверяемые утверждения</h3>
        <div className="claim-list">
          <div>
            <strong>Утверждение 1</strong>
            <span>Итоговая модель снижает RMSE относительно инерционного прогноза на тестовой выборке.</span>
          </div>
          <div>
            <strong>Утверждение 2</strong>
            <span>Сравнение с климатологическими базовыми алгоритмами подтверждает, что модель использует текущую динамику, а не только сезонную норму.</span>
          </div>
          <div>
            <strong>Утверждение 3</strong>
            <span>Гибридизация с моделью ледовой кромки дает измеримый вклад по RMSE и сохраняет качество ледовой маски.</span>
          </div>
        </div>
      </article>

      <EChartPanel
        title="Доверительные интервалы RMSE на тестовой выборке"
        description="Отрицательная разница означает снижение ошибки относительно базового алгоритма. Интервал целиком ниже нуля указывает на устойчивое улучшение."
        option={ciOption}
      />
      <EChartPanel
        title="Доверительные интервалы IoU15 на тестовой выборке"
        description="Положительная разница означает лучшее совпадение ледовой маски относительно базового алгоритма."
        option={iouCiOption}
      />
      <EChartPanel
        title="Абляционный анализ относительно GFS-адаптера"
        description="Отрицательные dRMSE/dMAE означают улучшение по сравнению с GFS-адаптером. График показывает лучшие варианты архитектурных изменений."
        option={ablationOption}
      />
      <EChartPanel
        title="Инкрементальный вклад этапов улучшения"
        description="Показывает, какие переходы между вариантами модели дают устойчивое улучшение, а какие требуют дополнительной проверки."
        option={incrementalOption}
      />

      <article className="panel validation-table">
        <div className="panel-title-row">
          <div>
            <h3>Доказательная таблица по базовым алгоритмам</h3>
            <p className="muted">Средняя разница и bootstrap-интервалы для полного набора проверочных случаев.</p>
          </div>
          <button className="secondary" onClick={() => downloadCsv("validation_baseline_evidence.csv", validationRows)}>
            Скачать CSV
          </button>
        </div>
        <table>
          <thead>
            <tr>
              <th>Область</th>
              <th>Базовый алгоритм</th>
              <th>Метрика</th>
              <th>Средняя разница</th>
              <th>CI low</th>
              <th>CI high</th>
              <th>Вывод</th>
            </tr>
          </thead>
          <tbody>
            {validationRows.map((row) => (
              <tr key={`${row.scope}-${row.baseline}-${row.metric}`}>
                <td>{row.scope}</td>
                <td>{row.baseline}</td>
                <td>{row.metric}</td>
                <td className={isUsefulDelta(row.metric.toLowerCase(), row.mean_delta) ? "metric-good" : "metric-bad"}>{fmt(row.mean_delta)}</td>
                <td>{fmt(row.ci_low)}</td>
                <td>{fmt(row.ci_high)}</td>
                <td>{row.conclusion}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </article>

      <article className="panel validation-table">
        <div className="panel-title-row">
          <div>
            <h3>Инкрементальные абляции</h3>
            <p className="muted">Показывает вклад отдельных переходов в развитии модели.</p>
          </div>
          <button className="secondary" onClick={() => downloadCsv("validation_incremental_ablation.csv", incrementalTableRows)}>
            Скачать CSV
          </button>
        </div>
        <table>
          <thead>
            <tr>
              <th>Этап</th>
              <th>Метрика</th>
              <th>Средняя разница</th>
              <th>CI low</th>
              <th>CI high</th>
              <th>Вывод</th>
            </tr>
          </thead>
          <tbody>
            {incrementalTableRows.map((row) => (
              <tr key={`${row.step}-${row.metric}`}>
                <td>{row.step}</td>
                <td>{row.metric}</td>
                <td className={isUsefulDelta(row.metric.toLowerCase(), row.mean_delta) ? "metric-good" : "metric-bad"}>{fmt(row.mean_delta)}</td>
                <td>{fmt(row.ci_low)}</td>
                <td>{fmt(row.ci_high)}</td>
                <td>{row.conclusion}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </article>

      <article className="panel validation-card validation-table">
        <h3>Ограничения достоверности</h3>
        <p>
          Оперативная проверка зависит от качества входного GFS-прогноза и числа доступных прогонов. Спутниковая SIC также
          содержит неопределенность в зоне кромки и в условиях сложной облачности или смешанного ледового покрова. Поэтому
          устойчивые выводы следует формулировать по нескольким метрикам сразу, а слабые сезонные режимы дополнительно
          проверять на расширенном backtest-периоде.
        </p>
      </article>
    </section>
  );
}
