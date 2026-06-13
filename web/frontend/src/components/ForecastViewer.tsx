import { useEffect, useMemo, useState } from "react";
import type { ForecastCatalogItem, ForecastMapData } from "../api/client";
import { ForecastCanvas } from "./ForecastCanvas";

const layerDescriptions: Record<string, string> = {
  prediction: "Калиброванный прогноз концентрации морского льда, выбранный как основной оперативный слой.",
  raw_selector: "Исходный выход селектора до дополнительной калибровки областей открытой воды.",
  default_model: "Основная ветвь модели для большинства сезонных режимов ледовой обстановки.",
  weak_model: "Ветвь модели для слабого ледового сезона, где обычная динамика ледового покрова хуже описывает данные.",
  open_water_mask: "Маска калибровки открытой воды. Показывает области, где прогноз был дополнительно подавлен.",
  disagreement: "Расхождение ветвей модели. Высокие значения указывают на повышенную неопределенность селектора.",
  confidence: "Производная карта уверенности прогноза. Рассчитывается как обратная величина к расхождению ветвей модели: чем выше значение, тем согласованнее ветви и тем выше доверие к прогнозу.",
  persistence: "Инерционный базовый прогноз: состояние льда сохраняется таким же, как в исходный день.",
  source: "Исходная спутниковая концентрация морского льда на дату прогноза.",
  delta_vs_persistence: "Разница между прогнозом модели и инерционным базовым прогнозом.",
};

type LayerStats = {
  min: number;
  mean: number;
  max: number;
  valid: number;
  iceShare: number | null;
};

function getLayer(mapData: ForecastMapData | null, layerId: string) {
  return mapData?.layers.find((layer) => layer.id === layerId) || null;
}

function isDerivedConfidenceAvailable(mapData: ForecastMapData | null) {
  return !!getLayer(mapData, "disagreement") && !getLayer(mapData, "confidence");
}

function buildConfidenceMapData(mapData: ForecastMapData | null): ForecastMapData | null {
  if (!mapData || !isDerivedConfidenceAvailable(mapData)) return mapData;
  const disagreement = getLayer(mapData, "disagreement");
  if (!disagreement) return mapData;
  const confidence = disagreement.values.map((row) =>
    row.map((value) => {
      if (typeof value !== "number" || !Number.isFinite(value)) return null;
      return Math.max(0, Math.min(100, 100 - (value / 50) * 100));
    }),
  );
  return {
    ...mapData,
    layers: [
      ...mapData.layers,
      {
        id: "confidence",
        label: "Уверенность прогноза",
        unit: "%",
        values: confidence,
      },
    ],
  };
}

function calcStats(mapData: ForecastMapData | null, layerId: string): LayerStats | null {
  const layer = getLayer(mapData, layerId);
  if (!layer) return null;
  const values = layer.values.flat().filter((value): value is number => typeof value === "number" && Number.isFinite(value));
  if (!values.length) return null;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
  const isSicLayer = !layer.id.includes("delta") && !layer.id.includes("disagreement") && !layer.id.includes("mask");
  const iceShare = isSicLayer ? values.filter((value) => value >= 15).length / values.length : null;
  return { min, mean, max, valid: values.length, iceShare };
}

function calcLayerDelta(mapData: ForecastMapData | null, leftId: string, rightId: string) {
  const left = getLayer(mapData, leftId);
  const right = getLayer(mapData, rightId);
  if (!left || !right || leftId === rightId) return null;
  const deltas: number[] = [];
  let leftIceOnly = 0;
  let rightIceOnly = 0;
  let bothIce = 0;
  let valid = 0;

  for (let y = 0; y < left.values.length; y += 1) {
    for (let x = 0; x < (left.values[y]?.length || 0); x += 1) {
      const a = left.values[y]?.[x];
      const b = right.values[y]?.[x];
      if (typeof a !== "number" || typeof b !== "number" || !Number.isFinite(a) || !Number.isFinite(b)) continue;
      valid += 1;
      deltas.push(a - b);
      const aIce = a >= 15;
      const bIce = b >= 15;
      if (aIce && bIce) bothIce += 1;
      if (aIce && !bIce) leftIceOnly += 1;
      if (!aIce && bIce) rightIceOnly += 1;
    }
  }

  if (!deltas.length || valid === 0) return null;
  return {
    valid,
    meanDelta: deltas.reduce((sum, value) => sum + value, 0) / deltas.length,
    meanAbsDelta: deltas.reduce((sum, value) => sum + Math.abs(value), 0) / deltas.length,
    leftIceOnlyShare: leftIceOnly / valid,
    rightIceOnlyShare: rightIceOnly / valid,
    bothIceShare: bothIce / valid,
  };
}

function preferredCompareLayer(layers: Array<{ id: string }>, selectedLayer: string) {
  const candidates = ["confidence", "disagreement", "persistence", "source", "raw_selector", "default_model", "weak_model"];
  return candidates.find((id) => id !== selectedLayer && layers.some((layer) => layer.id === id))
    || layers.find((layer) => layer.id !== selectedLayer)?.id
    || selectedLayer;
}

type Props = {
  forecasts: ForecastCatalogItem[];
  modelOptions: string[];
  dateOptions: ForecastCatalogItem[];
  selectedForecast?: ForecastCatalogItem;
  selectedModel: string;
  selectedDate: string;
  selectedHorizon: number;
  selectedLayer: string;
  mapData: ForecastMapData | null;
  mapLoading: boolean;
  onModelChange: (value: string) => void;
  onDateChange: (value: string) => void;
  onHorizonChange: (value: number) => void;
  onLayerChange: (value: string) => void;
};

export function ForecastViewer({
  forecasts,
  modelOptions,
  dateOptions,
  selectedForecast,
  selectedModel,
  selectedDate,
  selectedHorizon,
  selectedLayer,
  mapData,
  mapLoading,
  onModelChange,
  onDateChange,
  onHorizonChange,
  onLayerChange,
}: Props) {
  const [viewMode, setViewMode] = useState<"single" | "compare">("single");
  const [compareLayer, setCompareLayer] = useState("");
  const [syncView, setSyncView] = useState<{ center: [number, number]; zoom: number } | null>(null);
  const displayMapData = useMemo(() => buildConfidenceMapData(mapData), [mapData]);
  const baseLayers = selectedForecast?.layers || [];
  const derivedLayerOptions = useMemo(
    () => isDerivedConfidenceAvailable(mapData) ? [{ id: "confidence", label: "Уверенность прогноза", unit: "%" }] : [],
    [mapData],
  );
  const availableLayers = useMemo(() => {
    const known = new Set(baseLayers.map((layer) => layer.id));
    return [...baseLayers, ...derivedLayerOptions.filter((layer) => !known.has(layer.id))];
  }, [baseLayers, derivedLayerOptions]);
  const currentLayer = availableLayers.find((layer) => layer.id === selectedLayer);
  const stats = useMemo(() => calcStats(displayMapData, selectedLayer), [displayMapData, selectedLayer]);
  const compareStats = useMemo(() => calcStats(displayMapData, compareLayer), [compareLayer, displayMapData]);
  const deltaStats = useMemo(() => calcLayerDelta(displayMapData, selectedLayer, compareLayer), [compareLayer, displayMapData, selectedLayer]);
  const compareLayerMeta = availableLayers.find((layer) => layer.id === compareLayer);

  useEffect(() => {
    if (!availableLayers.length) return;
    if (!compareLayer || compareLayer === selectedLayer || !availableLayers.some((layer) => layer.id === compareLayer)) {
      setCompareLayer(preferredCompareLayer(availableLayers, selectedLayer));
    }
  }, [availableLayers, compareLayer, selectedLayer]);

  useEffect(() => {
    setSyncView(null);
  }, [selectedModel, selectedDate, selectedHorizon, selectedLayer, compareLayer]);

  return (
    <section className="forecast-workspace">
      <aside className="panel controls-panel">
        <h3>Параметры прогноза</h3>
        <label>
          Модель
          <select value={selectedModel} onChange={(event) => onModelChange(event.target.value)}>
            {modelOptions.map((model) => (
              <option key={model} value={model}>{model}</option>
            ))}
          </select>
        </label>
        <label>
          Дата
          <select value={selectedDate} onChange={(event) => onDateChange(event.target.value)}>
            {dateOptions.map((item) => (
              <option key={item.source_date} value={item.source_date}>{item.source_date}</option>
            ))}
          </select>
        </label>
        <div className="forecast-note">
          <strong>{selectedForecast?.label || selectedModel}</strong>
          <span>Артефактов прогноза: {forecasts.length}</span>
          <span>Выбранный слой: {currentLayer?.label || selectedLayer}</span>
        </div>
      </aside>

      <section className="panel map-panel">
        <div className="map-panel-header">
          <div>
            <h3>Интерактивная карта</h3>
            <p className="muted">Дата прогноза {selectedDate || "n/a"}, горизонт +{selectedHorizon} сут.</p>
          </div>
          <div className="horizon-tabs">
            {(selectedForecast?.horizons || [1, 2, 3, 4, 5, 6, 7]).map((horizon) => (
              <button
                key={horizon}
                className={selectedHorizon === horizon ? "active" : ""}
                onClick={() => onHorizonChange(horizon)}
              >
                +{horizon}
              </button>
            ))}
          </div>
        </div>

        <div className="layer-tabs">
          {availableLayers.map((layer) => (
            <button
              key={layer.id}
              className={selectedLayer === layer.id ? "active" : ""}
              onClick={() => onLayerChange(layer.id)}
            >
              {layer.label}
            </button>
          ))}
        </div>

        <div className="layer-context">
          <strong>{currentLayer?.label || selectedLayer}</strong>
          <span>{layerDescriptions[selectedLayer] || "Слой прогноза из экспортированных данных модели."}</span>
        </div>

        <div className="viewer-mode-row">
          <div className="segmented-control" aria-label="Режим просмотра карты">
            <button className={viewMode === "single" ? "active" : ""} onClick={() => setViewMode("single")}>Один слой</button>
            <button className={viewMode === "compare" ? "active" : ""} onClick={() => setViewMode("compare")}>Сравнение</button>
          </div>
          {viewMode === "compare" && (
            <label className="inline-select">
              Сравнить с
              <select value={compareLayer} onChange={(event) => setCompareLayer(event.target.value)}>
                {availableLayers.filter((layer) => layer.id !== selectedLayer).map((layer) => (
                  <option key={layer.id} value={layer.id}>{layer.label}</option>
                ))}
              </select>
            </label>
          )}
        </div>

        {stats && (
          <div className="map-kpis">
            <div><span>Минимум</span><strong>{stats.min.toFixed(2)}</strong></div>
            <div><span>Среднее</span><strong>{stats.mean.toFixed(2)}</strong></div>
            <div><span>Максимум</span><strong>{stats.max.toFixed(2)}</strong></div>
            <div><span>Валидных ячеек</span><strong>{stats.valid}</strong></div>
            <div><span>Доля льда &gt;=15%</span><strong>{stats.iceShare === null ? "n/a" : `${(stats.iceShare * 100).toFixed(1)}%`}</strong></div>
          </div>
        )}

        {viewMode === "compare" && deltaStats && (
          <div className="comparison-summary">
            <div><span>Средняя разница</span><strong>{deltaStats.meanDelta.toFixed(2)} % SIC</strong></div>
            <div><span>Средняя абсолютная разница</span><strong>{deltaStats.meanAbsDelta.toFixed(2)} % SIC</strong></div>
            <div><span>Лед только в основном слое</span><strong>{(deltaStats.leftIceOnlyShare * 100).toFixed(1)}%</strong></div>
            <div><span>Лед только в слое сравнения</span><strong>{(deltaStats.rightIceOnlyShare * 100).toFixed(1)}%</strong></div>
          </div>
        )}

        {mapLoading && <div className="muted">Загрузка карты...</div>}
        {!mapLoading && displayMapData && viewMode === "single" && <ForecastCanvas mapData={displayMapData} layerId={selectedLayer} />}
        {!mapLoading && displayMapData && viewMode === "compare" && (
          <div className="comparison-maps">
            <div>
              <h4>{currentLayer?.label || selectedLayer}</h4>
              <ForecastCanvas mapData={displayMapData} layerId={selectedLayer} syncView={syncView} onSyncViewChange={setSyncView} />
            </div>
            <div>
              <h4>{compareLayerMeta?.label || compareLayer}</h4>
              <ForecastCanvas mapData={displayMapData} layerId={compareLayer} syncView={syncView} onSyncViewChange={setSyncView} />
              {compareStats && <p className="map-mini-note">Среднее значение: {compareStats.mean.toFixed(2)} % SIC, доля льда: {compareStats.iceShare === null ? "n/a" : `${(compareStats.iceShare * 100).toFixed(1)}%`}</p>}
            </div>
          </div>
        )}
        {!mapLoading && !mapData && <div className="muted">Нет данных для выбранной комбинации.</div>}
      </section>
    </section>
  );
}
