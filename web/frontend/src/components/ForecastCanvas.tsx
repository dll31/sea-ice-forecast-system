import L from "leaflet";
import "leaflet/dist/leaflet.css";
import { useEffect, useMemo, useRef, useState } from "react";
import type { ForecastMapData, ForecastMapLayer } from "../api/client";

type Range = {
  min: number;
  max: number;
};

type OverlayOptions = {
  showBoundary: boolean;
  showIceEdge: boolean;
};

function finiteValues(layer: ForecastMapLayer) {
  return layer.values.flat().filter((value): value is number => typeof value === "number" && Number.isFinite(value));
}

function layerRange(layer: ForecastMapLayer): Range {
  if (layer.id.includes("delta")) return { min: -50, max: 50 };
  if (layer.id.includes("disagreement")) return { min: 0, max: 50 };
  if (layer.id.includes("confidence")) return { min: 0, max: 100 };
  if (layer.id.includes("mask")) return { min: 0, max: 1 };
  return { min: 0, max: 100 };
}

function layerColors(layer: ForecastMapLayer) {
  if (layer.id.includes("delta")) return ["#2c7bb6", "#ffffbf", "#d7191c"];
  if (layer.id.includes("disagreement")) return ["#f7fbff", "#9ecae1", "#3182bd", "#08306b"];
  if (layer.id.includes("confidence")) return ["#7f1d1d", "#f59e0b", "#fef3c7", "#67e8f9", "#075985"];
  if (layer.id.includes("mask")) return ["#f8fafc", "#0f172a"];
  return ["#082f49", "#075985", "#0284c7", "#67e8f9", "#dff8ff", "#f8fdff"];
}

function mixHex(a: string, b: string, t: number) {
  const ca = hexToRgb(a);
  const cb = hexToRgb(b);
  const r = Math.round(ca.r + (cb.r - ca.r) * t);
  const g = Math.round(ca.g + (cb.g - ca.g) * t);
  const bl = Math.round(ca.b + (cb.b - ca.b) * t);
  return `rgb(${r},${g},${bl})`;
}

function hexToRgb(hex: string) {
  const value = hex.replace("#", "");
  return {
    r: parseInt(value.slice(0, 2), 16),
    g: parseInt(value.slice(2, 4), 16),
    b: parseInt(value.slice(4, 6), 16),
  };
}

function colorForValue(layer: ForecastMapLayer, range: Range, value: number) {
  const colors = layerColors(layer);
  const ratio = Math.max(0, Math.min(1, (value - range.min) / Math.max(range.max - range.min, 1e-9)));
  const scaled = ratio * (colors.length - 1);
  const index = Math.floor(scaled);
  const next = Math.min(colors.length - 1, index + 1);
  return mixHex(colors[index], colors[next], scaled - index);
}

function gridPointToContainerPoint(map: L.Map, mapData: ForecastMapData, point: [number, number]) {
  const x = Math.max(0, Math.min(mapData.width - 1, Math.round(point[0])));
  const displayY = Math.max(0, Math.min(mapData.height - 1, Math.round(point[1])));
  const y = mapData.height - displayY - 1;
  const lat = mapData.lat[y]?.[x];
  const lon = mapData.lon[y]?.[x];
  if (typeof lat !== "number" || typeof lon !== "number" || !Number.isFinite(lat) || !Number.isFinite(lon)) return null;
  return map.latLngToContainerPoint([lat, lon]);
}

class SicCanvasLayer extends L.Layer {
  private canvas: HTMLCanvasElement | null = null;
  private mapRef: L.Map | null = null;
  private tooltip: L.Tooltip | null = null;
  private readonly range: Range;

  constructor(
    private readonly mapData: ForecastMapData,
    private readonly layer: ForecastMapLayer,
    private readonly overlayOptions: OverlayOptions,
  ) {
    super();
    this.range = layerRange(layer);
  }

  onAdd(map: L.Map) {
    this.mapRef = map;
    this.canvas = L.DomUtil.create("canvas", "sic-canvas-layer");
    this.canvas.style.position = "absolute";
    this.canvas.style.pointerEvents = "none";
    map.getPanes().overlayPane.appendChild(this.canvas);
    map.on("move zoom resize", this.redraw, this);
    map.on("mousemove", this.handleMouseMove, this);
    map.on("mouseout", this.hideTooltip, this);
    this.redraw();
    return this;
  }

  onRemove(map: L.Map) {
    map.off("move zoom resize", this.redraw, this);
    map.off("mousemove", this.handleMouseMove, this);
    map.off("mouseout", this.hideTooltip, this);
    this.hideTooltip();
    if (this.canvas) L.DomUtil.remove(this.canvas);
    this.canvas = null;
    this.mapRef = null;
    return this;
  }

  redraw() {
    if (!this.mapRef || !this.canvas) return;
    const size = this.mapRef.getSize();
    const topLeft = this.mapRef.containerPointToLayerPoint([0, 0]);
    L.DomUtil.setPosition(this.canvas, topLeft);
    this.canvas.width = size.x;
    this.canvas.height = size.y;
    const ctx = this.canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, size.x, size.y);
    this.drawCells(ctx);
    this.drawOverlays(ctx);
  }

  drawCells(ctx: CanvasRenderingContext2D) {
    if (!this.mapRef) return;
    const values = this.layer.values;
    for (let y = 0; y < this.mapData.height; y += 1) {
      for (let x = 0; x < this.mapData.width; x += 1) {
        const value = values[y]?.[x];
        if (typeof value !== "number" || !Number.isFinite(value)) continue;
        const lat = this.mapData.lat[y]?.[x];
        const lon = this.mapData.lon[y]?.[x];
        if (typeof lat !== "number" || typeof lon !== "number" || !Number.isFinite(lat) || !Number.isFinite(lon)) continue;
        const p = this.mapRef.latLngToContainerPoint([lat, lon]);
        const pRight = this.neighborPoint(y, x + 1) || this.neighborPoint(y, x - 1);
        const pDown = this.neighborPoint(y + 1, x) || this.neighborPoint(y - 1, x);
        const w = pRight ? Math.max(4, Math.abs(pRight.x - p.x) + 4) : 6;
        const h = pDown ? Math.max(4, Math.abs(pDown.y - p.y) + 4) : 6;
        ctx.fillStyle = colorForValue(this.layer, this.range, value);
        ctx.fillRect(p.x - w / 2, p.y - h / 2, w, h);
      }
    }
  }

  neighborPoint(y: number, x: number) {
    if (!this.mapRef) return null;
    const lat = this.mapData.lat[y]?.[x];
    const lon = this.mapData.lon[y]?.[x];
    if (typeof lat !== "number" || typeof lon !== "number" || !Number.isFinite(lat) || !Number.isFinite(lon)) return null;
    return this.mapRef.latLngToContainerPoint([lat, lon]);
  }

  drawOverlays(ctx: CanvasRenderingContext2D) {
    if (!this.mapRef) return;
    (this.mapData.overlays || []).forEach((overlay) => {
      if (overlay.id === "valid_boundary" && !this.overlayOptions.showBoundary) return;
      if (overlay.id === "ice_edge_15" && !this.overlayOptions.showIceEdge) return;
      ctx.save();
      ctx.strokeStyle = overlay.id === "valid_boundary" ? "#111827" : "#ffb000";
      ctx.lineWidth = overlay.id === "valid_boundary" ? 2.5 : 3.5;
      ctx.globalAlpha = overlay.id === "valid_boundary" ? 0.88 : 1;
      if (overlay.id === "ice_edge_15") ctx.setLineDash([8, 5]);
      ctx.beginPath();
      (overlay.segments || []).forEach((segment) => {
        const a = gridPointToContainerPoint(this.mapRef as L.Map, this.mapData, segment[0]);
        const b = gridPointToContainerPoint(this.mapRef as L.Map, this.mapData, segment[1]);
        if (!a || !b) return;
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
      });
      ctx.stroke();
      ctx.restore();
    });
  }

  handleMouseMove(event: L.LeafletMouseEvent) {
    const nearest = this.findNearestCell(event.containerPoint);
    if (!nearest || !this.mapRef) {
      this.hideTooltip();
      return;
    }
    const content = `lat ${nearest.lat.toFixed(2)}, lon ${nearest.lon.toFixed(2)}<br>${this.layer.label}: ${nearest.value.toFixed(2)} ${this.layer.unit}`;
    if (!this.tooltip) {
      this.tooltip = L.tooltip({ sticky: true, opacity: 0.95, className: "sic-tooltip" });
    }
    this.tooltip.setLatLng(event.latlng).setContent(content).addTo(this.mapRef);
  }

  findNearestCell(point: L.Point) {
    if (!this.mapRef) return null;
    let best: { value: number; lat: number; lon: number } | null = null;
    let bestDistance = Infinity;
    const values = this.layer.values;
    for (let y = 0; y < this.mapData.height; y += 1) {
      for (let x = 0; x < this.mapData.width; x += 1) {
        const value = values[y]?.[x];
        if (typeof value !== "number" || !Number.isFinite(value)) continue;
        const lat = this.mapData.lat[y]?.[x];
        const lon = this.mapData.lon[y]?.[x];
        if (typeof lat !== "number" || typeof lon !== "number" || !Number.isFinite(lat) || !Number.isFinite(lon)) continue;
        const p = this.mapRef.latLngToContainerPoint([lat, lon]);
        const distance = Math.hypot(p.x - point.x, p.y - point.y);
        if (distance < bestDistance) {
          bestDistance = distance;
          best = { value, lat, lon };
        }
      }
    }
    return bestDistance <= 18 ? best : null;
  }

  hideTooltip() {
    if (this.tooltip && this.mapRef) {
      this.mapRef.removeLayer(this.tooltip);
      this.tooltip = null;
    }
  }
}

function legendGradient(layer: ForecastMapLayer) {
  return `linear-gradient(to right, ${layerColors(layer).join(",")})`;
}

function getMapBounds(mapData: ForecastMapData) {
  const latValues = mapData.lat.flat().filter((value): value is number => typeof value === "number" && Number.isFinite(value));
  const lonValues = mapData.lon.flat().filter((value): value is number => typeof value === "number" && Number.isFinite(value));
  const latMin = mapData.view_lat_min ?? mapData.lat_min ?? Math.min(...latValues);
  const latMax = mapData.view_lat_max ?? mapData.lat_max ?? Math.max(...latValues);
  const lonMin = mapData.view_lon_min ?? mapData.lon_min ?? Math.min(...lonValues);
  const lonMax = mapData.view_lon_max ?? mapData.lon_max ?? Math.max(...lonValues);
  return L.latLngBounds([latMin, lonMin], [latMax, lonMax]);
}

function fitMapToRegion(map: L.Map, mapData: ForecastMapData) {
  const bounds = getMapBounds(mapData);
  const paddedBounds = bounds.pad(0.015);
  map.invalidateSize();
  map.setMinZoom(0);
  map.setMaxZoom(18);
  map.fitBounds(paddedBounds, { animate: false });
  map.setMaxBounds(paddedBounds.pad(0.55));
  const baseZoom = map.getZoom();
  map.setMinZoom(baseZoom);
  map.setMaxZoom(baseZoom + 2);
}

type Props = {
  mapData: ForecastMapData;
  layerId: string;
  syncView?: { center: [number, number]; zoom: number } | null;
  onSyncViewChange?: (view: { center: [number, number]; zoom: number }) => void;
};

function sameView(map: L.Map, view: { center: [number, number]; zoom: number }) {
  const center = map.getCenter();
  return Math.abs(center.lat - view.center[0]) < 0.0001 && Math.abs(center.lng - view.center[1]) < 0.0001 && map.getZoom() === view.zoom;
}

export function ForecastCanvas({ mapData, layerId, syncView, onSyncViewChange }: Props) {
  const mapElementRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const tileRef = useRef<L.TileLayer | null>(null);
  const overlayRef = useRef<SicCanvasLayer | null>(null);
  const applyingSyncRef = useRef(false);
  const mapViewKeyRef = useRef("");
  const settledViewKeyRef = useRef("");
  const [showBoundary, setShowBoundary] = useState(true);
  const [showIceEdge, setShowIceEdge] = useState(true);
  const [showBasemap, setShowBasemap] = useState(true);
  const [zoom, setZoom] = useState<number | null>(null);
  const layer = mapData.layers.find((item) => item.id === layerId) || mapData.layers[0];
  const stats = useMemo(() => {
    const finite = layer ? finiteValues(layer) : [];
    const min = finite.length ? Math.min(...finite) : 0;
    const max = finite.length ? Math.max(...finite) : 0;
    return { min, max };
  }, [layer]);

  useEffect(() => {
    if (!mapElementRef.current || !layer) return;
    if (!mapRef.current) {
      mapRef.current = L.map(mapElementRef.current, {
        zoomControl: true,
        preferCanvas: true,
        attributionControl: true,
        scrollWheelZoom: true,
        doubleClickZoom: true,
        boxZoom: true,
        keyboard: true,
        dragging: true,
        touchZoom: true,
      });
      tileRef.current = L.tileLayer("https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png", {
        attribution: "&copy; OpenStreetMap contributors &copy; CARTO",
        maxZoom: 10,
      }).addTo(mapRef.current);
      mapRef.current.on("zoomend", () => setZoom(mapRef.current?.getZoom() ?? null));
    }

    const map = mapRef.current;
    if (showBasemap && tileRef.current && !map.hasLayer(tileRef.current)) {
      tileRef.current.addTo(map);
    }
    if (!showBasemap && tileRef.current && map.hasLayer(tileRef.current)) {
      map.removeLayer(tileRef.current);
    }
    map.invalidateSize();
    if (overlayRef.current) {
      map.removeLayer(overlayRef.current);
      overlayRef.current = null;
    }

    const mapViewKey = `${mapData.model}-${mapData.source_date}-${mapData.horizon}-${layer.id}`;
    const isNewMapView = mapViewKeyRef.current !== mapViewKey;
    if (isNewMapView) {
      fitMapToRegion(map, mapData);
      setZoom(map.getZoom());
      mapViewKeyRef.current = mapViewKey;
    }

    overlayRef.current = new SicCanvasLayer(mapData, layer, { showBoundary, showIceEdge }).addTo(map);
    if (isNewMapView) {
      settledViewKeyRef.current = "";
      const settleMap = () => {
        fitMapToRegion(map, mapData);
        overlayRef.current?.redraw();
        setZoom(map.getZoom());
      };
      window.requestAnimationFrame(settleMap);
      window.setTimeout(settleMap, 120);
      window.setTimeout(settleMap, 360);
      window.setTimeout(settleMap, 900);
    } else {
      window.setTimeout(() => {
        map.invalidateSize();
        overlayRef.current?.redraw();
      }, 0);
    }
  }, [layer, mapData, showBasemap, showBoundary, showIceEdge]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !syncView || sameView(map, syncView)) return;
    applyingSyncRef.current = true;
    map.setView(syncView.center, syncView.zoom, { animate: false });
    window.setTimeout(() => {
      applyingSyncRef.current = false;
      overlayRef.current?.redraw();
    }, 0);
  }, [syncView]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !onSyncViewChange) return;
    const publishView = () => {
      if (applyingSyncRef.current) return;
      const center = map.getCenter();
      onSyncViewChange({ center: [center.lat, center.lng], zoom: map.getZoom() });
    };
    map.on("moveend zoomend", publishView);
    return () => {
      map.off("moveend zoomend", publishView);
    };
  }, [onSyncViewChange]);

  useEffect(() => () => {
    if (mapRef.current) {
      mapRef.current.remove();
      mapRef.current = null;
    }
  }, []);

  useEffect(() => {
    const element = mapElementRef.current;
    const map = mapRef.current;
    if (!element || !map) return;
    const currentKey = `${mapData.model}-${mapData.source_date}-${mapData.horizon}-${layer?.id || layerId}`;
    const observer = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (!rect || rect.width < 100 || rect.height < 100) return;
      map.invalidateSize();
      if (settledViewKeyRef.current !== currentKey) {
        fitMapToRegion(map, mapData);
        settledViewKeyRef.current = currentKey;
      }
      overlayRef.current?.redraw();
      setZoom(map.getZoom());
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, [layer?.id, layerId, mapData]);

  function fitRegion() {
    const map = mapRef.current;
    if (!map) return;
    fitMapToRegion(map, mapData);
    overlayRef.current?.redraw();
    setZoom(map.getZoom());
  }

  return (
    <div className="map-viewer">
      <div className="map-meta">
        <div>
          <strong>{layer?.label || layerId}</strong>
          <span>{mapData.source_date} +{mapData.horizon}, valid {mapData.valid_time || "n/a"}</span>
        </div>
        <div className="map-stat">
          min {stats.min.toFixed(2)} / max {stats.max.toFixed(2)} {layer?.unit}
        </div>
      </div>
      <div className="leaflet-map-wrap">
        <div className="leaflet-map" ref={mapElementRef} />
        <div className="map-control-panel">
          <button onClick={fitRegion}>К региону</button>
          <span>Zoom {zoom ?? "n/a"}</span>
          <label><input type="checkbox" checked={showBasemap} onChange={(event) => setShowBasemap(event.target.checked)} /> Карта</label>
          <label><input type="checkbox" checked={showBoundary} onChange={(event) => setShowBoundary(event.target.checked)} /> Контур</label>
          <label><input type="checkbox" checked={showIceEdge} onChange={(event) => setShowIceEdge(event.target.checked)} /> Кромка 15%</label>
        </div>
      </div>
      <div className="legend">
        <span>{layer?.id.includes("delta") ? "-error" : "0"}</span>
        <div className="legend-bar" style={{ background: legendGradient(layer) }} />
        <span>{layer?.id.includes("delta") ? "+error" : layer?.id.includes("disagreement") ? "50" : "100"}</span>
      </div>
    </div>
  );
}
