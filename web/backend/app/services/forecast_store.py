from __future__ import annotations

from collections import defaultdict
from typing import Any

from web.backend.app.services.artifact_store import read_json


def image_manifest() -> list[dict[str, Any]]:
    data = read_json("image_manifest.json")
    return data if isinstance(data, list) else []


def forecast_catalog(model: str | None = None, date: str | None = None) -> dict[str, Any]:
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    horizons_by_key: dict[tuple[str, str], set[int]] = defaultdict(set)
    for item in image_manifest():
        if model and item.get("model") != model:
            continue
        if date and item.get("source_date") != date:
            continue
        key = (str(item.get("model")), str(item.get("source_date")))
        if key not in grouped:
            grouped[key] = {
                "model": key[0],
                "label": item.get("label") or key[0],
                "source_date": key[1],
                "kind": item.get("kind"),
                "layers": item.get("map_layers", []),
            }
        if item.get("horizon") is not None:
            horizons_by_key[key].add(int(item["horizon"]))
    rows = []
    for key, row in grouped.items():
        row["horizons"] = sorted(horizons_by_key[key])
        rows.append(row)
    rows.sort(key=lambda row: (str(row["model"]), str(row["source_date"])))
    return {"items": rows}


def forecast_item(model: str, date: str, horizon: int) -> dict[str, Any] | None:
    for item in image_manifest():
        if item.get("model") == model and item.get("source_date") == date and int(item.get("horizon", -1)) == horizon:
            return item
    return None


def forecast_map(model: str, date: str, horizon: int) -> dict[str, Any] | None:
    item = forecast_item(model, date, horizon)
    if not item or not item.get("map_path"):
        return None
    rel = str(item["map_path"]).replace("../data/", "", 1)
    return read_json(rel)

