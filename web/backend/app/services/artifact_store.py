from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from web.backend.app.config import LEGACY_SITE_DATA, WEB_DATA


class ArtifactNotFound(FileNotFoundError):
    pass


def resolve_data_file(relative_path: str | Path) -> Path:
    relative = Path(relative_path)
    for root in [WEB_DATA, LEGACY_SITE_DATA]:
        path = root / relative
        if path.exists():
            return path
    raise ArtifactNotFound(f"artifact not found: {relative}")


def read_json(relative_path: str | Path) -> Any:
    path = resolve_data_file(relative_path)
    return json.loads(path.read_text(encoding="utf-8"))


def data_source_root(relative_path: str | Path) -> str:
    path = resolve_data_file(relative_path)
    try:
        return str(path.parent.relative_to(WEB_DATA))
    except ValueError:
        return f"legacy:{path.parent}"

