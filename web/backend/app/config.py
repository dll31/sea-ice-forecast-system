from __future__ import annotations

import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
WEB_DATA = Path(os.environ.get("SIC_WEB_DATA", ROOT / "web" / "data"))
LEGACY_SITE_DATA = Path(os.environ.get("SIC_LEGACY_SITE_DATA", ROOT / "site" / "data"))
LOG_DIR = Path(os.environ.get("SIC_LOG_DIR", ROOT / "logs"))
JOB_DIR = LOG_DIR / "jobs"
REFRESH_TOKEN = os.environ.get("SIC_REFRESH_TOKEN", "")

APP_VERSION = "0.1.0"
