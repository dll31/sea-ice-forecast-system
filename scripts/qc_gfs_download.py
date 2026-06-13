from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path


ROOT = Path(".")
INVENTORY = ROOT / "data" / "reports" / "gfs_download_inventory.csv"
QC_INVENTORY = ROOT / "data" / "reports" / "gfs_qc_inventory.csv"
QC_SUMMARY = ROOT / "data" / "reports" / "gfs_qc_summary.md"
EXPECTED_LEADS = ("f024", "f048", "f072", "f096", "f120", "f144", "f168")


def read_inventory(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def file_head(path: Path, n: int = 512) -> bytes:
    with path.open("rb") as f:
        return f.read(n)


def looks_like_html(head: bytes) -> bool:
    stripped = head.lstrip().lower()
    return stripped.startswith(b"<!doctype html") or stripped.startswith(b"<html") or b"<title>" in stripped


def expected_valid_date(source_date: str, forecast_hour: str) -> str:
    src = datetime.strptime(source_date, "%Y-%m-%d").date()
    hours = int(forecast_hour[1:])
    return (src + timedelta(days=hours // 24)).isoformat()


def check_row(row: dict[str, str]) -> dict[str, str]:
    path = Path(row["path"])
    issues = []
    if row.get("status") not in {"downloaded", "exists"}:
        issues.append(f"bad_status:{row.get('status')}")
    if not path.exists():
        issues.append("missing_file")
        size = 0
        head = b""
    else:
        size = path.stat().st_size
        if size <= 0:
            issues.append("empty_file")
        head = file_head(path) if size > 0 else b""
        if head and not head.startswith(b"GRIB"):
            issues.append("missing_grib_signature")
        if head and looks_like_html(head):
            issues.append("html_response")

    if row.get("valid_date") != expected_valid_date(row["source_date"], row["forecast_hour"]):
        issues.append("unexpected_valid_date")
    if row.get("forecast_hour") not in EXPECTED_LEADS:
        issues.append("unexpected_lead")

    return {
        "source_date": row["source_date"],
        "cycle": row["cycle"],
        "forecast_hour": row["forecast_hour"],
        "valid_date": row["valid_date"],
        "path": row["path"],
        "size_bytes": str(size),
        "sha256": row.get("sha256", ""),
        "issues": ";".join(issues),
        "ok": "1" if not issues else "0",
    }


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "source_date",
        "cycle",
        "forecast_hour",
        "valid_date",
        "path",
        "size_bytes",
        "sha256",
        "issues",
        "ok",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(rows: list[dict[str, str]], completeness_issues: list[str]) -> None:
    total = len(rows)
    ok_rows = sum(1 for row in rows if row["ok"] == "1")
    issue_rows = total - ok_rows
    by_date: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in rows:
        by_date[(row["source_date"], row["cycle"])].append(row["forecast_hour"])

    size_values = [int(row["size_bytes"]) for row in rows if row["ok"] == "1"]
    min_size = min(size_values) if size_values else 0
    max_size = max(size_values) if size_values else 0
    total_size = sum(size_values)

    lines = [
        "# GFS Download QC Summary",
        "",
        "## Inventory",
        "",
        f"- Source inventory: `{INVENTORY}`",
        f"- QC inventory: `{QC_INVENTORY}`",
        f"- Rows: `{total}`",
        f"- OK rows: `{ok_rows}`",
        f"- Issue rows: `{issue_rows}`",
        "",
        "## Files",
        "",
        f"- Total OK size bytes: `{total_size}`",
        f"- Min OK file size bytes: `{min_size}`",
        f"- Max OK file size bytes: `{max_size}`",
        "",
        "## Date/Cycle Completeness",
        "",
    ]
    for (source_date, cycle), leads in sorted(by_date.items()):
        unique_leads = sorted(set(leads))
        lines.append(f"- `{source_date}` cycle `{cycle}`: `{len(unique_leads)}/7` leads: `{', '.join(unique_leads)}`")

    lines.extend(["", "## Completeness Issues", ""])
    if completeness_issues:
        lines.extend(f"- {issue}" for issue in completeness_issues)
    else:
        lines.append("- none")

    lines.extend(["", "## Row Issues", ""])
    row_issues = [row for row in rows if row["ok"] != "1"]
    if row_issues:
        for row in row_issues:
            lines.append(f"- `{row['source_date']} {row['cycle']} {row['forecast_hour']}`: {row['issues']}")
    else:
        lines.append("- none")

    lines.extend(
        [
            "",
            "## Result",
            "",
            "- GFS raw download QC: `ready for GRIB reader validation`." if not issue_rows and not completeness_issues else "- GFS raw download QC: `not ready`.",
            "",
            "## Notes",
            "",
            "- This QC validates raw file presence and GRIB2 signatures.",
            "- It does not yet validate decoded variables/levels; that belongs to the GRIB reader validation step.",
            "",
        ]
    )
    QC_SUMMARY.write_text("\n".join(lines), encoding="utf-8")


def completeness_checks(rows: list[dict[str, str]]) -> list[str]:
    issues = []
    grouped: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in rows:
        grouped[(row["source_date"], row["cycle"])].add(row["forecast_hour"])
    for (source_date, cycle), leads in sorted(grouped.items()):
        missing = sorted(set(EXPECTED_LEADS) - leads)
        extra = sorted(leads - set(EXPECTED_LEADS))
        if missing:
            issues.append(f"{source_date} cycle {cycle} missing leads: {', '.join(missing)}")
        if extra:
            issues.append(f"{source_date} cycle {cycle} unexpected leads: {', '.join(extra)}")
    return issues


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, default=INVENTORY)
    args = parser.parse_args()

    raw_rows = read_inventory(args.inventory)
    qc_rows = [check_row(row) for row in raw_rows]
    completeness_issues = completeness_checks(qc_rows)
    write_csv(QC_INVENTORY, qc_rows)
    write_summary(qc_rows, completeness_issues)
    issue_count = sum(1 for row in qc_rows if row["ok"] != "1") + len(completeness_issues)
    print(f"issues={issue_count} summary={QC_SUMMARY}", flush=True)
    return 1 if issue_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
