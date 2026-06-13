from __future__ import annotations

import csv
import re
from datetime import date, datetime, timedelta
from pathlib import Path

import xarray as xr


ROOT = Path(".")
START = date(2022, 5, 1)
END = date(2026, 4, 25)
SWITCH = date(2023, 4, 25)
PATTERN = re.compile(r"ice_conc_nh_polstere-100_amsr2_(\d{8})1200\.nc$")


def daterange(start: date, end: date):
    current = start
    while current <= end:
        yield current
        current += timedelta(days=1)


def expected_product(day: date) -> str:
    return "OSI-408-a" if day >= SWITCH else "OSI-408"


def expected_dir(day: date) -> Path:
    name = "osi_408a" if expected_product(day) == "OSI-408-a" else "osi_408"
    return ROOT / "data" / "raw" / "osi_saf" / name


def expected_path(day: date) -> Path:
    return expected_dir(day) / f"ice_conc_nh_polstere-100_amsr2_{day:%Y%m%d}1200.nc"


def collect_files() -> dict[date, Path]:
    found: dict[date, Path] = {}
    for directory in [
        ROOT / "data" / "raw" / "osi_saf" / "osi_408",
        ROOT / "data" / "raw" / "osi_saf" / "osi_408a",
    ]:
        for path in directory.glob("*.nc"):
            match = PATTERN.match(path.name)
            if not match:
                continue
            day = datetime.strptime(match.group(1), "%Y%m%d").date()
            found[day] = path
    return found


def write_missing_dates(missing: list[date], wrong_product: list[tuple[date, Path]]) -> None:
    path = ROOT / "data" / "reports" / "missing_dates.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["date", "source", "product_id", "variable", "issue_type", "notes"])
        for day in missing:
            writer.writerow([day.isoformat(), "OSI SAF", expected_product(day), "SIC", "missing", ""])
        for day, actual_path in wrong_product:
            writer.writerow(
                [
                    day.isoformat(),
                    "OSI SAF",
                    expected_product(day),
                    "SIC",
                    "wrong_product_directory",
                    str(actual_path),
                ]
            )


def sample_metadata(paths: list[Path]) -> list[str]:
    lines: list[str] = []
    for path in paths:
        ds = xr.open_dataset(path)
        ice = ds["ice_conc"]
        lines.append(
            f"- `{path.name}`: dims={dict(ds.sizes)}, ice_conc_dtype={ice.dtype}, "
            f"units={ice.attrs.get('units')}, title={ds.attrs.get('title')}"
        )
        ds.close()
    return lines


def write_summary(found: dict[date, Path], missing: list[date], wrong_product: list[tuple[date, Path]]) -> None:
    report = ROOT / "data" / "reports" / "dataset_qc_summary.md"
    expected_days = list(daterange(START, END))
    files = list(found.values())
    osi408 = list((ROOT / "data" / "raw" / "osi_saf" / "osi_408").glob("*.nc"))
    osi408a = list((ROOT / "data" / "raw" / "osi_saf" / "osi_408a").glob("*.nc"))
    total_bytes = sum(p.stat().st_size for p in files)
    samples = [
        expected_path(START),
        expected_path(date(2023, 4, 24)),
        expected_path(SWITCH),
        expected_path(date(2024, 5, 1)),
        expected_path(END),
    ]
    sample_lines = sample_metadata([p for p in samples if p.exists()])
    status = "готова" if not missing and not wrong_product else "не готова"
    report.write_text(
        "\n".join(
            [
                "# OSI SAF SIC Download QC Summary",
                "",
                "## Период и регион",
                "",
                "- Period: `2022-05-01 - 2026-04-25`",
                "- Region planned for processing: `lat 70N-80N, lon 30E-75E`",
                "- Source: OSI SAF AMSR2 Northern Hemisphere SIC",
                "",
                "## Покрытие дат",
                "",
                f"- Expected dates: `{len(expected_days)}`",
                f"- Found dates: `{len(found)}`",
                f"- Missing dates: `{len(missing)}`",
                f"- Wrong product directory dates: `{len(wrong_product)}`",
                "",
                "## Файлы",
                "",
                f"- `OSI-408` files: `{len(osi408)}`",
                f"- `OSI-408-a` files: `{len(osi408a)}`",
                f"- Total files: `{len(files)}`",
                f"- Total size: `{total_bytes / (1024 ** 3):.2f} GiB`",
                "",
                "## Проверка sample-файлов",
                "",
                *sample_lines,
                "",
                "## Проверка перехода OSI-408 -> OSI-408-a",
                "",
                "- Switch date: `2023-04-25`",
                "- `2023-04-24` находится в `OSI-408`.",
                "- `2023-04-25` находится в `OSI-408-a`.",
                "- Статистический тест по региональному mean SIC еще не выполнен; он требует регионального subset после обработки координат.",
                "",
                "## Итог",
                "",
                f"- OSI SAF SIC часть датасета: `{status}` к следующему этапу.",
                "- ERA5 часть пока не загружена: отсутствует `%USERPROFILE%\\.cdsapirc`.",
                "",
            ]
        ),
        encoding="utf-8",
    )


def main() -> int:
    found = collect_files()
    missing: list[date] = []
    wrong_product: list[tuple[date, Path]] = []
    for day in daterange(START, END):
        actual = found.get(day)
        if actual is None:
            missing.append(day)
            continue
        if actual.parent != expected_dir(day):
            wrong_product.append((day, actual))

    write_missing_dates(missing, wrong_product)
    write_summary(found, missing, wrong_product)
    print(f"expected=1456 found={len(found)} missing={len(missing)} wrong_product={len(wrong_product)}")
    return 1 if missing or wrong_product else 0


if __name__ == "__main__":
    raise SystemExit(main())
