from __future__ import annotations

import csv
import json
import logging
import re
import time
from pathlib import Path
from typing import Any

import pdfplumber
import pymupdf


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "data" / "processed" / "table_benchmark"

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def normalize_cell(value: Any) -> str:
    """Normalize whitespace and remove invisible PDF characters."""
    if value is None:
        return ""
    text = str(value)
    text = text.replace("\u00a0", " ")
    text = text.replace("\u200b", "")
    text = text.replace("\ufeff", "")
    text = text.replace("\u00ad", "")
    return " ".join(text.split()).strip()


def table_stats(rows: list[list[Any]] | None) -> dict:
    rows = rows or []
    normalized = [
        [normalize_cell(cell) for cell in (row or [])]
        for row in rows
    ]
    nonempty_rows = [row for row in normalized if any(row)]
    return {
        "row_count": len(nonempty_rows),
        "max_columns": max((len(row) for row in nonempty_rows), default=0),
        "nonempty_cells": sum(bool(cell) for row in normalized for cell in row),
        "rows": normalized,
    }


def run_pymupdf(pdf_path: Path) -> list[dict]:
    """Try PyMuPDF strategies in order; keep the first strategy finding tables per page."""
    results = []
    strategies = ("lines", "lines_strict", "text")

    with pymupdf.open(pdf_path) as document:
        for page_index, page in enumerate(document):
            page_number = page_index + 1
            found = []
            strategy_used = None
            errors = []

            for strategy in strategies:
                try:
                    finder = page.find_tables(strategy=strategy)
                    candidates = list(finder.tables)
                    if candidates:
                        found = candidates
                        strategy_used = strategy
                        break
                except Exception as exc:
                    errors.append(f"{strategy}: {exc}")

            for table_index, table in enumerate(found, start=1):
                try:
                    stats = table_stats(table.extract() or [])
                    results.append({
                        "pdf": pdf_path.name,
                        "page": page_number,
                        "method": "pymupdf",
                        "table_index": table_index,
                        "strategy": strategy_used,
                        "bbox": list(table.bbox) if table.bbox else None,
                        **stats,
                        "error": None,
                    })
                except Exception as exc:
                    results.append({
                        "pdf": pdf_path.name,
                        "page": page_number,
                        "method": "pymupdf",
                        "table_index": table_index,
                        "strategy": strategy_used,
                        "bbox": None,
                        "error": str(exc),
                    })

            if not found and errors:
                logger.warning(
                    "PyMuPDF table detection errors in %s, page %s: %s",
                    pdf_path.name, page_number, " | ".join(errors)
                )

    return results


def run_pdfplumber(pdf_path: Path) -> list[dict]:
    results = []
    with pdfplumber.open(pdf_path) as document:
        # Kept as in the existing benchmark so this method's behavior remains unchanged.
        for page_index, page in enumerate(document):
            page_number = page_index + 1
            try:
                tables = page.extract_tables() or []
                for table_index, rows in enumerate(tables, start=1):
                    stats = table_stats(rows)
                    results.append({
                        "pdf": pdf_path.name,
                        "page": page_number,
                        "method": "pdfplumber",
                        "table_index": table_index,
                        "strategy": "default",
                        "bbox": None,
                        **stats,
                        "error": None,
                    })
            except Exception as exc:
                results.append({
                    "pdf": pdf_path.name,
                    "page": page_number,
                    "method": "pdfplumber",
                    "table_index": None,
                    "error": str(exc),
                })
    return results


def run_unstructured(pdf_path: Path) -> list[dict]:
    """Optional benchmark. Install unstructured[pdf] separately if required."""
    try:
        from unstructured.partition.pdf import partition_pdf
    except ImportError:
        return [{
            "pdf": pdf_path.name,
            "page": None,
            "method": "unstructured",
            "table_index": None,
            "error": "Not installed. Install unstructured[pdf] in this virtual environment.",
        }]

    results = []
    try:
        elements = partition_pdf(filename=str(pdf_path), strategy="fast")
        per_page_index: dict[int, int] = {}

        for element in elements:
            if getattr(element, "category", "") != "Table":
                continue
            metadata = getattr(element, "metadata", None)
            page_number = int(getattr(metadata, "page_number", None) or 0)
            per_page_index[page_number] = per_page_index.get(page_number, 0) + 1

            results.append({
                "pdf": pdf_path.name,
                "page": page_number,
                "method": "unstructured",
                "table_index": per_page_index[page_number],
                "strategy": "fast",
                "bbox": None,
                "row_count": None,
                "max_columns": None,
                "nonempty_cells": None,
                "rows": None,
                "table_text": str(element),
                "table_html": getattr(metadata, "text_as_html", None),
                "error": None,
            })
    except Exception as exc:
        results.append({
            "pdf": pdf_path.name,
            "page": None,
            "method": "unstructured",
            "table_index": None,
            "error": str(exc),
        })
    return results


def add_missing_fields(record: dict) -> dict:
    defaults = {
        "pdf": None,
        "page": None,
        "method": None,
        "table_index": None,
        "strategy": None,
        "bbox": None,
        "row_count": None,
        "max_columns": None,
        "nonempty_cells": None,
        "rows": None,
        "table_text": None,
        "table_html": None,
        "error": None,
    }
    return {**defaults, **record}


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not RAW_DIR.exists():
        raise FileNotFoundError(f"PDF folder not found: {RAW_DIR}")

    pdf_files = sorted(
        path for path in RAW_DIR.iterdir()
        if path.is_file() and path.suffix.lower() == ".pdf"
    )
    if not pdf_files:
        raise FileNotFoundError(f"No PDFs found in {RAW_DIR}")

    all_results = []
    timings = []

    methods = (
        ("pymupdf", run_pymupdf),
        ("pdfplumber", run_pdfplumber),
        ("unstructured", run_unstructured),
    )

    for pdf_path in pdf_files:
        logger.info("Benchmarking %s", pdf_path.name)

        for method_name, method in methods:
            started = time.perf_counter()
            try:
                records = method(pdf_path)
                error = None
            except Exception as exc:
                records = [{
                    "pdf": pdf_path.name,
                    "page": None,
                    "method": method_name,
                    "table_index": None,
                    "error": str(exc),
                }]
                error = str(exc)

            elapsed = time.perf_counter() - started
            all_results.extend(add_missing_fields(record) for record in records)
            timings.append({
                "pdf": pdf_path.name,
                "method": method_name,
                "seconds": round(elapsed, 3),
                "error": error,
            })
            logger.info("%s: %.2f seconds, %s records", method_name, elapsed, len(records))

    json_path = OUTPUT_DIR / "table_details.json"
    json_path.write_text(
        json.dumps(all_results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    timing_path = OUTPUT_DIR / "timings.json"
    timing_path.write_text(
        json.dumps(timings, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    csv_path = OUTPUT_DIR / "table_summary.csv"
    fields = [
        "pdf", "page", "method", "table_index", "strategy",
        "row_count", "max_columns", "nonempty_cells", "error",
    ]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in all_results:
            writer.writerow({field: record.get(field) for field in fields})

    summary = {}
    for method in ("pymupdf", "pdfplumber", "unstructured"):
        method_records = [item for item in all_results if item.get("method") == method]
        table_records = [
            item for item in method_records
            if item.get("table_index") is not None and not item.get("error")
        ]
        summary[method] = {
            "table_records": len(table_records),
            "pages_with_detected_tables": len({
                (item.get("pdf"), item.get("page")) for item in table_records
            }),
            "errors_or_unavailable": [
                {
                    "pdf": item.get("pdf"),
                    "page": item.get("page"),
                    "error": item.get("error"),
                }
                for item in method_records if item.get("error")
            ],
        }

    summary_path = OUTPUT_DIR / "summary.json"
    summary_path.write_text(
        json.dumps({
            "pdf_count": len(pdf_files),
            "pdfs": [path.name for path in pdf_files],
            "results": summary,
            "warning": (
                "Detection counts and row/cell counts are not accuracy scores. "
                "Inspect table_details.json and compare selected pages with the original PDF."
            ),
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nBenchmark completed.")
    print(f"PDFs tested: {len(pdf_files)}")
    print(f"Output folder: {OUTPUT_DIR}")
    print(f"Details: {json_path}")
    print(f"Summary: {summary_path}")
    print(f"CSV: {csv_path}")
    print(f"Timings: {timing_path}")
    print("\nDetection summary:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
