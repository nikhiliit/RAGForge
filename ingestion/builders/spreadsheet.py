"""Row-chunked markdown-table documents for CSV/TSV/XLSX files."""

import csv
from pathlib import Path

from ingestion.builders.common import DocumentKind, create_document
from ingestion.storage.artifacts import store_text_artifact

TABLE_KIND = DocumentKind("spreadsheet_table", "table", "spreadsheet_sheet", "table_markdown")


def spreadsheet_documents(path, metadata, rows_per_chunk=50):
    if rows_per_chunk <= 0:
        raise ValueError("rows_per_chunk must be greater than zero")
    path = Path(path)
    sheets = []
    if path.suffix.lower() in {".csv", ".tsv"}:
        dialect = "excel-tab" if path.suffix.lower() == ".tsv" else "excel"
        with path.open(newline="", encoding="utf-8-sig", errors="replace") as handle:
            sheets.append((path.stem, list(csv.reader(handle, dialect=dialect))))
    else:
        from openpyxl import load_workbook

        workbook = load_workbook(path, read_only=True, data_only=True)
        sheets = [
            (sheet.title, list(sheet.iter_rows(values_only=True))) for sheet in workbook.worksheets
        ]

    documents = []
    for sheet_name, rows in sheets:
        rows = [["" if value is None else str(value) for value in row] for row in rows]
        rows = [row for row in rows if any(row)]
        if not rows:
            continue
        headers = rows[0]
        for start in range(1, len(rows), rows_per_chunk):
            chunk = rows[start : start + rows_per_chunk]
            table = [
                "| " + " | ".join(headers) + " |",
                "| " + " | ".join(["---"] * len(headers)) + " |",
            ]
            table += ["| " + " | ".join(row[: len(headers)]) + " |" for row in chunk]
            table_markdown = "\n".join(table)
            artifact = store_text_artifact(
                table_markdown, metadata["source_id"], "spreadsheet_table", ".md", "text/markdown"
            )
            documents.append(
                create_document(
                    f"# Workbook: {path.name}\n## Sheet: {sheet_name}\n" + table_markdown,
                    TABLE_KIND,
                    {
                        **metadata,
                        "sheet_name": sheet_name,
                        "row_start": start + 1,
                        "row_end": start + len(chunk),
                        **artifact,
                    },
                )
            )
    return documents
