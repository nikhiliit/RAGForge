"""Symbol-level (function/class) documents for source code files."""

import ast
import re
from pathlib import Path

from ingestion.builders.common import DocumentKind, create_document

MAX_SYMBOL_CHARS = 6000

CODE_KIND = DocumentKind("code", "code", "code_symbol", "raw_text")


def _split_oversized(text, max_chars):
    """Break overlong text on line boundaries so no single chunk risks
    exceeding the embedding model's token limit. A single line longer than
    max_chars on its own (minified/generated code) is hard-cut instead of
    being emitted whole."""
    if len(text) <= max_chars:
        return [text]
    parts, current = [], ""
    for line in text.splitlines(keepends=True):
        while len(line) > max_chars:
            if current:
                parts.append(current)
                current = ""
            parts.append(line[:max_chars])
            line = line[max_chars:]
        if current and len(current) + len(line) > max_chars:
            parts.append(current)
            current = ""
        current += line
    if current:
        parts.append(current)
    return parts


def _code_documents(body, base_metadata):
    parts = _split_oversized(body, MAX_SYMBOL_CHARS)
    documents = []
    for index, part in enumerate(parts):
        metadata = dict(base_metadata)
        if len(parts) > 1:
            metadata["symbol_part"] = index + 1
            metadata["symbol_part_count"] = len(parts)
        documents.append(create_document(part, CODE_KIND, metadata))
    return documents


def code_documents(path, metadata):
    path = Path(path)
    source = path.read_text(encoding="utf-8", errors="replace")
    documents = []
    if path.suffix.lower() == ".py":
        try:
            tree = ast.parse(source, filename=str(path))
        except SyntaxError:
            tree = None
        if tree:
            lines = source.splitlines()
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    body = "\n".join(lines[node.lineno - 1 : node.end_lineno])
                    documents.extend(
                        _code_documents(
                            body,
                            {
                                **metadata,
                                "symbol": node.name,
                                "symbol_type": type(node).__name__,
                                "line_start": node.lineno,
                                "line_end": node.end_lineno,
                            },
                        )
                    )
    if not documents:
        matches = list(re.finditer(r"(?m)^(?:class|function|def|fn|func)\s+([A-Za-z_]\w*)", source))
        for index, match in enumerate(matches):
            end = matches[index + 1].start() if index + 1 < len(matches) else len(source)
            documents.extend(
                _code_documents(
                    source[match.start() : end],
                    {
                        **metadata,
                        "symbol": match.group(1),
                        "line_start": source[: match.start()].count("\n") + 1,
                    },
                )
            )
    if not documents:
        documents.extend(_code_documents(source, {**metadata, "symbol": path.name}))
    return documents
