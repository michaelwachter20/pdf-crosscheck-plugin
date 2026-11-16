"""OpenDataLoader PDF: a Java reader built on veraPDF's PDF parser (a family of its own), with its own layout
analysis and reading order. Its local mode only: its "hybrid" mode would hand pages to Docling, which isn't it.

Its JSON gives elements (headings, paragraphs, list items, table cells), each with its text and box. A paragraph's box
covers all its lines, so its words get no box of their own: they're compared in OpenDataLoader's reading order,
which already follows columns (align.py lets a reader without positions agree in its own order).

It runs on the Java runtime in the plug-in's tools folder.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from .. import programs
from ..model import PageReading, Word


def _java_on_path() -> bool:
    java = programs.find("java")
    if not java:
        return False
    os.environ["JAVA_HOME"] = str(java.parent.parent)
    if str(java.parent) not in os.environ.get("PATH", ""):
        os.environ["PATH"] = str(java.parent) + os.pathsep + os.environ.get("PATH", "")
    return True


def available_opendataloader() -> tuple[bool, str]:
    import importlib.metadata

    import opendataloader_pdf  # noqa: F401

    if not _java_on_path():
        return False, "OpenDataLoader needs Java, which isn't in the tools folder"
    return True, importlib.metadata.version("opendataloader-pdf")


def _texts(node, found: list[tuple[int, str]]) -> None:
    """Every element's text with its page, in the order OpenDataLoader gives them (its reading order)."""
    if isinstance(node, dict):
        page = node.get("page number") or node.get("page_number") or node.get("page")
        content = node.get("content")
        if isinstance(content, str) and content.strip() and page:
            found.append((int(page), content))
        for key, value in node.items():
            if key != "content":
                _texts(value, found)
    elif isinstance(node, list):
        for item in node:
            _texts(item, found)


def read_opendataloader(pdf: Path, pages: list[int], work: Path, infos) -> list[PageReading]:
    import opendataloader_pdf

    _java_on_path()
    sizes = {i.page: (i.width, i.height) for i in infos}
    with tempfile.TemporaryDirectory(dir=work) as scratch:
        opendataloader_pdf.convert(input_path=[str(pdf)], output_dir=scratch, format="json", quiet=True)
        produced = sorted(Path(scratch).rglob("*.json"))
        if not produced:
            raise RuntimeError("OpenDataLoader wrote no JSON")
        data = json.loads(produced[0].read_text(encoding="utf-8"))
    texts: list[tuple[int, str]] = []
    _texts(data, texts)
    by_page: dict[int, list[Word]] = {}
    for line_no, (page, text) in enumerate(texts, start=1):
        by_page.setdefault(page, []).extend(Word(w, line=line_no) for w in text.split())
    return [PageReading(n, *sizes[n], by_page.get(n, [])) for n in pages]
