"""More text-layer readers, each from a different family: pypdf (pure Python, its own parser), PyMuPDF (MuPDF, which
also finds tables) and Poppler's pdftotext (the xpdf line, with every word's box).
"""

from __future__ import annotations

import html
import re
import tempfile
from pathlib import Path

from .. import programs
from ..model import PageReading, TableGrid, Word


def _box(x0, top, x1, bottom):
    return round(float(x0), 2), round(float(top), 2), round(float(x1), 2), round(float(bottom), 2)


def _sizes(infos) -> dict:
    return {i.page: (i.width, i.height) for i in infos}


# --- pypdf -----------------------------------------------------------------------------------------------------------

def available_pypdf() -> tuple[bool, str]:
    import pypdf

    return True, pypdf.__version__


def read_pypdf(pdf: Path, pages: list[int], work: Path, infos) -> list[PageReading]:
    """pypdf's text, line by line (it gives no word positions, so its words are compared in its own order)."""
    from pypdf import PdfReader

    reader = PdfReader(str(pdf))
    sizes = _sizes(infos)
    found = []
    for number in pages:
        text = reader.pages[number - 1].extract_text() or ""
        words = [Word(part, line=n) for n, line in enumerate(text.splitlines(), start=1) for part in line.split()]
        found.append(PageReading(number, *sizes[number], words))
    return found


# --- PyMuPDF ---------------------------------------------------------------------------------------------------------

def available_pymupdf() -> tuple[bool, str]:
    import pymupdf

    return True, pymupdf.VersionBind


def read_pymupdf(pdf: Path, pages: list[int], work: Path, infos) -> list[PageReading]:
    """MuPDF's words with their boxes, each given the size and boldness of the text span it sits in; and MuPDF's own
    table finder. MuPDF places words on the page before it's turned (/Rotate); its rotation_matrix puts them where
    they're seen."""
    import pymupdf

    found = []
    doc = pymupdf.open(str(pdf))
    try:
        for number in pages:
            page = doc[number - 1]
            turned = page.rotation_matrix

            def shown(box):
                return _box(*(pymupdf.Rect(box) * turned))

            spans = [(s["bbox"], s["size"], bool(s["flags"] & 16))
                     for block in page.get_text("dict")["blocks"] for line in block.get("lines", [])
                     for s in line["spans"]]
            words = []
            for x0, y0, x1, y1, text, _block, _line, _no in page.get_text("words"):
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                span = next((s for s in spans if s[0][0] <= cx <= s[0][2] and s[0][1] <= cy <= s[0][3]), None)
                words.append(Word(text, shown((x0, y0, x1, y1)), size=round(span[1], 2) if span else None,
                                  bold=span[2] if span else False))
            tables = []
            try:
                for table in page.find_tables().tables:
                    rows = [[_box(*c) if c else None for c in row.cells] for row in table.rows]
                    texts = [[c or "" for c in row] for row in table.extract()]
                    tables.append(TableGrid(_box(*table.bbox), rows, texts))
            except Exception:  # noqa: BLE001 - a table finder failing leaves the words read
                pass
            found.append(PageReading(number, float(page.rect.width), float(page.rect.height), words, tables))
    finally:
        doc.close()
    return found


# --- Poppler ---------------------------------------------------------------------------------------------------------

def available_poppler() -> tuple[bool, str]:
    exe = programs.find("pdftotext")
    if not exe:
        return False, "Poppler isn't in the tools folder"
    import subprocess

    done = subprocess.run([str(exe), "-v"], capture_output=True, text=True, creationflags=programs.NO_WINDOW,
                          timeout=30)
    first = (done.stderr or done.stdout).strip().splitlines()
    return True, first[0].split()[-1] if first else "installed"


_PAGE = re.compile(r'<page width="([\d.]+)" height="([\d.]+)">(.*?)</page>', re.S)
_WORD = re.compile(r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">(.*?)</word>', re.S)


def parse_bbox_layout(text: str, first: int) -> dict[int, tuple[float, float, list[Word]]]:
    """pdftotext -bbox-layout's XHTML: {page: (width, height, words)}, pages numbered from `first`.

    >>> doc = '<page width="612.0" height="792.0"><word xMin="72.0" yMin="60.1" xMax="98.5" yMax="80.0">RFI &amp; CO</word></page>'
    >>> parse_bbox_layout(doc, 3)[3][2][0].text
    'RFI & CO'
    """
    pages = {}
    for n, match in enumerate(_PAGE.finditer(text)):
        words = [Word(html.unescape(w[4]).strip(), _box(*w[:4])) for w in _WORD.findall(match.group(3))
                 if w[4].strip()]
        pages[first + n] = (float(match.group(1)), float(match.group(2)), words)
    return pages


def read_poppler(pdf: Path, pages: list[int], work: Path, infos) -> list[PageReading]:
    exe = programs.find("pdftotext")
    with tempfile.TemporaryDirectory(dir=work) as scratch:
        out = Path(scratch) / "layout.html"
        programs.run(exe, ["-bbox-layout", "-enc", "UTF-8", "-f", str(min(pages)), "-l", str(max(pages)), str(pdf),
                           str(out)], timeout=120 + 2 * len(pages))
        read = parse_bbox_layout(out.read_text(encoding="utf-8", errors="replace"), min(pages))
    sizes = _sizes(infos)
    return [PageReading(n, *(read[n][:2] if n in read else sizes[n]), read[n][2] if n in read else []) for n in pages]
