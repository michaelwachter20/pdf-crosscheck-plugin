"""The table finders: they find tables, they don't vote on words. Their grids are compared with each other and with
pdfplumber's and PyMuPDF's (compose.py): a table one finder sees and the others don't, or one they cut into a
different number of rows and columns, is named in the review.

- **Camelot** (lattice: ruled tables, from the lines drawn on the page) on text pages.
- **Tabula** (Java, Apache PDFBox: its own PDF reader) on text pages.
- **img2table** on scans: finds a table's ruling in the page picture (OpenCV) and its cells, so a scanned table comes
  out as a table, its words still voted on by every OCR engine.

Boxes are top-left PDF points, as everywhere (Camelot's bottom-left points and img2table's pixels are converted).
"""

from __future__ import annotations

import os
from pathlib import Path

from .. import programs
from ..model import LASTING, PageReading, TableGrid
from . import render


def _sizes(infos) -> dict:
    return {i.page: (i.width, i.height) for i in infos}


def _kinds(infos) -> dict:
    return {i.page: i.kind for i in infos}


def _java_on_path() -> bool:
    java = programs.find("java")
    if not java:
        return False
    os.environ["JAVA_HOME"] = str(java.parent.parent)
    if str(java.parent) not in os.environ.get("PATH", ""):
        os.environ["PATH"] = str(java.parent) + os.pathsep + os.environ.get("PATH", "")
    return True


def _box(x0, top, x1, bottom):
    return round(float(x0), 2), round(float(top), 2), round(float(x1), 2), round(float(bottom), 2)


# --- Camelot ---------------------------------------------------------------------------------------------------------

def available_camelot() -> tuple[bool, str]:
    import camelot

    return True, camelot.__version__


def read_camelot(pdf: Path, pages: list[int], work: Path, infos) -> list[PageReading]:
    """Camelot's ruled tables, found in a picture of each page (engine="raster"). Camelot 2's own choice, "combined",
    adds the PDF's drawn lines to the picture's, but in the sheet's frame: on a page that's the crop box of a larger
    sheet every line came twice, a few points apart, and a 4 x 4 table came out 9 x 9; it also took a plat for a
    27 x 20 table that the picture alone doesn't."""
    import camelot

    sizes, kinds = _sizes(infos), _kinds(infos)
    wanted = [n for n in pages if kinds.get(n) != "scan"]
    found = {n: PageReading(n, *sizes[n]) for n in pages}
    scales = _sheet_scales(pdf, wanted)
    if wanted:
        for table in camelot.read_pdf(str(pdf), pages=",".join(map(str, wanted)), flavor="lattice", engine="raster"):
            number = int(table.page)
            height = sizes[number][1]
            sx, sy = scales.get(number, (1.0, 1.0))
            rows = [[_box(c.x1 * sx, height - c.y2 * sy, c.x2 * sx, height - c.y1 * sy) for c in row]
                    for row in table.cells]
            xs = [b for row in rows for b in row]
            box = _box(min(b[0] for b in xs), min(b[1] for b in xs), max(b[2] for b in xs), max(b[3] for b in xs))
            texts = [[str(v) for v in row] for row in table.df.values.tolist()]
            found[number].tables.append(TableGrid(box, rows, texts))
    return [found[n] for n in pages]


def _sheet_scales(pdf: Path, pages: list[int]) -> dict[int, tuple[float, float]]:
    """For each page with a crop box smaller than its sheet: (crop width / sheet width, crop height / sheet height).
    Camelot finds a table's lines in a picture of the page, which shows the crop box only, but turns the picture's
    pixels into points with the whole sheet's size: its boxes come out in the crop box's frame, stretched by the
    sheet's size over the crop box's (a 612-point page on a 692-point sheet: every x 13% too large). These factors
    undo that."""
    from pypdf import PdfReader

    scales = {}
    reader = PdfReader(str(pdf))
    for number in pages:
        page = reader.pages[number - 1]
        media, crop = page.mediabox, page.cropbox
        mw, mh = float(media.width), float(media.height)
        cw, ch = float(crop.width), float(crop.height)
        if mw and mh and (abs(cw - mw) > 0.5 or abs(ch - mh) > 0.5):
            scales[number] = (cw / mw, ch / mh)
    return scales


# --- Tabula ----------------------------------------------------------------------------------------------------------

def available_tabula() -> tuple[bool, str]:
    import tabula

    if not _java_on_path():
        return False, "Tabula needs Java, which isn't in the tools folder"
    return True, tabula.__version__


# tabula-py reads tabula-java's answer as UTF-8 and asks for it with -Dfile.encoding, but since Java 18 the console
# output follows stdout.encoding, the Windows code page (cp1252) when piped: a soft hyphen in a cell ("MH­3")
# came back as the byte 0xAD and the whole page's tables were lost to a UnicodeDecodeError.
TABULA_JAVA = ["-Dstdout.encoding=UTF-8", "-Dsun.stdout.encoding=UTF-8"]


def _java_failure(error) -> str:
    """The line of a failed Tabula run's Java output that says what went wrong (its exception), or its exit code.

    >>> class Failed: returncode, stderr = 1, b'Exception in thread "main" java.lang.IllegalArgumentException: lines must be orthogonal\\n\\tat technology.tabula.Ruling'
    >>> _java_failure(Failed())
    'java.lang.IllegalArgumentException: lines must be orthogonal'
    """
    said = getattr(error, "stderr", b"") or b""
    said = said.decode("utf-8", "replace") if isinstance(said, bytes) else str(said)
    for line in said.splitlines():
        if "Exception" in line:
            return line.split('"main"', 1)[-1].strip()[:200]
    return f"Tabula stopped with exit code {getattr(error, 'returncode', '?')}"


def read_tabula(pdf: Path, pages: list[int], work: Path, infos) -> list[PageReading]:
    """Tabula's ruled tables (lattice), a page at a time. A page Tabula itself fails on (its Java stops: "lines must be
    orthogonal" on a page with a slanted ruling) is noted and left, and the other pages are still read: one such page
    used to lose Tabula's reading of the whole book."""
    import subprocess

    import tabula

    _java_on_path()
    sizes, kinds = _sizes(infos), _kinds(infos)
    found = {n: PageReading(n, *sizes[n]) for n in pages}
    for number in [n for n in pages if kinds.get(n) != "scan"]:
        try:
            tables = tabula.read_pdf(str(pdf), pages=number, lattice=True, output_format="json", silent=True,
                                     java_options=list(TABULA_JAVA)) or []
        except subprocess.CalledProcessError as error:
            found[number].note = LASTING + _java_failure(error)
            continue
        for table in tables:
            rows, texts = [], []
            for row in table.get("data", []):
                cells = [c for c in row if c.get("width", 0) > 0 and c.get("height", 0) > 0]
                if not cells:
                    continue
                rows.append([_box(c["left"], c["top"], c["left"] + c["width"], c["top"] + c["height"]) for c in cells])
                texts.append([c.get("text", "") for c in cells])
            # On a page turned 270 degrees Tabula puts its tables off the page (measured): no use to anyone there.
            if rows and table["left"] + table["width"] > 0 and table["top"] + table["height"] > 0:
                box = _box(table["left"], table["top"], table["left"] + table["width"], table["top"] + table["height"])
                found[number].tables.append(TableGrid(box, rows, texts))
    return [found[n] for n in pages]


# --- img2table (scans) -----------------------------------------------------------------------------------------------

def available_img2table() -> tuple[bool, str]:
    import importlib.metadata

    import img2table  # noqa: F401

    return True, importlib.metadata.version("img2table")


def read_img2table(pdf: Path, pages: list[int], work: Path, infos) -> list[PageReading]:
    """img2table on each scanned page's picture: ruled tables and their cells. No OCR here: the words in the cells
    are voted on by the OCR engines, and land in the cells by where they are."""
    from img2table.document import Image as TableImage

    sizes, kinds = _sizes(infos), _kinds(infos)
    found = {n: PageReading(n, *sizes[n]) for n in pages}
    for number in [n for n in pages if kinds.get(n) == "scan"]:
        image = TableImage(src=str(render.page_image(pdf, number, work)))
        for table in image.extract_tables(ocr=None, implicit_rows=False, borderless_tables=False):
            rows = []
            for row in table.content.values():
                rows.append([_box(*(render.to_points(v) for v in (c.bbox.x1, c.bbox.y1, c.bbox.x2, c.bbox.y2)))
                             for c in row])
            b = table.bbox
            box = _box(*(render.to_points(v) for v in (b.x1, b.y1, b.x2, b.y2)))
            found[number].tables.append(TableGrid(box, _merge_repeats(rows)))
    return [found[n] for n in pages]


def _merge_repeats(rows: list[list]) -> list[list]:
    """img2table repeats a merged cell's box in every column it spans; the grid keeps it once (None after it), as
    pdfplumber's does."""
    out = []
    for row in rows:
        kept, last = [], None
        for box in row:
            kept.append(None if box == last else box)
            last = box
        out.append(kept)
    return out
