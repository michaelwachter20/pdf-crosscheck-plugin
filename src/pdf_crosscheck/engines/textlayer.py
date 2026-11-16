"""The text-layer readers that come as Python packages: pdfplumber, pdfminer.six and PDFium (pypdfium2).

Each turns its own idea of characters into words with boxes in top-left PDF points (model.py). pdfplumber also
finds ruled tables, which give a text page its tables (compose.py); its words carry font size and boldness, which
give headings.
"""

from __future__ import annotations

from pathlib import Path

from ..model import PageReading, TableGrid, Word


def _box(x0, top, x1, bottom) -> tuple[float, float, float, float]:
    return round(float(x0), 2), round(float(top), 2), round(float(x1), 2), round(float(bottom), 2)


# --- pdfplumber ------------------------------------------------------------------------------------------------------

def available_pdfplumber() -> tuple[bool, str]:
    import pdfplumber

    return True, pdfplumber.__version__


def read_pdfplumber(pdf: Path, pages: list[int], work: Path, infos) -> list[PageReading]:
    import pdfplumber

    found = []
    with pdfplumber.open(str(pdf)) as doc:
        for number in pages:
            page = doc.pages[number - 1]
            # Words are grouped by spacing alone: grouping by font and size too would split a word set in small
            # capitals or with a big first letter ("C ontinuously"). Size and boldness come from its letters.
            words = []
            for w in page.extract_words(return_chars=True):
                chars = w.get("chars") or []
                sizes = sorted(float(c.get("size", 0)) for c in chars) or [0.0]
                bold = sum("bold" in str(c.get("fontname", "")).lower() for c in chars) > len(chars) / 2
                words.append(Word(w["text"], _box(w["x0"], w["top"], w["x1"], w["bottom"]),
                                  size=round(sizes[len(sizes) // 2], 2), bold=bold))
            tables = []
            for table in page.find_tables():
                rows = [[_box(*cell) if cell else None for cell in row.cells] for row in table.rows]
                texts = [[cell or "" for cell in row] for row in table.extract()]
                tables.append(TableGrid(_box(*table.bbox), rows, texts))
            found.append(PageReading(number, float(page.width), float(page.height), words, tables))
    return found


# --- pdfminer.six ----------------------------------------------------------------------------------------------------

def available_pdfminer() -> tuple[bool, str]:
    import pdfminer

    return True, pdfminer.__version__


def read_pdfminer(pdf: Path, pages: list[int], work: Path, infos) -> list[PageReading]:
    """pdfminer's own layout analysis (LAParams): lines of characters, words split at its spaces."""
    from pdfminer.high_level import extract_pages
    from pdfminer.layout import LAParams, LTChar, LTTextContainer, LTTextLine

    def lines_of(item):
        if isinstance(item, LTTextLine):
            yield item
        elif isinstance(item, LTTextContainer) or hasattr(item, "__iter__"):
            for child in item:
                yield from lines_of(child)

    found = []
    for number, layout in zip(sorted(pages), extract_pages(str(pdf), page_numbers=[p - 1 for p in pages],
                                                           laparams=LAParams())):
        height = float(layout.height)
        words, line_no = [], 0
        for line in lines_of(layout):
            line_no += 1
            current: list = []

            def flush():
                if current:
                    text = "".join(c.get_text() for c in current)
                    x0, x1 = min(c.x0 for c in current), max(c.x1 for c in current)
                    y0, y1 = min(c.y0 for c in current), max(c.y1 for c in current)
                    words.append(Word(text, _box(x0, height - y1, x1, height - y0),
                                      size=round(max(c.size for c in current), 2),
                                      bold="bold" in current[0].fontname.lower(), line=line_no))
                    current.clear()

            for char in line:
                if isinstance(char, LTChar) and not char.get_text().isspace():
                    current.append(char)
                else:
                    flush()
            flush()
        found.append(PageReading(number, float(layout.width), height, words))
    return found


# --- PDFium ----------------------------------------------------------------------------------------------------------

def available_pypdfium2() -> tuple[bool, str]:
    import pypdfium2

    return True, str(getattr(getattr(pypdfium2, "version", None), "PYPDFIUM_INFO", "")) or "installed"


def read_pypdfium2(pdf: Path, pages: list[int], work: Path, infos) -> list[PageReading]:
    """PDFium's characters with their boxes, joined into words at whitespace (PDFium adds the spaces and line breaks
    it works out itself as characters of their own)."""
    import pypdfium2 as pdfium

    found = []
    doc = pdfium.PdfDocument(str(pdf))
    try:
        for number in pages:
            page = doc[number - 1]
            media = page.get_mediabox()
            width, height = float(media[2] - media[0]), float(media[3])     # the sheet: boxes count from its top
            text_page = page.get_textpage()
            words: list[Word] = []
            text, boxes = "", []
            for i in range(text_page.count_chars()):
                char = text_page.get_text_range(i, 1)
                if not char or char.isspace():
                    if text:
                        words.append(_pdfium_word(text, boxes, height))
                    text, boxes = "", []
                    continue
                text += char
                boxes.append(text_page.get_charbox(i))
            if text:
                words.append(_pdfium_word(text, boxes, height))
            text_page.close()
            page.close()
            found.append(PageReading(number, width, height, words))
    finally:
        doc.close()
    return found


def _pdfium_word(text: str, boxes: list, height: float) -> Word:
    left = min(b[0] for b in boxes)
    bottom = min(b[1] for b in boxes)
    right = max(b[2] for b in boxes)
    top = max(b[3] for b in boxes)
    return Word(text, _box(left, height - top, right, height - bottom))
