"""The text-layer readers that come as Python packages: pdfplumber, pdfminer.six and PDFium (pypdfium2).

Each turns its own idea of characters into words with boxes in top-left PDF points (model.py). pdfplumber also
finds ruled tables, which give a text page its tables (compose.py); its words carry font size and boldness, which
give headings, and its letters set at an angle (a note up a margin, a stamp) are made words along their own direction
(_turned_words).
"""

from __future__ import annotations

from pathlib import Path

from .. import frames
from ..model import PageReading, TableGrid, Word


def _box(x0, top, x1, bottom) -> tuple[float, float, float, float]:
    return round(float(x0), 2), round(float(top), 2), round(float(x1), 2), round(float(bottom), 2)


# --- pdfplumber ------------------------------------------------------------------------------------------------------

TURNED_SIN = 0.09                  # a letter turned more than about 5 degrees (the sine of its angle) is turned


def _is_turned(char: dict) -> bool:
    a, b = (char.get("matrix") or (1.0, 0.0))[:2]
    return abs(b) > TURNED_SIN * max(abs(a) + abs(b), 1e-9) or a < 0


def _off_corner(page) -> tuple[float, float]:
    """What to take off pdfplumber's positions to count from the sheet's top left corner: 0, 0 but on a sheet whose
    MediaBox doesn't start at 0, 0 (its positions there keep the PDF's own start)."""
    return float(page.bbox[0]), float(page.bbox[1])


def _turned_words(chars: list[dict]) -> list[Word]:
    """Words of letters set at an angle (a note up a margin, a sideways title, a stamp), each with its letters in
    reading order. pdfplumber's own words take such letters by position, top to bottom, so a note turned
    counterclockwise came out backwards ("NOITCURTSNOC"). Here a line is the letters at one angle and one offset
    across it (each letter's text matrix holds its angle and where it starts), its letters go along their direction,
    and a word ends at a space or at a gap of a fifth of the letter size. A word's box is its letters' box: tall for a
    word turned a quarter, which is how compose.py knows it."""
    import math
    import statistics

    if not chars:
        return []
    # One measure for all of them: pdfplumber's "size" of a turned letter is its width, which changes letter by letter.
    unit = statistics.median(float(c.get("size") or 0.0) for c in chars) or 10.0
    lines: dict[tuple[int, int], list[tuple[float, float, float, dict]]] = {}
    for char in chars:
        a, b, _c, _d, e, f = char["matrix"]
        angle = math.atan2(b, a)
        along = e * math.cos(angle) + f * math.sin(angle)
        across = -e * math.sin(angle) + f * math.cos(angle)
        lines.setdefault((round(math.degrees(angle) / 3), round(across / (0.5 * unit))), []).append(
            (along, float(char.get("adv") or 0.0), unit, char))
    words: list[Word] = []
    for letters in lines.values():
        letters.sort(key=lambda item: item[0])
        runs: list[list[dict]] = [[]]
        end = None
        for along, advance, size, char in letters:
            if char.get("text", "").isspace():
                runs.append([])
                end = None
                continue
            if end is not None and along - end > 0.2 * size and runs[-1]:
                runs.append([])
            runs[-1].append(char)
            end = along + advance
        for run in runs:
            if not run:
                continue
            words.append(Word("".join(c.get("text", "") for c in run),
                              _box(min(c["x0"] for c in run), min(c["top"] for c in run),
                                   max(c["x1"] for c in run), max(c["bottom"] for c in run)),
                              size=round(statistics.median(float(c.get("size", 0)) for c in run), 2),
                              bold=sum("bold" in str(c.get("fontname", "")).lower() for c in run) > len(run) / 2))
    return words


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
            # Letters set at an angle make words of their own, along their direction (_turned_words).
            turned = [c for c in page.chars if _is_turned(c)]
            level = page.filter(lambda o: o.get("object_type") != "char" or not _is_turned(o)) if turned else page
            words = _turned_words(turned)
            left, top = _off_corner(page)

            def moved(box):
                return _box(box[0] - left, box[1] - top, box[2] - left, box[3] - top)

            for word in words:
                word.box = moved(word.box)
            for w in level.extract_words(return_chars=True):
                chars = w.get("chars") or []
                sizes = sorted(float(c.get("size", 0)) for c in chars) or [0.0]
                bold = sum("bold" in str(c.get("fontname", "")).lower() for c in chars) > len(chars) / 2
                fonts = tuple(sorted({str(c.get("fontname", "")) for c in chars} - {""}))
                words.append(Word(w["text"], moved((w["x0"], w["top"], w["x1"], w["bottom"])),
                                  size=round(sizes[len(sizes) // 2], 2), bold=bold, fonts=fonts))
            tables = []
            for table in page.find_tables():
                rows = [[moved(cell) if cell else None for cell in row.cells] for row in table.rows]
                texts = [[cell or "" for cell in row] for row in table.extract()]
                tables.append(TableGrid(moved(table.bbox), rows, texts))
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
    it works out itself as characters of their own). PDFium gives a character's box as the PDF stores it, before the
    page is turned: frames.on_sheet puts it where it's seen, or on a landscape drawing no word of it lay near any other
    reader's."""
    import pypdfium2 as pdfium

    found = []
    doc = pdfium.PdfDocument(str(pdf))
    try:
        for number in pages:
            page = doc[number - 1]
            media, turn = page.get_mediabox(), page.get_rotation()
            width, height = frames.size(media, turn)          # the sheet: boxes count from its top left corner
            text_page = page.get_textpage()
            words: list[Word] = []
            text, boxes = "", []
            for i in range(text_page.count_chars()):
                char = text_page.get_text_range(i, 1)
                if not char or char.isspace():
                    if text:
                        words.append(_pdfium_word(text, boxes, media, turn))
                    text, boxes = "", []
                    continue
                text += char
                boxes.append(text_page.get_charbox(i))
            if text:
                words.append(_pdfium_word(text, boxes, media, turn))
            text_page.close()
            page.close()
            found.append(PageReading(number, width, height, words))
    finally:
        doc.close()
    return found


def _pdfium_word(text: str, boxes: list, media, turn: int) -> Word:
    left = min(b[0] for b in boxes)
    bottom = min(b[1] for b in boxes)
    right = max(b[2] for b in boxes)
    top = max(b[3] for b in boxes)
    return Word(text, _box(*frames.on_sheet((left, bottom, right, top), media, turn)))
