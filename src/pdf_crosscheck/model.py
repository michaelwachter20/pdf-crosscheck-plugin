"""The common format every engine reports in, so readings from very different tools can be lined up.

Coordinates are PDF points (1/72 inch) with the origin at the page's top left, whatever the engine uses itself:
pdfminer's bottom-left points and Tesseract's pixels are converted by the engine module. An engine that can't say
where a word is (PdfCraft's text) leaves `box` empty; its words are then compared in its own order.

A reading travels between processes as JSON (worker.py writes it, runner.py reads it), so everything here is plain
data with to_dict / from_dict.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

Box = tuple[float, float, float, float]   # x0, top, x1, bottom


@dataclass
class Word:
    """One word as an engine read it. `line` and `block` are the engine's own numbering on the page (Tesseract's
    lines and paragraphs; the text-layer readers' lines), used only when no positions are known."""
    text: str
    box: Box | None = None
    conf: float | None = None     # 0 to 1, when the engine says how sure it is
    size: float | None = None     # font size in points (text layer); OCR leaves it empty
    bold: bool = False
    line: int | None = None
    block: int | None = None
    fonts: tuple[str, ...] = ()   # the fonts its letters are set in (pdfplumber), for checking a font's text map

    @property
    def center(self) -> tuple[float, float] | None:
        if not self.box:
            return None
        return (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2


@dataclass
class TableGrid:
    """A table an engine found: its box, and each row's cell boxes (None where a merged cell continues). `texts` is the
    engine's own text per cell, kept for the review; the Markdown takes the cross-checked words inside each cell."""
    box: Box
    rows: list[list[Box | None]]
    texts: list[list[str]] = field(default_factory=list)


# A page note that starts with this is an engine's own failure on that page that reading it again won't change (Tabula
# on a slanted ruling line). Other notes (a timeout, a process that died) have the page read again next time.
LASTING = "this engine can't read this page: "


@dataclass
class PageReading:
    """What one engine read on one page (pages are numbered from 1)."""
    page: int
    width: float
    height: float
    words: list[Word] = field(default_factory=list)
    tables: list[TableGrid] = field(default_factory=list)
    pictures: list[dict] = field(default_factory=list)   # describe engines: {"box": Box, "text": "a sentence"}
    note: str = ""                 # what went wrong on this page only, if anything


@dataclass
class EngineResult:
    """One engine's reading of the pages it was asked for."""
    engine: str
    version: str
    pages: list[PageReading] = field(default_factory=list)
    seconds: float = 0.0
    problem: str = ""              # why it read nothing, when it read nothing

    def page(self, number: int) -> PageReading | None:
        return next((p for p in self.pages if p.page == number), None)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "EngineResult":
        pages = []
        for p in data.get("pages", []):
            words = [Word(**{**w, "box": tuple(w["box"]) if w.get("box") else None,
                             "fonts": tuple(w.get("fonts") or ())}) for w in p.get("words", [])]
            tables = [TableGrid(tuple(t["box"]), [[tuple(c) if c else None for c in row] for row in t["rows"]],
                                t.get("texts", [])) for t in p.get("tables", [])]
            pictures = [{"box": tuple(d["box"]), "text": d.get("text", "")} for d in p.get("pictures", [])]
            pages.append(PageReading(p["page"], p["width"], p["height"], words, tables, pictures, p.get("note", "")))
        return cls(data["engine"], data.get("version", ""), pages, data.get("seconds", 0.0), data.get("problem", ""))


def words_from_line(text: str, box: Box, size: float | None = None, bold: bool = False,
                    conf: float | None = None) -> list[Word]:
    """The words of a line an engine gave with one box (LiteParse's text runs, EasyOCR's and RapidOCR's lines), each
    given its share of the box by its number of characters (a space counting as one). Close enough to put each word
    in the right line and table cell; the words themselves are what's compared.

    >>> [(w.text, w.box) for w in words_from_line("MH-3 rim", (0, 0, 80, 10))]
    [('MH-3', (0, 0, 40.0, 10)), ('rim', (50.0, 0, 80.0, 10))]
    """
    parts = text.split()
    if not parts:
        return []
    width = box[2] - box[0]
    per_char = width / max(len(" ".join(parts)), 1)
    words, x = [], box[0]
    for part in parts:
        right = x + per_char * len(part)
        words.append(Word(part, (round(x, 2), box[1], round(right, 2), box[3]), conf=conf, size=size, bold=bold))
        x = right + per_char
    return words


def inside(point: tuple[float, float] | None, box: Box, margin: float = 0.0) -> bool:
    """True when `point` lies in `box` (grown by `margin` points on every side).

    >>> inside((5, 5), (0, 0, 10, 10)), inside((11, 5), (0, 0, 10, 10)), inside((11, 5), (0, 0, 10, 10), 2)
    (True, False, True)
    """
    if point is None:
        return False
    x, y = point
    return box[0] - margin <= x <= box[2] + margin and box[1] - margin <= y <= box[3] + margin
