"""From every engine's reading to one document: per page, the regions voted on, then headings, paragraphs, tables and
pictures built around the voted words.

**Regions.** A text or mixed page has its text region, voted on by every engine (OCR lightly, engines/__init__.py),
and on a mixed page one region per picture, voted on by the OCR engines alone: text inside a scanned detail has no
text layer, so text-layer readers have no say there, and what is read goes with the picture. A scan is one region
of OCR engines.

**Order.** Readers list words in different orders (columns, tables, headers). The page is first cut into blocks along
its empty strips (xy_blocks: a recursive XY-cut on the structure reader's words), so two columns, or two book pages
scanned side by side, are read one after the other; then every reader that knows where its words are is put in that
same order, block by block, line by line (in_order), so lining them up compares the same words. A reader without
positions (PdfCraft) keeps its own order.

**Two pages on one scan** (a book scanned face down, open): a landscape page whose words split at an empty strip near
its middle is a *spread*; the Markdown says where its left and right pages start.

**A hidden OCR layer** (pdfinfo: a scan with invisible text over it) gets one vote of its own, OCR_LAYER_WEIGHT, as
"the PDF's own text": it is somebody's earlier OCR, worth hearing, never worth ten votes.

**Structure** comes from the *pivot*, the first reader of engines.STRUCTURE_TEXT (or STRUCTURE_OCR on a scan) that
read the region; the other readers only vote on its words. Each pivot word keeps its box, so the voted words land
where the pivot's word was: in a table cell, a heading, a paragraph. Words the pivot missed that the vote kept go
right after the pivot word before them.

**Tables** come from the table finders (engines.STRUCTURE_TABLES): pdfplumber's and PyMuPDF's with their words,
Camelot and Tabula on text pages, img2table on scans. Grids that cover the same place (overlapping by
half) are one table, kept when at least half the finders that looked saw it; its grid is the first finder's in that
order, and when the finders that looked disagree on its number of rows and columns, or some saw no table there, the
table is marked and the review says what each saw. The words in its cells are still voted on, word by word, like any
other; on a scan each table is voted on by itself, its words row by row (_scanned_tables).

**Pictures** are described by their size, caption and the text in them.

**Turned text** (a note up the margin, a sideways title) is read by itself, after the page's body: a word whose box is
far taller than wide is taken out of the lines (it would join every line beside it) and voted on as a region of its
own, in its own direction (turned_order), when the page's lead reader sees turned text too and readers of two families
or more do (one reader's tall boxes, around a stacked equation, stay in the lines). The text-layer readers that know a letter's direction (pdfplumber) put
its letters in reading order first.

**Every word as the page shows it** (tokens.printed): a soft hyphen inside a word is the hyphen it prints.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field

from . import align, wordlist
from .engines import ENGINES, SCAN_TABLES, STRUCTURE_OCR, STRUCTURE_TABLES, STRUCTURE_TEXT, TEXT_TABLES
from .model import LASTING, Box, EngineResult, PageReading, TableGrid, Word, inside
from .pdfinfo import PageInfo
from .tokens import normalize as normalize_text
from .tokens import printed

CAPTION = re.compile(r"^(figure|fig\.|photo|exhibit|detail|plate|image)\b", re.IGNORECASE)
CAPTION_GAP = 30.0          # points between a picture and its caption, at most
OCR_LAYER_WEIGHT = 0.6      # a hidden OCR layer's vote, against 1.0 for each fresh OCR engine on a scan
OWN_TEXT = "the PDF's own text"


@dataclass
class Token:
    text: str
    flag: int | None = None            # the number of the review entry this word belongs to
    word: Word | None = None           # the chosen reader's own word, when it knows where it is: the token goes there
    hyphen: int = 0                    # a word joined at a line end: where its dropped hyphen was (rehyphenate)


@dataclass
class Flag:
    number: int
    page: int
    region: str                        # "text", "picture 1"...
    before: str                        # the words around it, as read
    chosen: str
    after: str
    agreement: float
    important: bool
    readings: dict[str, str]


@dataclass
class Element:
    kind: str                          # heading, paragraph, table, figure
    top: float
    tokens: list[Token] = field(default_factory=list)
    size: float = 0.0                  # a heading's text size (its level is worked out over the document)
    rows: list[list[list[Token]]] = field(default_factory=list)
    caption: list[Token] = field(default_factory=list)
    box: Box | None = None
    block: int = 0                     # which block of the page it's in (the reading order: block, then top)
    flag: int | None = None            # a table whose finders disagreed: its review entry


# A scanned page no engine read (no OCR engine installed, or every one failed): `read` then ends with an error, so a
# program using the reading never takes this note for the page's text.
NO_READING = "No engine could read this page."
# A scanned page the OCR engines read and found nothing on (the blank back of a title page): read, and empty.
BLANK = "A blank page: every engine that read it found nothing on it."


def nothing_found_means(readings: dict, ocr_engines: set[str]) -> str:
    """What a scanned page with no words means: BLANK when an OCR engine read it without trouble and found nothing,
    else NO_READING (none read it: no OCR engine installed, or each one failed on it). A textbook's blank page 20
    made a 228-page reading end with "No engine could read page 20: the reading isn't complete".

    >>> from pdf_crosscheck.model import PageReading
    >>> nothing_found_means({"tesseract": PageReading(20, 612, 792)}, {"tesseract"}) == BLANK
    True
    >>> nothing_found_means({"tesseract": PageReading(20, 612, 792, note="it timed out")}, {"tesseract"}) == NO_READING
    True
    >>> nothing_found_means({"pdfplumber": PageReading(20, 612, 792)}, {"tesseract"}) == NO_READING
    True
    """
    read = any(engine in ocr_engines and not reading.note for engine, reading in readings.items())
    return BLANK if read else NO_READING


# Words on a scanned page that no two readers agree on, where OCR engines of two families or more read it without
# trouble and found nothing: a blank leaf whose other side shows through, or marks on the paper. A scanned book's hidden
# OCR layer, made by whoever scanned it, read show-through as text, and with nothing to vote against it 15 blank pages
# of a 228-page book were written out as 4,800 words of gibberish ("SA wdiFirwen- oe ons"), not one marked. One OCR
# engine reading a speck there as "P" isn't someone agreeing; two readers agreeing on more than half of what the
# shorter one found (faint print, a lone page number) still stand.
EMPTY_FAMILIES = 2
SHOW_THROUGH = ("A blank page: the OCR engines found nothing on it. {words} word{s} only {who} had, which no other "
                "reader agreed with (most likely print showing through from the other side, or marks on the paper), "
                "{were} left out.")
_NOT_LETTER = re.compile(r"[^0-9a-z]")


def show_through(who: str, words: int) -> str:
    """The note on a page unagreed_page emptied.

    >>> show_through("the PDF's own text", 327)[51:]
    "327 words only the PDF's own hidden text had, which no other reader agreed with (most likely print showing \
through from the other side, or marks on the paper), were left out."
    >>> show_through("pdfcraft-ocr", 1)[51:96]
    "1 word only pdfcraft-ocr's reading had, which"
    """
    return SHOW_THROUGH.format(words=words, s="" if words == 1 else "s", were="was" if words == 1 else "were",
                               who="the PDF's own hidden text" if who == OWN_TEXT else f"{who}'s reading")


def _mark(text: str) -> str:
    """A word as letters and digits only; empty for a stray mark or a single letter (a speck read as "P").

    >>> [_mark(t) for t in ("Fig.", "P", "7", "-")]
    ['fig', '', '7', '']
    """
    said = _NOT_LETTER.sub("", text.lower())
    return said if len(said) > 1 or said.isdigit() else ""


def _agree(a: list[Word], b: list[Word]) -> bool:
    """More than half the shorter reading's words are in the longer one, the same word in the same place (show-through
    read two ways shares a short word now and then, but not where it is)."""
    short, long = sorted((a, b), key=len)
    same = sum(1 for w in short if any(_mark(v.text) == _mark(w.text) and (
        not (v.box and w.box) or inside(w.center, v.box, 2.0) or inside(v.center, w.box, 2.0)) for v in long))
    return bool(short) and same * 2 > len(short)


def unagreed_page(readings: dict, ocr_layer: bool, engines: dict | None = None) -> tuple[str, int] | None:
    """On a scanned page OCR engines of EMPTY_FAMILIES families or more read without trouble and found nothing on, and
    whose other readers found words no two of them agree on: the reader that found the most, and how many it found.
    Else None.

    >>> from types import SimpleNamespace as Engine
    >>> from pdf_crosscheck.model import PageReading, Word
    >>> engines = {"tesseract": Engine(kind="ocr", family="tesseract"), "onnxtr": Engine(kind="ocr", family="doctr"),
    ...            "rapidocr": Engine(kind="ocr", family="paddle"),
    ...            "pdfplumber": Engine(kind="text", family="pdfminer")}
    >>> def read(said, note=""):
    ...     return PageReading(216, 612, 792, [Word(w, (40, 20, 52, 29)) for w in said.split()], note=note)
    >>> blank = {"tesseract": read(""), "onnxtr": read("")}
    >>> unagreed_page({**blank, "pdfplumber": read("SA wdiFirwen- oe ons")}, True, engines)
    ("the PDF's own text", 4)
    >>> unagreed_page({**blank, "rapidocr": read("ve T OG S W MA")}, False, engines)
    ('rapidocr', 6)

    A speck one OCR engine read as a letter, or scraps that don't match, aren't agreeing:

    >>> unagreed_page({"tesseract": read("ss co ewan ana"), "onnxtr": read("P"), "rapidocr": read(""),
    ...                "pdfplumber": read("SA wdiFirwen- oe ons an a a st teh")}, True, engines)
    ("the PDF's own text", 9)

    Two readers agreeing, faint print or a lone page number, stand; so does a page only one OCR family found empty:

    >>> unagreed_page({**blank, "rapidocr": read("silt fence"), "pdfplumber": read("silt fence")}, True, engines)
    >>> unagreed_page({**blank, "rapidocr": read("42"), "pdfplumber": read("42")}, True, engines)
    >>> unagreed_page({"tesseract": read(""), "pdfplumber": read("SA wdiFirwen-")}, True, engines)

    An engine that failed on the page found nothing, but didn't read it:

    >>> unagreed_page({"tesseract": read(""), "onnxtr": read("", note="it timed out"),
    ...                "pdfplumber": read("SA wdiFirwen-")}, True, engines)
    """
    engines = ENGINES if engines is None else engines
    ocr = {e: r.words for e, r in readings.items() if e in engines and engines[e].kind == "ocr" and not r.note}
    found = {e: words for e, words in ocr.items() if words}
    layer = lead_layer(readings) if ocr_layer else None
    if layer:
        found[OWN_TEXT] = readings[layer].words
    if not found:
        return None
    marks = {name: [w for w in words if _mark(w.text)] for name, words in found.items()}
    empty = ({engines[e].family for e in ocr if not marks.get(e)}
             - {engines[e].family for e in found if e in engines and marks[e]})
    if len(empty) < EMPTY_FAMILIES:
        return None
    names = sorted(found)
    if any(_agree(marks[a], marks[b]) for i, a in enumerate(names) for b in names[i + 1:]):
        return None
    most = max(names, key=lambda name: len(found[name]))
    return most, len(found[most])


HEAD_BAND = 0.075        # a running head's line lies in this share of the page's height from its top or bottom edge
HEAD_PAGES = 3           # pages whose head is numbered the same way (page in the PDF less the same few), at least
HEAD_WORDS = 7           # words in a running head, at most
HEAD_LETTERS = 6         # letters a head's words need, at least, for a line with a misread number to be known by them
_ROMAN = re.compile(r"^[ivxlc]+$", re.IGNORECASE)


@dataclass
class Head:
    """A short line in a page's top or bottom margin, a running head if it turns out to be one (running_heads)."""
    page: int
    box: Box
    texts: list[str]
    top: bool

    @property
    def number(self) -> int | None:
        return next((int(t) for t in self.texts if t.isdigit() and len(t) <= 4), None)

    @property
    def words(self) -> str:
        return " ".join(re.sub(r"[^a-z]", "", t.lower()) for t in self.texts
                        if not any(c.isdigit() for c in t) and not _ROMAN.match(t)).strip()


def margin_lines(words: list[Word], page: int, height: float) -> list[Head]:
    """A reader's short lines (HEAD_WORDS) lying in the page's top or bottom margin (HEAD_BAND)."""
    if not words or any(w.box is None for w in words):
        return []
    found = []
    for line in order_lines(words):
        boxes = [words[i].box for i in line]
        box = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
        top, bottom = box[3] <= HEAD_BAND * height, box[1] >= (1 - HEAD_BAND) * height
        if len(line) <= HEAD_WORDS and (top or bottom):
            found.append(Head(page, box, [words[i].text for i in line], top))
    return found


def running_heads(results: dict[str, EngineResult], infos: list[PageInfo]) -> dict[int, list[Head]]:
    """Each page's running head and page number, to leave out of its text. Read as text they were spliced into the
    sentences ("up to 50% 108 of its original volume"): about 70 times in a 228-page book.

    A head is a short line in the page's top or bottom margin, as any reader with word positions reads it (one reader
    misses a head another finds, or reads a speck above it), whose number follows the book's own page numbering: the
    page in the PDF less the same few pages, as on HEAD_PAGES pages or more. Or its number was misread ("4B") and its
    words are those of a head that's numbered right (a chapter's name).

    >>> def page(n, head):
    ...     return PageReading(n, 500, 700, [Word(t, (300 + 40 * i, 20, 330 + 40 * i, 30), line=1)
    ...                                   for i, t in enumerate(head.split())] +
    ...                         [Word("Body", (50, 300, 90, 310), line=2), Word("text.", (95, 300, 130, 310), line=2)])
    >>> result = EngineResult("tesseract", "5", [page(n, h) for n, h in
    ...     ((21, "OVERVIEW 1"), (22, "2 CONSTRUCTION PRACTICES"), (23, "OVERVIEW 3"), (24, "4B CONSTRUCTION PRACTICES"),
    ...      (25, "CHAPTER 2"))])
    >>> infos = [PageInfo(n, 500, 700, "scan", 0, 0.0, [], False, (0, 0)) for n in range(21, 26)]
    >>> heads = running_heads({"tesseract": result}, infos)
    >>> {n: [" ".join(h.texts) for h in hs] for n, hs in heads.items()}
    {21: ['OVERVIEW 1'], 22: ['2 CONSTRUCTION PRACTICES'], 23: ['OVERVIEW 3'], 24: ['4B CONSTRUCTION PRACTICES']}
    """
    candidates: list[Head] = []
    for info in infos:
        for result in results.values():
            reading = result.page(info.page)
            if reading and reading.words:
                candidates += margin_lines(reading.words, info.page, info.height)
    pages_at: dict[int, set[int]] = {}
    for h in candidates:
        if h.number is not None:
            pages_at.setdefault(h.page - h.number, set()).add(h.page)
    if not pages_at:
        return {}
    offset = max(pages_at, key=lambda o: (len(pages_at[o]), -abs(o)))
    if len(pages_at[offset]) < HEAD_PAGES:
        return {}
    numbered = [h for h in candidates if h.number is not None and h.page - h.number == offset]
    # Named: by words enough not to be a speck's ("a", "av"), at the same edge (a contents page's last line
    # "Bibliography" isn't the bibliography's running head).
    named = {(h.words, h.top) for h in numbered if len(h.words.replace(" ", "")) >= HEAD_LETTERS}
    heads: dict[int, list[Head]] = {}
    for h in candidates:
        if (h.number is not None and h.page - h.number == offset) or (h.number is None and (h.words, h.top) in named):
            heads.setdefault(h.page, []).append(h)
    return heads


def _match_key(text: str) -> str:
    """A word as positions are matched on: compared as the vote compares it, without case or outer punctuation."""
    return normalize_text(text).strip(".,;:()[]{}\"'").lower()


def _one_line(boxes: list[Box]) -> bool:
    """Whether these boxes sit on one line (their middles within half a word's height of each other)."""
    middles = [(b[1] + b[3]) / 2 for b in boxes]
    height = max(b[3] - b[1] for b in boxes)
    return max(middles) - min(middles) <= height / 2


def lent_boxes(taker: list[Word], giver: list[Word]) -> list[Box | None]:
    """Positions for `taker`'s words (a reader that doesn't say where they are) from `giver`'s (one that does), the
    two readings lined up in order: a word both read gets the giver's box; where the giver read a stretch differently,
    word for word, each word gets the box of the word in its place; a stretch of other lengths on one line is shared
    out across that line by the words' lengths; a word only the taker read sits just after the word before it (or
    before the word after it). None when the giver has no box at all to lend.

    >>> giver = [Word(w, (100 + 60 * n, 50, 150 + 60 * n, 60)) for n, w in enumerate("MH-3 12+50 108.42 RCP".split())]
    >>> boxes = lent_boxes([Word(w) for w in "MH-3 12+50 108.42 18\\" RCP".split()], giver)
    >>> boxes[:3] == [giver[0].box, giver[1].box, giver[2].box], boxes[4] == giver[3].box, boxes[3][0] > giver[2].box[2]
    (True, True, True)
    """
    boxes: list[Box | None] = [None] * len(taker)
    if not giver or not taker:
        return boxes
    keys = [_match_key(w.text) for w in taker]
    from difflib import SequenceMatcher

    for tag, i1, i2, j1, j2 in SequenceMatcher(None, keys, [_match_key(w.text) for w in giver],
                                               autojunk=False).get_opcodes():
        if tag == "equal" or (tag == "replace" and i2 - i1 == j2 - j1):
            for k in range(i2 - i1):
                boxes[i1 + k] = giver[j1 + k].box
        elif tag == "replace":
            span = [giver[j].box for j in range(j1, j2) if giver[j].box]
            if span and _one_line(span):
                x0, y0 = min(b[0] for b in span), min(b[1] for b in span)
                x1, y1 = max(b[2] for b in span), max(b[3] for b in span)
                lengths = [max(len(taker[i].text), 1) for i in range(i1, i2)]
                at = x0
                for k, length in enumerate(lengths):
                    width = (x1 - x0) * length / sum(lengths)
                    boxes[i1 + k] = (round(at, 2), y0, round(at + width, 2), y1)
                    at += width
    # The taker's own words: placed after the word before them, about as wide as their letters, wrapping onto the next
    # line at the right edge of the giver's text, as a paragraph does. A paragraph only the taker read (the bottom of
    # a phone photo the others missed, 49 words) was laid out in one line off the right of the page, and lost.
    givers = [w.box for w in giver if w.box]
    left, right = min(b[0] for b in givers), max(b[2] for b in givers)
    for i, word in enumerate(taker):
        if boxes[i] is not None:
            continue
        before = boxes[i - 1] if i else None
        after = next((boxes[k] for k in range(i + 1, len(taker)) if boxes[k]), None)
        near = before or after
        if near is None:
            return [None] * len(taker)
        height = near[3] - near[1]
        width = min(max(len(word.text), 1) * height * 0.5, right - left)
        if before:
            x0, y0 = before[2] + height * 0.3, before[1]
            if x0 + width > right:              # the line is full: the next one down, from the left
                x0, y0 = left, before[3] + height * 0.4
            boxes[i] = (round(x0, 2), round(y0, 2), round(x0 + width, 2), round(y0 + height, 2))
        else:
            x1 = max(after[0] - height * 0.3, left + width)
            boxes[i] = (round(x1 - width, 2), after[1], round(x1, 2), after[3])
    return boxes


def borrow_positions(readings: dict[str, PageReading], kind: str) -> dict[str, PageReading]:
    """On a scan, a reader that says what it read but not where (`borrow_boxes`: PaddleOCR-VL) is given positions for
    its words (lent_boxes) from the OCR reader that says where and reads most like it. compose_page does it on a
    scanned page with a table only: there a reader without positions sat out, since its table words couldn't be told
    from the rest of the page. Its words are its own; only where they are is borrowed."""
    if kind != "scan":
        return readings
    givers = [e for e, r in readings.items() if e in ENGINES and ENGINES[e].kind == "ocr" and r.words
              and all(w.box for w in r.words)]
    takers = [e for e, r in readings.items() if e in ENGINES and ENGINES[e].borrow_boxes and r.words
              and not all(w.box for w in r.words)]
    if not givers or not takers:
        return readings
    from dataclasses import replace
    from difflib import SequenceMatcher

    found = dict(readings)
    for taker in takers:
        words = readings[taker].words
        keys = [_match_key(w.text) for w in words]
        giver = max(givers, key=lambda g: (SequenceMatcher(None, keys, [_match_key(w.text) for w in readings[g].words],
                                                           autojunk=False).ratio(), g))
        boxes = lent_boxes(words, readings[giver].words)
        if all(boxes):
            found[taker] = replace(readings[taker], words=[replace(w, box=b) for w, b in zip(words, boxes)])
    return found


def without_heads(readings: dict[str, PageReading], heads: list[Head]) -> dict[str, PageReading]:
    """The page's readings without its running heads: a word in a head's box goes, and a reader that doesn't say where
    its words are loses the head's words at the start (or end) of its reading, when they're there."""
    if not heads:
        return readings
    kept = {}
    for engine, reading in readings.items():
        words = reading.words
        if words and words[0].box is not None:
            words = [w for w in words if not any(inside(w.center, h.box, 2.0) for h in heads)]
        else:
            # Each reader of the head read it its own way: the first of them this reading starts (or ends) with goes.
            ways = {(tuple(normalize_text(t) for t in h.texts if t.strip()), h.top) for h in heads}
            for said, top in sorted(ways, key=lambda way: -len(way[0])):
                n = len(said)
                if n and top and tuple(normalize_text(w.text) for w in words[:n]) == said:
                    words = words[n:]
                    break
                if n and not top and tuple(normalize_text(w.text) for w in words[-n:]) == said:
                    words = words[:-n]
                    break
        kept[engine] = PageReading(reading.page, reading.width, reading.height, words, reading.tables,
                                   reading.pictures, reading.note)
    return kept


@dataclass
class PageDoc:
    page: int
    kind: str
    elements: list[Element]
    voters: dict[str, list[str]]       # region -> engines that voted
    words: int = 0
    unanimous: int = 0                 # segments every voting family read the same
    single: int = 0                    # segments only one family read
    flags: int = 0
    notes: list[str] = field(default_factory=list)
    spread: float | None = None        # two pages on one scan: where the spine is (x, in points)


@dataclass
class Document:
    title: str
    source: str
    pages: list[PageDoc]
    flags: list[Flag]
    engines: dict[str, EngineResult]
    heading_sizes: list[float] = field(default_factory=list)
    fonts: list[tuple[str, int, int, list[str]]] = field(default_factory=list)   # distrusted: checked, contradicted


# --- order -----------------------------------------------------------------------------------------------------------

def order_lines(words: list[Word]) -> list[list[int]]:
    """The words' indexes grouped into lines, top to bottom, each line left to right. When every word has a box and
    the engine's own line number (Tesseract, Windows OCR, docTR: OCR engines find lines along the text, even a line
    curving towards a book's spine), those lines are kept, ordered by their first word's top. Otherwise a word joins a
    line when it overlaps the line's height by half its own (or the line's) height; words without a box keep their
    order, one line per engine line number.

    >>> ws = [Word("b", (50, 10, 60, 20)), Word("c", (10, 30, 20, 40)), Word("a", (10, 11, 20, 21))]
    >>> order_lines(ws)
    [[2, 0], [1]]
    """
    if not words or any(w.box is None for w in words):
        lines: dict[int, list[int]] = {}
        for i, w in enumerate(words):
            lines.setdefault(w.line or 0, []).append(i)
        return [lines[k] for k in sorted(lines)]
    if all(w.line is not None for w in words):
        own: dict[int, list[int]] = {}
        for i, w in enumerate(words):
            own.setdefault(w.line, []).append(i)
        groups = [sorted(g, key=lambda k: words[k].box[0]) for g in own.values()]
        return _merge_side_by_side(words, sorted(groups, key=lambda g: (words[g[0]].box[1], words[g[0]].box[0])))
    rows: list[list] = []                       # [top, bottom, [indexes]]
    for i in sorted(range(len(words)), key=lambda k: (words[k].box[1], words[k].box[0])):
        top, bottom = words[i].box[1], words[i].box[3]
        height = max(bottom - top, 0.1)
        for row in reversed(rows[-6:]):
            overlap = min(bottom, row[1]) - max(top, row[0])
            if overlap >= 0.5 * min(height, max(row[1] - row[0], 0.1)):
                row[2].append(i)
                row[0], row[1] = min(row[0], top), max(row[1], bottom)
                break
        else:
            rows.append([top, bottom, [i]])
    rows.sort(key=lambda r: r[0])
    return [sorted(r[2], key=lambda k: words[k].box[0]) for r in rows]


def _gaps(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """The empty stretches between spans (x or y ranges), in order."""
    spans = sorted(spans)
    found, reach = [], spans[0][1]
    for start, end in spans[1:]:
        if start > reach:
            found.append((reach, start))
        reach = max(reach, end)
    return found


def is_speck(word: Word, height: float) -> bool:
    """True for a mark too small to be a word: no letter or digit, and under half the usual word height (a dot or a
    quote OCR found in a copier's specks). It can't fill a gutter between columns.

    >>> [is_speck(Word(t, (0, 0, w, h)), 10) for t, w, h in (("“", 8, 3), (".", 1, 1), ("|", 1, 12), ("a", 4, 4))]
    [True, True, False, False]
    """
    return bool(word.box) and word.box[3] - word.box[1] < 0.5 * height and not re.search(r"[^\W_]", word.text)


def _gutter(words: list[Word], height: float, text_only: bool = False) -> tuple[float, float] | None:
    """The widest empty vertical strip through all of `words` that is a gutter between columns: twice the usual word
    height wide, or, between two columns of text, one word height and three times the usual space between words on a
    line: a narrow gutter, not the spaces of a form or a table whose words line up. Columns of text have four lines
    or more on each side, three words a line or more on average, and each side is a fifth of the width or more (a
    table's columns have a word or two a line). With `text_only` a wide gutter must be between columns of text too.
    Specks (is_speck) are left out: a stray dot in the gutter doesn't join the columns."""
    words = [w for w in words if w.box and not is_speck(w, height)]
    boxes = [w.box for w in words]
    gaps = _gaps([(b[0], b[2]) for b in boxes])
    if not gaps:
        return None
    gap = max(gaps, key=lambda g: g[1] - g[0])
    wide = gap[1] - gap[0]
    if wide >= 2.0 * height and not text_only:
        return gap
    spaces = []
    for line in order_lines(words):
        spaces += [words[b].box[0] - words[a].box[2] for a, b in zip(line, line[1:])
                   if words[b].box[0] > words[a].box[2] and not words[a].box[2] <= gap[0] < words[b].box[0]]
    if wide < max(height, 3 * (statistics.median(spaces) if spaces else 0.0)):
        return None
    left = [w for w in words if w.box and w.box[2] <= gap[0] + 0.01]
    right = [w for w in words if w.box and w.box[0] >= gap[1] - 0.01]
    x0, x1 = min(b[0] for b in boxes), max(b[2] for b in boxes)
    if min(gap[0] - x0, x1 - gap[1]) < 0.2 * (x1 - x0):
        return None
    for side in (left, right):
        lines = order_lines(side)
        if len(lines) < 4 or len(side) < 3 * len(lines):
            return None
    return gap


def xy_blocks(words: list[Word], depth: int = 0) -> list[Box]:
    """The page's blocks in reading order: a recursive XY-cut. Where an empty vertical strip runs the whole height of
    the words (a gutter between columns, a book's spine: _gutter), they're cut left and right; else where an empty
    horizontal strip runs their whole width and is one and a half word heights wide (wider than a line's gap), top and
    bottom; the wider strip goes first. Columns under a heading that runs across them (a title bar just above two
    columns) have no such strip: a narrower one (from 0.6 of a word height) is cut too when it leaves a gutter below
    or above it.

    >>> left = [Word(w, (x, y, x + 40, y + 10)) for y in (0, 15, 30) for w, x in (("a", 0), ("b", 50))]
    >>> right = [Word("c", (x, y, x + 40, y + 10)) for y in (0, 15, 30) for x in (200, 250)]
    >>> xy_blocks(left + right)
    [(0, 0, 90, 40), (200, 0, 290, 40)]
    >>> bar = [Word("SECTION", (0, -26, 300, -14))]
    >>> cols = [Word("w", (x, y, x + 30, y + 12)) for y in (0, 14, 28, 42) for x in (0, 35, 70, 118, 153, 188)]
    >>> xy_blocks(bar + cols)
    [(0, -26, 300, -14), (0, 0, 100, 54), (118, 0, 218, 54)]
    """
    boxes = [w.box for w in words if w.box]
    if not boxes:
        return []
    whole = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
    if depth > 12 or len(boxes) < 4:
        return [whole]
    height = statistics.median(b[3] - b[1] for b in boxes) or 1.0
    v = _gutter(words, height)
    h_gaps = _gaps([(b[1], b[3]) for b in boxes])
    h = max(h_gaps, key=lambda g: g[1] - g[0]) if h_gaps else None
    h_ok = h is not None and h[1] - h[0] >= 1.5 * height
    if v and (not h_ok or v[1] - v[0] >= h[1] - h[0]):
        cut, axis = (v[0] + v[1]) / 2, 0
    elif h_ok:
        cut, axis = (h[0] + h[1]) / 2, 1
    else:
        for gap in h_gaps:
            if gap[1] - gap[0] < 0.6 * height:
                continue
            middle = (gap[0] + gap[1]) / 2
            sides = ([w for w in words if w.box and (w.box[1] + w.box[3]) / 2 < middle],
                     [w for w in words if w.box and (w.box[1] + w.box[3]) / 2 >= middle])
            if any(len(side) >= 4 and _gutter(side, height, text_only=True) for side in sides):
                cut, axis = middle, 1
                break
        else:
            return [whole]
    first = [w for w in words if w.box and (w.box[axis] + w.box[axis + 2]) / 2 < cut]
    second = [w for w in words if w.box and (w.box[axis] + w.box[axis + 2]) / 2 >= cut]
    return xy_blocks(first, depth + 1) + xy_blocks(second, depth + 1)


def spine(words: list[Word], width: float, height: float) -> float | None:
    """Where two book pages scanned side by side meet: on a landscape page, an empty vertical strip through all its
    words between 35 % and 65 % of the way across, at least three word heights wide. None when there's none."""
    boxes = [w.box for w in words if w.box]
    if width <= height or len(boxes) < 20:
        return None
    word_height = statistics.median(b[3] - b[1] for b in boxes) or 1.0
    spans = sorted((b[0], b[2]) for b in boxes)
    reach = spans[0][1]
    for start, end in spans[1:]:
        if start - reach >= 3 * word_height and 0.35 * width <= (reach + start) / 2 <= 0.65 * width:
            return round((reach + start) / 2, 1)
        reach = max(reach, end)
    return None


def block_of(box: Box | None, blocks: list[Box]) -> int:
    """The block a box belongs to: the one holding its centre, else the nearest (0 without blocks)."""
    if not box or not blocks:
        return 0
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    for n, b in enumerate(blocks):
        if b[0] - 1 <= cx <= b[2] + 1 and b[1] - 1 <= cy <= b[3] + 1:
            return n

    def distance(b: Box) -> float:
        dx = max(b[0] - cx, 0, cx - b[2])
        dy = max(b[1] - cy, 0, cy - b[3])
        return dx * dx + dy * dy

    return min(range(len(blocks)), key=lambda n: distance(blocks[n]))


def _merge_side_by_side(words: list[Word], lines: list[list[int]]) -> list[list[int]]:
    """An engine's lines, with pieces that sit side by side at the same height joined into one line (overlapping by
    half their height, not overlapping across): one engine reads a table row as one line, another cell by cell, and
    only the same lines give the same order. Lines stacked one above another (a book's curved lines) stay apart.

    >>> ws = [Word("Area", (0, 0, 30, 10), line=1), Word("2", (100, 1, 110, 11), line=2), Word("next", (0, 20, 30, 30), line=3)]
    >>> _merge_side_by_side(ws, [[0], [1], [2]])
    [[0, 1], [2]]
    """
    def span(line):
        return (min(words[k].box[0] for k in line), min(words[k].box[1] for k in line),
                max(words[k].box[2] for k in line), max(words[k].box[3] for k in line))

    merged: list[list[int]] = []
    for line in lines:
        x0, top, x1, bottom = span(line)
        for other in merged[-8:]:
            ox0, otop, ox1, obottom = span(other)
            overlap = min(bottom, obottom) - max(top, otop)
            apart = x0 >= ox1 or x1 <= ox0
            if apart and overlap >= 0.5 * min(bottom - top, obottom - otop):
                other.extend(line)
                other.sort(key=lambda k: words[k].box[0])
                break
        else:
            merged.append(list(line))
    return merged


TURNED_RATIO = 2.5            # a word box this many times taller than wide, with 3 letters or more, is turned text


def is_turned(word: Word) -> bool:
    """True for a word read turned a quarter: its box is far taller than wide (a note up a margin, a sideways title).
    A lone letter or two (an "I", a "1" in a tall font) isn't.

    >>> is_turned(Word("DRAFT", (40, 300, 49, 340))), is_turned(Word("I", (40, 300, 43, 310)))
    (True, False)
    >>> is_turned(Word("Elm", (72, 60, 110, 80)))
    False
    """
    if not word.box:
        return False
    wide, tall = word.box[2] - word.box[0], word.box[3] - word.box[1]
    return sum(c.isalnum() for c in word.text) >= 3 and tall >= TURNED_RATIO * max(wide, 0.1)


def turned_words(words: list[Word]) -> set[int]:
    """The indexes of the turned words among `words`: those is_turned finds, and with them the short words of the same
    turned lines ("FOR", "R.L.", a dash: too short to be far taller than wide), each taller than wide and in line with
    a turned word above or below it (the same strip across, at most two strip widths away).

    >>> ws = [Word("DRAFT", (40, 340, 49, 380)), Word("FOR", (40, 320, 49, 338)), Word("Elm", (72, 60, 110, 80))]
    >>> sorted(turned_words(ws))
    [0, 1]
    """
    found = {i for i, w in enumerate(words) if is_turned(w)}
    grown = True
    while grown:
        grown = False
        for i, word in enumerate(words):
            if i in found or not word.box or word.box[3] - word.box[1] < word.box[2] - word.box[0]:
                continue
            for j in list(found):
                other = words[j].box
                strip = other[2] - other[0]
                beside = min(word.box[2], other[2]) - max(word.box[0], other[0]) >= 0.5 * (word.box[2] - word.box[0])
                gap = max(other[1] - word.box[3], word.box[1] - other[3], 0.0)
                if beside and gap <= 2 * strip:
                    found.add(i)
                    grown = True
                    break
    return found


def turned_order(words: list[Word]) -> list[Word]:
    """Turned words in reading order: column by column from the left (words whose x ranges overlap make a column),
    each column bottom to top, the way text turned counterclockwise reads (the usual way: a note up a margin, a
    drawing's vertical labels; text turned clockwise would come out word by word backwards). Words that share one
    span of height (an engine's slices of one sideways line) keep the engine's order.

    >>> ws = [Word("NOTE", (40, 300, 49, 330)), Word("DRAFT", (40, 340, 49, 380)), Word("R.L.", (580, 50, 589, 70))]
    >>> [w.text for w in turned_order(ws)]
    ['DRAFT', 'NOTE', 'R.L.']
    """
    placed = [w for w in words if w.box]
    columns: list[list[Word]] = []
    for word in sorted(placed, key=lambda w: w.box[0]):
        if columns and word.box[0] < max(w.box[2] for w in columns[-1]) - 0.5:
            columns[-1].append(word)
        else:
            columns.append([word])
    ordered = []
    for column in columns:
        ordered += sorted(column, key=lambda w: -w.box[3])
    return ordered + [w for w in words if not w.box]


def in_order(words: list[Word], blocks: list[Box] | None = None) -> list[Word]:
    """The words in reading order: block by block (when the page has blocks and the words have boxes), line by line."""
    if not blocks or any(w.box is None for w in words):
        return [words[i] for line in order_lines(words) for i in line]
    groups: dict[int, list[Word]] = {}
    for word in words:
        groups.setdefault(block_of(word.box, blocks), []).append(word)
    return [g[i] for n in sorted(groups) for g in (groups[n],) for line in order_lines(g) for i in line]


# --- one region ------------------------------------------------------------------------------------------------------

def _close(box: Box, near: list[Box]) -> bool:
    """True when `box` lies within the area of the `near` boxes grown by a line height (at least 6 points), and four
    line heights sideways.

    >>> _close((10, 100, 40, 110), [(0, 95, 60, 108)]), _close((10, 200, 40, 210), [(0, 95, 60, 108)])
    (True, False)
    """
    x0, top = min(b[0] for b in near), min(b[1] for b in near)
    x1, bottom = max(b[2] for b in near), max(b[3] for b in near)
    grow = max(6.0, max(b[3] - b[1] for b in near))
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return x0 - grow * 4 <= cx <= x1 + grow * 4 and top - grow <= cy <= bottom + grow


def _voters(readings: dict[str, list[Word]], kind: str, blocks: list[Box] | None = None,
            extra: dict[str, tuple[str, float, list[Word]]] | None = None,
            order=None) -> list[tuple[str, align.Voter, list[Word]]]:
    """Every engine that votes on this kind of region, its words in the page's order (or put in order by `order`,
    for turned text). `extra` adds voters that aren't engines ({name: (family, weight, words)}: a hidden OCR
    layer)."""
    found = []
    entries = [(e, ENGINES[e].family, ENGINES[e].weight.get(kind), w) for e, w in readings.items() if e in ENGINES]
    entries += [(name, family, weight, words) for name, (family, weight, words) in (extra or {}).items()]
    for engine, family, weight, words in entries:
        if weight is None or not words:
            continue
        ordered = order(words) if order else in_order(words, blocks)
        placed = all(w.box for w in words)
        ocr = engine in ENGINES and ENGINES[engine].kind == "ocr"
        found.append((engine, align.Voter(engine, family, weight, [w.text for w in ordered], placed=placed, ocr=ocr),
                      ordered))
    return found


def _region(readings: dict[str, list[Word]], kind: str, order: tuple[str, ...], page: int, label: str,
            flags: list[Flag], stats: PageDoc, extra: dict | None = None, blocks: list[Box] | None = None,
            across: bool = False, word_order=None):
    """Vote on one region, in the order of `blocks` (see xy_blocks), or of `word_order` (turned_order). Returns (the
    pivot's words in order, the tokens each pivot word became, tokens to put before each pivot word, the engines that
    voted) or None when nobody read anything here."""
    voters = _voters(readings, kind, blocks, extra, word_order)
    if across:
        voters = [x for x in voters if x[1].placed]
    if not voters:
        return None
    thin = align.abstaining([v for _e, v, _w in voters])
    ranked = [e for e in order if e in {x[0] for x in voters} and e not in thin]
    pivot_name = ranked[0] if ranked else max(voters, key=lambda x: len(x[2]))[0]
    pivot_words = next(w for e, _v, w in voters if e == pivot_name)
    pivot_voter = next(v for e, v, _w in voters if e == pivot_name)
    ordered = {e: w for e, _v, w in voters}
    others = [v for e, v, _w in voters if e != pivot_name]
    segments = align.vote(pivot_voter, others)
    became: list[list[Token]] = [[] for _ in pivot_words]
    before: list[list[Token]] = [[] for _ in range(len(pivot_words) + 1)]
    for k, seg in enumerate(segments):
        flag_no = None
        if seg.flagged:
            flag_no = len(flags) + 1
            context = lambda segs: " ".join(t for s in segs for t in s.chosen)  # noqa: E731
            flags.append(Flag(flag_no, page, label, context(segments[max(0, k - 6):k])[-60:], " ".join(seg.chosen),
                              context(segments[k + 1:k + 7])[:60], seg.agreement, seg.important, seg.readings))
            stats.flags += 1
        if seg.families <= 1:
            stats.single += 1
        elif seg.agreement >= 0.999:
            stats.unanimous += 1
        # Each chosen word keeps where its reader saw it, so it lands in the right cell or line even when the
        # pivot's own words there were junk the vote threw out ("-{ Structure __|" against "Structure").
        # A reader's own position is trusted only near the pivot words it replaces (within a line or so): readers
        # that order a heading and a table header differently mustn't move a word from one to the other.
        own = ordered.get(seg.speaker, [])[seg.span[0]:seg.span[1]]
        near = [w.box for w in pivot_words[seg.start:seg.end] if w.box]
        placed = (len(own) == len(seg.chosen) and all(w.box for w in own)
                  and (not near or all(_close(w.box, near) for w in own)))
        tokens = ([Token(t, flag_no, own[i] if placed else None) for i, t in enumerate(seg.chosen)]
                  or ([Token("", flag_no)] if flag_no else []))
        if seg.start == seg.end:
            before[seg.start] += tokens
        elif len(tokens) == seg.end - seg.start:
            for offset, token in enumerate(tokens):
                became[seg.start + offset] = [token]
        else:
            became[seg.start] = tokens
    stats.words += sum(len(t) for t in became) + sum(len(t) for t in before)
    return pivot_words, became, before, sorted({e for e, _v, _w in voters if e not in thin})


# --- structure -------------------------------------------------------------------------------------------------------

def _table_for(reading_tables: list[TableGrid], word: Word) -> int | None:
    for n, table in enumerate(reading_tables):
        if inside(word.center, table.box, 1.0):
            return n
    return None


def _cell(table: TableGrid, word: Word) -> tuple[int, int] | None:
    for r, row in enumerate(table.rows):
        for c, box in enumerate(row):
            if box and inside(word.center, box, 0.5):
                return r, c
    return None


_TRAILING_SIGNS = set("°%,.;:)]!?'\"’”")


def attach_signs(tokens: list[Token]) -> list[Token]:
    """A sign that belongs on the word before it, read as a word of its own ("0 °," where "0°," was printed; a text
    layer often stores the degree sign apart), put back on that word. The joined word keeps either half's mark.

    >>> [t.text for t in attach_signs([Token("0"), Token("°,"), Token("Rate"), Token("="), Token("c")])]
    ['0°,', 'Rate', '=', 'c']
    """
    out: list[Token] = []
    for token in tokens:
        if out and token.text and out[-1].text and all(c in _TRAILING_SIGNS for c in token.text):
            last = out[-1]
            out[-1] = Token(last.text + token.text, last.flag or token.flag, last.word)
        else:
            out.append(token)
    return out


def splits_word(tokens: list[Token], following: list[Token]) -> bool:
    """True when a line ending in `tokens` broke a word that `following` goes on with: the line ends in a letter and
    a hyphen, and the next starts with a lowercase letter, or both halves are capitals ("SEV-" / "ERANCE")."""
    if not (tokens and following and len(tokens[-1].text) > 2 and tokens[-1].text.endswith("-")
            and tokens[-1].text[-2].isalpha()):
        return False
    first = following[0].text
    return first[:1].islower() or (tokens[-1].text[:-1].isupper() and first.isupper() and len(first) > 1)


def join_hyphen(tokens: list[Token], following: list[Token]) -> None:
    """Add the next line's tokens to a paragraph's, joining a word the line break split ("com-" + "pass" ->
    "compass"). A compound keeps its hyphen ("week-to-" + "week" -> "week-to-week", "research-" +
    "and-development"): the break fell at one of its own hyphens. The joined word keeps either half's review mark.

    >>> ts = [Token("in"), Token("com-")]; join_hyphen(ts, [Token("pass"), Token("direction")]); [t.text for t in ts]
    ['in', 'compass', 'direction']
    >>> ts = [Token("week-to-")]; join_hyphen(ts, [Token("week")]); ts[0].text
    'week-to-week'
    >>> ts = [Token("SEV-")]; join_hyphen(ts, [Token("ERANCE")]); ts[0].text
    'SEVERANCE'
    >>> ts = [Token("STA")]; join_hyphen(ts, [Token("12+50")]); [t.text for t in ts]
    ['STA', '12+50']
    """
    if splits_word(tokens, following):
        last, first = tokens[-1], following[0]
        compound = "-" in last.text[:-1] or "-" in first.text
        text = (last.text if compound else last.text[:-1]) + first.text
        tokens[-1] = Token(text, last.flag or first.flag, last.word, 0 if compound else len(last.text) - 1)
        following = following[1:]
    tokens.extend(following)


def element_tokens(element: "Element"):
    """Every token of an element: its words, its caption's, its table cells'."""
    yield from element.tokens
    yield from element.caption
    for row in element.rows:
        for cell in row:
            yield from cell


_PERCENT_ON_A_WORD = re.compile(r"^[A-Za-z]{2,}%[.,;:]?$")
_LABEL = re.compile(r"^\((\d+(?:\.\d+)*\.\d)([A-Z])\)[.,;:]?$")          # (5.5A)
_LABEL_MISREAD = re.compile(r"^\((\d+(?:\.\d+)*\.\d)([01258])\)[.,;:]?$")  # (5.51): I, D/O, B, S, Z as digits
_AS_LETTER = {"1": "I", "0": "D or O", "2": "Z", "5": "S", "8": "B or S"}


def mark_misreads(pages: list["PageDoc"], flags: list[Flag], least: int = 3) -> None:
    """Mark words no page prints, however many readers agree on them (every OCR engine misreads some shapes alike).
    Marked as important with a review entry, never changed:
    - a percent sign on letters ("wall%"): a stacked fraction read as "%" ("set the wall 3/8 in. back");
    - an equation label that is most likely a letter read as a digit: in a document that numbers its equations with
      a letter ("(5.5A)", "(5.5B)", "(5.5C)": at least `least` of them with the same start), a "(5.51)" or "(5.50)"
      is "(5.5I)" or "(5.5D)".

    >>> words = "(5.5A) (5.5B) (5.5C) (5.51) the wall% in.".split()
    >>> page = PageDoc(1, "scan", [Element("paragraph", 0, [Token(w) for w in words])], {})
    >>> found = []; mark_misreads([page], found); [t.text for t in page.elements[0].tokens if t.flag]
    ['(5.51)', 'wall%']
    """
    starts: dict[str, int] = {}
    for page in pages:
        for element in page.elements:
            for token in element_tokens(element):
                label = _LABEL.match(token.text)
                if label:
                    starts[label.group(1)] = starts.get(label.group(1), 0) + 1
    for page in pages:
        for element in page.elements:
            for token in element_tokens(element):
                if token.flag:
                    continue
                odd = _LABEL_MISREAD.match(token.text)
                if odd and starts.get(odd.group(1), 0) >= least:
                    why = f"other labels have a letter here: perhaps ({odd.group(1)}{_AS_LETTER[odd.group(2)]})"
                elif _PERCENT_ON_A_WORD.match(token.text):
                    why = "a % on a word: perhaps a fraction misread"
                else:
                    continue
                flags.append(Flag(len(flags) + 1, page.page, element.kind, "", token.text, "", 1.0, True,
                                  {"shape check": why}))
                token.flag = len(flags)
                page.flags += 1


def rehyphenate(pages: list["PageDoc"], words: frozenset[str] = frozenset()) -> None:
    """Give back the hyphen of a word joined at a line end when the document has that word with its hyphen
    elsewhere ("cross-" + "section" is "cross-section" in a book that writes cross-section mid-line), unless it also
    has it without one; or, when it doesn't have it either way, when the joined word isn't in the word list `words`
    (wordlist.py) but both halves are ("north-" + "south": "northsouth" is no word, "north" and "south" are). A
    line-end hyphen is usually only the break ("com-pass"), so with no such evidence the word stays joined.

    >>> page = PageDoc(1, "text", [Element("paragraph", 0, [Token("cross-section"), Token("crosssection", hyphen=5),
    ...                Token("northsouth,", hyphen=5), Token("compass", hyphen=3)])], {})
    >>> rehyphenate([page], frozenset({"north", "south", "compass", "com", "pass"}))
    >>> [t.text for t in page.elements[0].tokens]
    ['cross-section', 'cross-section', 'north-south,', 'compass']
    """
    seen: set[str] = set()
    for page in pages:
        for element in page.elements:
            for token in element_tokens(element):
                if not token.hyphen:
                    seen.add(_bare_word(token.text))
    for page in pages:
        for element in page.elements:
            for token in element_tokens(element):
                if token.hyphen:
                    hyphenated = token.text[:token.hyphen] + "-" + token.text[token.hyphen:]
                    joined, halves = _bare_word(token.text), _bare_word(hyphenated).split("-", 1)
                    if joined not in seen and (_bare_word(hyphenated) in seen or (
                            words and joined not in words and all(h in words for h in halves))):
                        token.text = hyphenated
                    token.hyphen = 0


def _bare_word(text: str) -> str:
    return text.strip(".,;:()[]\"'\u201c\u201d\u2018\u2019").lower()


def join_broken_paragraphs(elements: list[Element]) -> list[Element]:
    """Paragraphs in reading order where one ends in the middle of a word ("hold-") and the next goes on with it
    ("ing conforming goods"): one paragraph, the word joined. A dictionary's hanging indents, a column's end and
    OCR's line heights can all start a new paragraph where the text doesn't."""
    out: list[Element] = []
    for element in elements:
        last = out[-1] if out else None
        if (last is not None and last.kind == "paragraph" and element.kind == "paragraph"
                and splits_word(last.tokens, element.tokens)):
            join_hyphen(last.tokens, element.tokens)
            continue
        out.append(element)
    return out


def _paragraphs(lines: list[list[tuple[Word, list[Token]]]], body: float) -> list[Element]:
    """Lines into headings and paragraphs. A line is a heading when its text is clearly bigger than the body text
    (1.2 times; on a scan, where there are no font sizes, a line's size is the middle height of its words, which a
    tilted scan doesn't change the way it changes the line's own box; and since specks and descenders still move
    it, only a short line, 8 words at most, can be a heading on a scan) or, short and set entirely in bold, stands
    alone; never when it starts in small letters or ends with a hyphen. A paragraph goes on while the gap to the
    next line is under 0.8 of a line height and the text size stays the same (within 10 %; 25 % on a scan)."""
    found: list[Element] = []
    for line in lines:
        words = [w for w, _t in line]
        tokens = [t for _w, ts in line for t in ts]
        if not tokens:
            continue
        top = min((w.box[1] for w in words if w.box), default=0.0)
        bottom = max((w.box[3] for w in words if w.box), default=top)
        left = min((w.box[0] for w in words if w.box), default=0.0)
        right = max((w.box[2] for w in words if w.box), default=left)
        fonts = all(w.size for w in words)
        size = statistics.median(w.size if fonts else (w.box[3] - w.box[1] if w.box else body) for w in words)
        # On a scan a heading is 2 to 8 words that don't end like a sentence ('"westerly."' closing a paragraph, a
        # lone "Fig." are not headings, however tall OCR measures them).
        plain = " ".join(t.text for t in tokens).strip()
        scan_heading = 2 <= len(tokens) <= 8 and not plain.endswith((".", ",", ";", ":", '"', "”", "'", "’"))
        heading = (size >= (1.2 if fonts else 1.3) * body and (fonts or scan_heading)) or (
            all(w.bold for w in words) and len(words) <= 10 and size >= body)
        # A line that starts in small letters or ends mid-word goes on from or into a paragraph (the first line of
        # a column, "ing the work...", measured tall): never a heading.
        heading = heading and not plain[:1].islower() and not plain.endswith("-")
        same = 0.1 if fonts else 0.25
        last = found[-1] if found else None
        if (not heading and last is not None and last.kind == "paragraph" and abs(last.size - size) <= same * size
                and top - last.box[3] <= 0.8 * (bottom - top)):
            join_hyphen(last.tokens, tokens)
            last.box = (min(last.box[0], left), last.box[1], max(last.box[2], right), bottom)
        else:
            found.append(Element("heading" if heading else "paragraph", top, tokens, size,
                                 box=(left, top, right, bottom)))
    return found


def _structure(pivot_words: list[Word], became, before, tables: list[TableGrid], body: float,
               blocks: list[Box] | None = None) -> list[Element]:
    """Headings, paragraphs and tables from the voted words. A token goes into a table cell by where its own reader saw
    it (Token.word: the pivot's word there may have been junk the vote threw out), else by where the pivot word it
    replaced was; lines and paragraphs follow the pivot's own words, whose line numbers all come from one reader (two
    readers' line numbers don't mean the same lines)."""
    placed: list[tuple[Word, list[Token]]] = []
    elements: list[Element] = []
    cells: dict[int, dict[tuple[int, int], list[Token]]] = {}
    for i, word in enumerate(pivot_words):
        tail = before[len(pivot_words)] if i == len(pivot_words) - 1 else []
        flowing = []
        for token in before[i] + became[i] + tail:
            where = token.word if token.word is not None and token.word.box else word
            n = _table_for(tables, where) if where.box else None
            spot = _cell(tables[n], where) if n is not None else None
            if spot is None:
                flowing.append(token)
            else:
                cells.setdefault(n, {}).setdefault(spot, []).append(token)
        if flowing or not (before[i] or became[i]):
            placed.append((word, flowing))
    pivot_words = [w for w, _t in placed]
    loose = [i for i, (_w, tokens) in enumerate(placed) if tokens]
    for n, table in enumerate(tables):
        width = max(len(r) for r in table.rows)
        rows = [[cells.get(n, {}).get((r, c), []) for c in range(width)] for r in range(len(table.rows))]
        elements.append(Element("table", table.box[1], rows=rows, box=table.box))
    for element in elements:
        element.block = block_of(element.box, blocks or [])
    # Paragraphs never run from one block into another (a column, the other page of a spread).
    by_block: dict[int, list[int]] = {}
    for i in loose:
        by_block.setdefault(block_of(pivot_words[i].box, blocks or []), []).append(i)
    for block, indexes in sorted(by_block.items()):
        block_words = [pivot_words[i] for i in indexes]
        lines = [[placed[indexes[k]] for k in line] for line in order_lines(block_words)]
        for element in _paragraphs(lines, body):
            element.block = block
            element.tokens = attach_signs(element.tokens)
            elements.append(element)
    return elements


def overlap(a: Box, b: Box) -> float:
    """How much two boxes overlap: the shared area over the smaller box's area (0 to 1).

    >>> overlap((0, 0, 10, 10), (5, 0, 15, 10)), overlap((0, 0, 10, 10), (20, 20, 30, 30))
    (0.5, 0.0)
    """
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])) or 1.0
    return round(w * h / smaller, 3)


def _shape(table: TableGrid) -> str:
    return f"{len(table.rows)} rows x {max((len(r) for r in table.rows), default=0)} columns"


def page_tables(readings: dict[str, PageReading], info: PageInfo,
                flags: list[Flag]) -> list[tuple[TableGrid, int | None]]:
    """The page's tables, each with the number of its review entry when its finders disagreed (see the module's
    description). A finder looked at this page when it ran on it and finds tables on its kind of page (img2table on
    scans, the others on text and mixed pages). A table at least half of them saw is kept."""
    finders = SCAN_TABLES if info.kind == "scan" else TEXT_TABLES
    looked = [e for e in STRUCTURE_TABLES if e in readings and e in finders]
    clusters: list[list[tuple[str, TableGrid]]] = []
    for engine in looked:
        for table in readings[engine].tables:
            if not table.rows:
                continue
            home = next((c for c in clusters if overlap(c[0][1].box, table.box) >= 0.5), None)
            if home is None:
                clusters.append([(engine, table)])
            elif engine not in {e for e, _t in home}:
                home.append((engine, table))
    chosen = []
    # A grid fewer than half the finders that looked saw is left out: its words stay text (one finder taking a ruled
    # box or a figure's frame for a table, where four others saw none).
    clusters = [c for c in clusters if len(c) * 2 >= len(looked)]
    for n, cluster in enumerate(clusters, start=1):
        lead_engine, lead = cluster[0]
        saw = {e: _shape(t) for e, t in cluster}
        saw.update({e: "no table here" for e in looked if e not in saw})
        agree = sum(1 for v in saw.values() if v == saw[lead_engine])
        flag_no = None
        if len(saw) > 1 and agree < len(saw):
            flag_no = len(flags) + 1
            flags.append(Flag(flag_no, info.page, f"table {n}", "", saw[lead_engine], "", round(agree / len(saw), 3),
                              False, saw))
        chosen.append((lead, flag_no))
    return chosen


_FIG_WORD = re.compile(r"^(fig\.?|figure|photo|exhibit|plate)$", re.IGNORECASE)
_FIG_NUMBER = re.compile(r"^[0-9]+[a-z]?[.:]?$|^[ivx]+[.:]?$", re.IGNORECASE)


def agreed_runs(tokens: list[Token], least: int = 3) -> list[Token]:
    """The runs of at least `least` unmarked tokens in a row: the words the readers agreed on as text, not as scraps.

    >>> got = agreed_runs([Token("x", 1), Token("Lot"), Token("2"), Token("east"), Token("ST", 2), Token("A")])
    >>> [t.text for t in got]
    ['Lot', '2', 'east']
    """
    kept: list[Token] = []
    run: list[Token] = []
    for token in [*tokens, Token("", 1)]:
        if token.flag:
            if len(run) >= least:
                kept += run
            run = []
        else:
            run.append(token)
    return kept


def split_caption(tokens: list[Token]) -> tuple[list[Token], list[Token]]:
    """A picture's own text and its caption, when the caption was read as part of it ("Fig. 6" printed inside the
    picture's box): the last "Fig."/"Figure" followed by a number, and the words after it.

    >>> rest, cap = split_caption([Token("MH-3"), Token("DETAIL"), Token("Fig."), Token("6")])
    >>> [t.text for t in rest], [t.text for t in cap]
    (['MH-3', 'DETAIL'], ['Fig.', '6'])
    """
    for i in range(len(tokens) - 2, -1, -1):
        if _FIG_WORD.match(tokens[i].text) and _FIG_NUMBER.match(tokens[i + 1].text):
            return tokens[:i], tokens[i:]
    return tokens, []


def _figures(info: PageInfo, elements: list[Element], picture_tokens: list[list[Token]]) -> list[Element]:
    """A figure element per picture, taking its caption from the paragraph just below (or above) it."""
    figures = []
    for n, box in enumerate(info.pictures):
        own, inside_caption = split_caption(picture_tokens[n] if n < len(picture_tokens) else [])
        figure = Element("figure", box[1], tokens=own, box=box, caption=inside_caption)
        if inside_caption:
            figures.append(figure)
            continue
        for element in sorted(elements, key=lambda e: abs(e.top - box[3])):
            # Turned text (no box: it's read after the page's body, wherever it was) is never a caption.
            if element.kind != "paragraph" or not element.tokens or element.box is None:
                continue
            text = " ".join(t.text for t in element.tokens)
            near = 0 <= element.top - box[3] <= CAPTION_GAP or 0 <= box[1] - element.box[3] <= CAPTION_GAP
            if near and CAPTION.match(text):
                figure.caption = element.tokens
                elements.remove(element)
                break
        figures.append(figure)
    return figures


def compose_page(info: PageInfo, results: dict[str, EngineResult], flags: list[Flag], body: float,
                 heads: list[Head] | None = None) -> PageDoc:
    readings: dict[str, PageReading] = {e: r.page(info.page) for e, r in results.items() if r.page(info.page)}
    readings = without_heads(readings, heads or [])
    stats = PageDoc(info.page, info.kind, [], {})
    scan = info.kind == "scan"
    alone = unagreed_page(readings, info.ocr_layer) if scan else None
    if alone:
        stats.notes.append(show_through(*alone))
        return stats
    # An engine that read part of the page only (the AI model's answer reached its limit) still votes; it's said.
    stats.notes += [f"{ENGINES[e].title}: {r.note.removeprefix(LASTING)}." for e, r in readings.items()
                    if e in ENGINES and r.words and r.note.startswith(LASTING)]
    tables = page_tables(readings, info, flags)
    grids = [t for t, _f in tables]
    if scan and grids:
        # Only here: on a scan without a table a reader without positions votes in its own order, and borrowed
        # positions there put a word read twice on a page ("new", "the") on the other one's line (on a phone photo,
        # half a paragraph mixed into the next: 95.7% of the right words fell to 87%).
        readings = borrow_positions(readings, info.kind)
    kind = "scan" if scan else info.kind
    # The text region: every word not on one of the pictures, and not turned (read after the body, below).
    off_pictures = {e: [w for w in r.words if not any(inside(w.center, b, 2.0) for b in info.pictures)]
                    for e, r in readings.items()}
    turned = {e: turned_words(ws) for e, ws in off_pictures.items()}
    # Only text the page's lead reader sees turned, and readers of two families or more: one reader's tall boxes (a
    # stacked equation, a drawing's labels in a scan) stay where they are, in the lines.
    first = next((e for e in (STRUCTURE_OCR if info.kind == "scan" else STRUCTURE_TEXT)
                  if off_pictures.get(e) and ENGINES[e].weight.get(info.kind)), None)
    families = {ENGINES[e].family for e, found in turned.items() if found and e in ENGINES}
    if not first or not turned.get(first) or len(families) < 2:
        turned = {e: set() for e in turned}
    text_words = {e: [w for i, w in enumerate(ws) if i not in turned[e]] for e, ws in off_pictures.items()}
    sideways = {e: [w for i, w in enumerate(ws) if i in turned[e]] for e, ws in off_pictures.items()}
    extra = {}
    if scan and info.ocr_layer:
        layer = next((e for e in STRUCTURE_TEXT if text_words.get(e)), None)
        if layer:
            extra[OWN_TEXT] = ("pdf-ocr-layer", OCR_LAYER_WEIGHT, text_words[layer])
    order = STRUCTURE_OCR if scan else STRUCTURE_TEXT
    lead = next((e for e in order if text_words.get(e) and ENGINES[e].weight.get(kind)), None)
    lead_words = [w for w in text_words.get(lead, []) if w.box]
    blocks = xy_blocks(lead_words)
    stats.spread = spine(lead_words, info.width, info.height) if scan else None
    # On a spread a reader that doesn't say where its words are read straight across both pages: it sits out.
    if scan and grids:
        # Each table is voted on by itself (_scanned_tables): the rest of the page without its words. A reader that
        # doesn't say where its words are can't be told apart there: it sits out (PdfCraft OCR's whole reading of a
        # page with a table came out as a paragraph of the table's words, above the table).
        page_words = {e: [w for w in ws if w.box and not _in_grid(w, grids)] for e, ws in text_words.items()}
        page_extra = {name: (f, wt, [w for w in ws if not _in_grid(w, grids)]) for name, (f, wt, ws) in extra.items()}
    else:
        page_words, page_extra = text_words, extra
    region = _region(page_words, kind, order, info.page, "page" if scan else "text", flags, stats, page_extra, blocks,
                     across=bool(stats.spread))
    elements: list[Element] = []
    if region:
        stats.voters["page" if scan else "text"] = region[3]
        elements = _structure(region[0], region[1], region[2], [] if scan else grids, body, blocks)
    if scan:
        elements += _scanned_tables(text_words, grids, order, info.page, flags, stats, extra, body, blocks)
    elements += _turned(sideways, kind, order, info, flags, stats)
    if region or elements:
        _mark_tables(elements, tables)
    elif scan:
        # Read and empty (a blank page) isn't unread: only an unread one makes the reading incomplete (cli).
        stats.notes.append(nothing_found_means(readings, {e for e in ENGINES if ENGINES[e].kind == "ocr"}))
    picture_tokens = []
    for n, box in enumerate(info.pictures, start=1):
        on_it = {e: [w for w in r.words if inside(w.center, box, 2.0)] for e, r in readings.items()
                 if ENGINES.get(e) and ENGINES[e].kind == "ocr"}
        picture_extra = {}
        if scan and info.ocr_layer and lead_layer(readings):
            picture_extra[OWN_TEXT] = ("pdf-ocr-layer", OCR_LAYER_WEIGHT, [
                w for w in readings[lead_layer(readings)].words if inside(w.center, box, 2.0)])
        before_flags, before_count = len(flags), stats.flags
        found = _region(on_it, "picture", STRUCTURE_OCR, info.page, f"picture {n}", flags, stats, picture_extra)
        if found:
            stats.voters[f"picture {n}"] = found[3]
            ordered = [t for i in range(len(found[0])) for t in found[2][i] + found[1][i]] + found[2][-1]
            words, caption = split_caption(ordered)
            marked = sum(1 for t in words if t.flag)
            if words and marked > len(words) / 2:
                # The readers agree on little of this picture's text (rotated labels, a hatched drawing): one note
                # and one review entry with what each read, instead of a mark on every scrap. What they did agree
                # on in runs of words (a sentence printed in it, its caption) stays.
                kept = agreed_runs(words)
                del flags[before_flags:]
                stats.flags = before_count + 1
                said = {e: " ".join(w.text for w in in_order(ws)) for e, ws in on_it.items() if ws}
                said.update({name: " ".join(w.text for w in in_order(ws)) for name, (_f, _w, ws) in
                             picture_extra.items() if ws})
                flags.append(Flag(len(flags) + 1, info.page, f"picture {n}", "", "(no agreed text)", "", 0.0, False,
                                  said))
                ordered = [*kept, Token("(the readers didn't agree on the rest of the text in this picture)"
                                        if kept else "(the readers didn't agree on the text in this picture)",
                                        len(flags)), *caption]
            picture_tokens.append(ordered)
        else:
            picture_tokens.append([])
    figures = _figures(info, elements, picture_tokens)
    for figure in figures:
        figure.block = block_of(figure.box, blocks)
    # Reading order: a spread's left page before its right, then block by block, then top to bottom.
    stats.elements = join_broken_paragraphs(sorted(elements + figures, key=lambda e: (
        bool(stats.spread and e.box and (e.box[0] + e.box[2]) / 2 > stats.spread), e.block, e.top)))
    return stats


def _turned(sideways: dict[str, list[Word]], kind: str, order: tuple[str, ...], info: PageInfo,
            flags: list[Flag], stats: PageDoc) -> list[Element]:
    """The page's turned text (turned_words), voted on as a region of its own in its own direction (turned_order): one
    paragraph after everything else on the page. Readers that place no words turned don't vote on it."""
    readings = {e: ws for e, ws in sideways.items() if ws}
    if not readings:
        return []
    found = _region(readings, kind, order, info.page, "turned text", flags, stats, word_order=turned_order)
    if not found:
        return []
    stats.voters["turned text"] = found[3]
    tokens = attach_signs([t for i in range(len(found[0])) for t in found[2][i] + found[1][i]] + found[2][-1])
    if not tokens:
        return []
    return [Element("paragraph", info.height + 1, tokens, 0.0, block=10 ** 6)]


def _in_grid(word: Word, grids: list[TableGrid]) -> bool:
    return bool(word.box) and any(inside(word.center, g.box, 1.0) for g in grids)


def _scanned_tables(text_words: dict[str, list[Word]], grids: list[TableGrid], order: tuple[str, ...], page: int,
                    flags: list[Flag], stats: PageDoc, extra: dict, body: float, blocks: list[Box]) -> list[Element]:
    """On a scan, each table voted on by itself, its words read row by row. OCR engines read a shaded or ruled table
    very differently (a row as one line or cell by cell, in different orders); lined up with the whole page, one
    engine's odd reading of a table could leave the others unable to line up there at all, and its words would stand
    alone. Within the table's box the readings are short and in the same order, so they vote word by word."""
    elements: list[Element] = []
    for n, grid in enumerate(grids, start=1):
        words = {e: [w for w in ws if _in_grid(w, [grid])] for e, ws in text_words.items()}
        table_extra = {name: (f, wt, [w for w in ws if _in_grid(w, [grid])]) for name, (f, wt, ws) in extra.items()}
        found = _region(words, "scan", order, page, f"table {n}", flags, stats, table_extra)
        if found:
            stats.voters[f"table {n}"] = found[3]
            elements += _structure(found[0], found[1], found[2], [grid], body, blocks)
    return elements


def lead_layer(readings: dict[str, PageReading]) -> str | None:
    """The text-layer reader whose reading stands for a hidden OCR layer."""
    return next((e for e in STRUCTURE_TEXT if e in readings and readings[e].words), None)


def _mark_tables(elements: list[Element], tables: list[tuple[TableGrid, int | None]]) -> None:
    """Give each table element its review entry, when its finders disagreed."""
    marks = {t.box: f for t, f in tables}
    for element in elements:
        if element.kind == "table" and element.box in marks:
            element.flag = marks[element.box]


def body_size(results: dict[str, EngineResult], ocr: bool = False) -> float:
    """The body text's size over the whole document: the most common font size of the first text-layer reader that
    has sizes; with `ocr`, the median height of the OCR structure reader's lines (what _paragraphs compares a scan's
    lines with: the middle word height of each line, then the middle of those)."""
    if not ocr:
        for engine in STRUCTURE_TEXT:
            result = results.get(engine)
            sizes = [round(w.size) for p in (result.pages if result else []) for w in p.words if w.size]
            if sizes:
                return float(statistics.mode(sizes))
        return 10.0
    for engine in STRUCTURE_OCR:
        result = results.get(engine)
        heights = []
        for page in result.pages if result else []:
            boxed = [w for w in page.words if w.box]
            heights += [statistics.median(boxed[i].box[3] - boxed[i].box[1] for i in line)
                        for line in order_lines(boxed)]
        if heights:
            return float(statistics.median(heights))
    return 10.0


def _plain(tokens: list[Token]) -> str:
    return " ".join(t.text for t in tokens if t.text).strip().lower()


def to_crop_frame(result: EngineResult, infos: list[PageInfo]) -> EngineResult:
    """An engine's reading moved from the whole sheet's frame into the crop box's (pdfinfo.py), for an engine whose
    frame is "sheet": boxes moved by the crop box's corner, words outside the crop box (printer's marks, a file name
    in the margin) dropped. A reading already in the crop box's frame, or a page without a crop box, is unchanged."""
    spec = ENGINES.get(result.engine)
    if not spec or spec.frame != "sheet":
        return result
    by_page = {i.page: i for i in infos}

    def move(box):
        return None if box is None else (box[0] - dx, box[1] - dy, box[2] - dx, box[3] - dy)

    for page in result.pages:
        info = by_page.get(page.page)
        if not info:
            continue
        if info.crop == (0.0, 0.0) and (page.width, page.height) == (info.width, info.height):
            continue
        dx, dy = info.crop
        kept = []
        for word in page.words:
            if word.box:
                word.box = move(word.box)
                cx, cy = (word.box[0] + word.box[2]) / 2, (word.box[1] + word.box[3]) / 2
                if not (0 <= cx <= info.width and 0 <= cy <= info.height):
                    continue
            kept.append(word)
        page.words = kept
        for table in page.tables:
            table.box = move(table.box)
            table.rows = [[move(c) for c in row] for row in table.rows]
        for picture in page.pictures:
            picture["box"] = move(tuple(picture["box"]))
        page.width, page.height = info.width, info.height
    return result


def vocabulary(results: dict[str, EngineResult]) -> dict[str, int]:
    """How often each word (normalized, without punctuation around it, lowercase) occurs in all the engines' readings
    of the document: align.familiar uses it to choose between spellings that differ only in spacing."""
    counts: dict[str, int] = {}
    for result in results.values():
        for page in result.pages:
            for word in page.words:
                for piece in normalize_text(word.text).split():
                    key = align._bare(piece).lower()
                    counts[key] = counts.get(key, 0) + 1
    return counts


# --- a font whose text map is broken ---------------------------------------------------------------------------------
# A font can map its glyphs to the wrong characters: a math font storing "(" as "1" and ")" as "2", so "(317°17'00")"
# reads "1317°17'00"2" in every text reader alike, and "δW" reads "dW". The page looks right; its text doesn't. Each
# font is checked against the page's picture: a word the text layer has in it, where FONT_OCR or more OCR families
# read the same thing there (and no other reading there has two families behind it), is a check. A font whose words they contradict FONT_WRONG times or more, and in
# FONT_SHARE of its checks or more, is distrusted: its words are marked (align.DISTRUSTED) in every text reader that
# says where its words are, so the OCR readings decide them, as where a glyph has no character at all. A sound font
# agrees with OCR all but rarely (a body font on 400 pages of a textbook: a handful of words in thousands).
FONT_OCR = 3
FONT_WRONG = 3
FONT_SHARE = 0.25
FONT_READER = "pdfplumber"        # the text reader that says which fonts a word is set in
FONT_CHECKABLE = re.compile(r"^[\x21-\x7e°]+$")   # a word of plain characters (and degree signs), as compared


BAND = 20.0                       # points: a page's words are looked up by the strip of the page they're in


def _by_height(words: list[Word]) -> dict[int, list[tuple[int, Word]]]:
    """A page's words that say where they are, by strip (BAND), each with its place in the reading's order. Each word
    of a page was measured against every OCR word of it before: on a dense page, millions of comparisons."""
    strips: dict[int, list[tuple[int, Word]]] = {}
    for n, word in enumerate(words):
        if word.box:
            strips.setdefault(int(word.center[1] // BAND), []).append((n, word))
    return strips


def font_checks(results: dict[str, EngineResult], infos: list[PageInfo]) -> dict[str, tuple[int, int, list[str]]]:
    """For each font: (words checked, words the OCR readings contradicted, a few of those, "text / OCR")."""
    reader = results.get(FONT_READER)
    if reader is None:
        return {}
    kinds = {i.page: i.kind for i in infos}
    families: dict[str, str] = {}                     # the first OCR engine of each family, in the registry's order
    for engine in results:
        if engine in ENGINES and ENGINES[engine].kind == "ocr":
            families.setdefault(ENGINES[engine].family, engine)
    found: dict[str, list] = {}
    for page in reader.pages:
        if kinds.get(page.page) == "scan":
            continue
        ocr_pages = [results[e].page(page.page) for e in families.values()]
        ocr_words = [_by_height(p.words) for p in ocr_pages if p is not None and not p.note]
        for word in page.words:
            # A word with a letter or sign OCR can't read (φ, λ, ∫) says nothing against its font: a broken map
            # shows ordinary characters ("1" for "(", "d" for "δ"), a sound symbol font the real ones OCR misreads.
            if not word.box or not word.fonts or not FONT_CHECKABLE.match(normalize_text(word.text)):
                continue
            seen: dict[str, int] = {}
            bands = range(int((word.box[1] - 1.0) // BAND), int((word.box[3] + 1.0) // BAND) + 1)
            for words in ocr_words:
                near = sorted((item for band in bands for item in words.get(band, ())), key=lambda item: item[0])
                inside_it = [normalize_text(w.text) for _n, w in near if inside(w.center, word.box, 1.0)]
                if inside_it:
                    key = align._key(inside_it)
                    seen[key] = seen.get(key, 0) + 1
            # A clear majority of the OCR families: FONT_OCR or more read it alike, no other reading has two behind it.
            ocr_key = max(seen, key=seen.get) if seen else ""
            if not seen or seen[ocr_key] < FONT_OCR or any(n > 1 for k, n in seen.items() if k != ocr_key):
                continue
            wrong = ocr_key != align._key([normalize_text(word.text)])
            for font in word.fonts:
                entry = found.setdefault(font, [0, 0, []])
                entry[0] += 1
                if wrong:
                    entry[1] += 1
                    if len(entry[2]) < 5:
                        entry[2].append(f"{word.text} / {ocr_key}")
    return {font: (n, wrong, examples) for font, (n, wrong, examples) in found.items()}


def distrusted_fonts(checks: dict[str, tuple[int, int, list[str]]]) -> list[str]:
    """The fonts whose text the picture contradicts too often (see FONT_WRONG and FONT_SHARE).

    >>> distrusted_fonts({"Times": (4000, 6, []), "MathPi": (40, 22, []), "Small": (4, 2, [])})
    ['MathPi']
    """
    return sorted(font for font, (n, wrong, _examples) in checks.items()
                  if wrong >= FONT_WRONG and wrong >= FONT_SHARE * n)


def mark_distrusted(results: dict[str, EngineResult], infos: list[PageInfo], fonts: list[str]) -> int:
    """Mark the words set in a distrusted font, in every text reader that says where its words are: the font reader's
    own by their fonts, the others' by lying in one of those words' places. Returns how many of the font reader's
    words were marked."""
    reader = results.get(FONT_READER)
    if reader is None or not fonts:
        return 0
    kinds = {i.page: i.kind for i in infos}
    wanted, marked = set(fonts), 0
    for page in reader.pages:
        if kinds.get(page.page) == "scan":
            continue
        places = [w.box for w in page.words if w.box and wanted & set(w.fonts)]
        if not places:
            continue
        marked += len(places)
        for engine, result in results.items():
            if engine not in ENGINES or ENGINES[engine].kind != "text":
                continue
            other = result.page(page.page)
            for word in other.words if other else []:
                if word.box and any(inside(word.center, box, 0.5) for box in places):
                    word.text = align.DISTRUSTED + word.text.lstrip(align.DISTRUSTED)
    return marked


def compose(results: dict[str, EngineResult], infos: list[PageInfo], title: str, source: str,
            fallback: str = "") -> Document:
    """The whole document: every page composed, and the heading sizes (largest first) for their levels.

    The title is the PDF's own (`title`) or, without one, the biggest heading on the first page, or `fallback` (the
    file's name). A heading that is the title becomes the title element, shown once as the document's "#"."""
    # In the registry's order, not the order the engines finished in: where two spellings tie on everything else,
    # the vote's last tie-break is the voters' order, and a reading mustn't change with which engine was quicker.
    rank = {name: n for n, name in enumerate(ENGINES)}
    usable = {e: to_crop_frame(results[e], infos) for e in sorted(results, key=lambda e: (rank.get(e, len(rank)), e))
              if not results[e].problem}
    for result in usable.values():
        for page in result.pages:
            for word in page.words:
                word.text = printed(word.text)
    flags: list[Flag] = []
    bodies = (body_size(usable), body_size(usable, ocr=True))
    align.VOCABULARY.clear()
    align.VOCABULARY.update(vocabulary(usable))
    checks = font_checks(usable, infos)
    distrusted = distrusted_fonts(checks)
    mark_distrusted(usable, infos, distrusted)
    known = wordlist.words()
    align.WORDS = known
    try:
        heads = running_heads(usable, infos)
        pages = [compose_page(info, usable, flags, bodies[1] if info.kind == "scan" else bodies[0],
                              heads.get(info.page)) for info in infos]
    finally:
        align.VOCABULARY.clear()
        align.WORDS = frozenset()
    rehyphenate(pages, known)
    mark_misreads(pages, flags)
    first_height = infos[0].height if infos else 0.0
    headings = [e for p in pages[:1] for e in p.elements if e.kind == "heading" and _plain(e.tokens)
                and e.box and e.box[1] <= 0.25 * first_height]
    if not title and headings:
        title = " ".join(t.text for t in max(headings, key=lambda e: e.size).tokens if t.text)
    for page in pages:
        for element in page.elements:
            if element.kind == "heading" and _plain(element.tokens) == title.strip().lower():
                element.kind = "title"
    return Document(title or fallback, source, pages, flags, results,
                    heading_levels([e.size for p in pages for e in p.elements if e.kind == "heading"]),
                    [(font, *checks[font]) for font in distrusted])


def heading_levels(sizes: list[float]) -> list[float]:
    """The sizes that start each heading level, largest first: sizes within 15 % of a level's first size share it
    (OCR measures the same heading style a little differently on every page).

    >>> heading_levels([14, 20, 13.2, 11.5, 14.4])
    [20, 14.4, 11.5]
    """
    levels: list[float] = []
    for size in sorted(sizes, reverse=True):
        if not levels or size < levels[-1] / 1.15:
            levels.append(size)
    return levels


def level_of(levels: list[float], size: float) -> int:
    """Which level (0 = the largest) a heading of `size` is on."""
    for n, head in enumerate(levels):
        if size >= head / 1.15:
            return n
    return len(levels)
