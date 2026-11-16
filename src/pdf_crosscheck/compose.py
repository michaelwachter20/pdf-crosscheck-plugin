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
Camelot and Tabula on text pages, img2table on scans. Grids that cover the same place (overlapping by half) are one
table; its grid is the first finder's in that order, and when the finders that looked disagree on its number of
rows and columns, or some saw no table there, the table is marked and the review says what each saw. The words in
its cells are still voted on, word by word, like any other.

**Pictures** are described by their size, caption, the text in them, and a describe engine's sentence (Florence-2).

Known limits for now: columns are read across (line by line over the whole width).
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field

from . import align
from .engines import ENGINES, SCAN_TABLES, STRUCTURE_OCR, STRUCTURE_TABLES, STRUCTURE_TEXT, TEXT_TABLES
from .model import Box, EngineResult, PageReading, TableGrid, Word, inside
from .pdfinfo import PageInfo

CAPTION = re.compile(r"^(figure|fig\.|photo|exhibit|detail|plate|image)\b", re.IGNORECASE)
CAPTION_GAP = 30.0          # points between a picture and its caption, at most
OCR_LAYER_WEIGHT = 0.6      # a hidden OCR layer's vote, against 1.0 for each fresh OCR engine on a scan
OWN_TEXT = "the PDF's own text"


@dataclass
class Token:
    text: str
    flag: int | None = None            # the number of the review entry this word belongs to
    word: Word | None = None           # the chosen reader's own word, when it knows where it is: the token goes there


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
    description: str = ""              # a picture's, written by a describe engine (Florence-2)
    block: int = 0                     # which block of the page it's in (the reading order: block, then top)
    flag: int | None = None            # a table whose finders disagreed: its review entry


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
        return sorted(groups, key=lambda g: (words[g[0]].box[1], words[g[0]].box[0]))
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


def xy_blocks(words: list[Word], depth: int = 0) -> list[Box]:
    """The page's blocks in reading order: a recursive XY-cut. Where an empty vertical strip runs the whole height of
    the words (a gutter between columns, a book's spine), they're cut left and right; else where an empty horizontal
    strip runs their whole width and is wider than a line's gap, top and bottom; the wider strip goes first. A strip
    counts when it's at least twice the usual word height wide (vertical) or one and a half (horizontal).

    >>> left = [Word(w, (x, y, x + 40, y + 10)) for y in (0, 15, 30) for w, x in (("a", 0), ("b", 50))]
    >>> right = [Word("c", (x, y, x + 40, y + 10)) for y in (0, 15, 30) for x in (200, 250)]
    >>> xy_blocks(left + right)
    [(0, 0, 90, 40), (200, 0, 290, 40)]
    """
    boxes = [w.box for w in words if w.box]
    if not boxes:
        return []
    whole = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
    if depth > 12 or len(boxes) < 4:
        return [whole]
    height = statistics.median(b[3] - b[1] for b in boxes) or 1.0

    def widest_gap(spans: list[tuple[float, float]]) -> tuple[float, float]:
        spans = sorted(spans)
        best, reach = (0.0, 0.0), spans[0][1]
        for start, end in spans[1:]:
            if start - reach > best[1] - best[0]:
                best = (reach, start)
            reach = max(reach, end)
        return best

    v = widest_gap([(b[0], b[2]) for b in boxes])
    h = widest_gap([(b[1], b[3]) for b in boxes])
    v_ok = v[1] - v[0] >= 2.0 * height
    h_ok = h[1] - h[0] >= 1.5 * height
    if v_ok and (not h_ok or v[1] - v[0] >= h[1] - h[0]):
        cut, axis = (v[0] + v[1]) / 2, 0
    elif h_ok:
        cut, axis = (h[0] + h[1]) / 2, 1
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
            extra: dict[str, tuple[str, float, list[Word]]] | None = None) -> list[tuple[str, align.Voter, list[Word]]]:
    """Every engine that votes on this kind of region, its words in the page's order. `extra` adds voters that aren't
    engines ({name: (family, weight, words)}: a hidden OCR layer)."""
    found = []
    entries = [(e, ENGINES[e].family, ENGINES[e].weight.get(kind), w) for e, w in readings.items() if e in ENGINES]
    entries += [(name, family, weight, words) for name, (family, weight, words) in (extra or {}).items()]
    for engine, family, weight, words in entries:
        if weight is None or not words:
            continue
        ordered = in_order(words, blocks)
        placed = all(w.box for w in words)
        found.append((engine, align.Voter(engine, family, weight, [w.text for w in ordered], placed=placed), ordered))
    return found


def _region(readings: dict[str, list[Word]], kind: str, order: tuple[str, ...], page: int, label: str,
            flags: list[Flag], stats: PageDoc, extra: dict | None = None, blocks: list[Box] | None = None,
            across: bool = False):
    """Vote on one region, in the order of `blocks` (see xy_blocks). Returns (the pivot's words in order, the tokens
    each pivot word became, tokens to put before each pivot word, the engines that voted) or None when nobody read
    anything here."""
    voters = _voters(readings, kind, blocks, extra)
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


def join_hyphen(tokens: list[Token], following: list[Token]) -> None:
    """Add the next line's tokens to a paragraph's, joining a word the line break split ("com-" + "pass" ->
    "compass"): the line ends in a letter and a hyphen and the next line starts with a lowercase letter. The joined
    word keeps either half's review mark.

    >>> ts = [Token("in"), Token("com-")]; join_hyphen(ts, [Token("pass"), Token("direction")]); [t.text for t in ts]
    ['in', 'compass', 'direction']
    >>> ts = [Token("STA")]; join_hyphen(ts, [Token("12+50")]); [t.text for t in ts]
    ['STA', '12+50']
    """
    if (tokens and following and len(tokens[-1].text) > 2 and tokens[-1].text.endswith("-")
            and tokens[-1].text[-2].isalpha() and following[0].text[:1].islower()):
        last, first = tokens[-1], following[0]
        tokens[-1] = Token(last.text[:-1] + first.text, last.flag or first.flag, last.word)
        following = following[1:]
    tokens.extend(following)


def _paragraphs(lines: list[list[tuple[Word, list[Token]]]], body: float) -> list[Element]:
    """Lines into headings and paragraphs. A line is a heading when its text is clearly bigger than the body text
    (1.2 times; on a scan, where there are no font sizes, a line's size is the middle height of its words, which a
    tilted scan doesn't change the way it changes the line's own box; and since specks and descenders still move
    it, only a short line, 8 words at most, can be a heading on a scan) or, short and set entirely in bold, stands
    alone. A paragraph goes on while the gap to the next line is under 0.8 of a line height and the text size stays
    the same (within 10 %; 25 % on a scan)."""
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
    scans, the others on text and mixed pages)."""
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


def _describe(readings: dict[str, PageReading], box: Box) -> str:
    """What the engines say about the picture in `box`: a describe engine's sentence first (Florence-2), then any
    other engine's note (Docling's kind of picture), joined; "" when none said anything."""
    said = []
    for engine, reading in sorted(readings.items(), key=lambda er: ENGINES.get(er[0]) is None or
                                  ENGINES[er[0]].kind != "describe"):
        for picture in reading.pictures:
            if overlap(tuple(picture["box"]), box) >= 0.6 and picture.get("text") and picture["text"] not in said:
                said.append(picture["text"])
    return " ".join(said)


_FIG_WORD = re.compile(r"^(fig\.?|figure|photo|exhibit|plate)$", re.IGNORECASE)
_FIG_NUMBER = re.compile(r"^[0-9]+[a-z]?[.:]?$|^[ivx]+[.:]?$", re.IGNORECASE)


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


def _figures(info: PageInfo, elements: list[Element], picture_tokens: list[list[Token]],
             readings: dict[str, PageReading] | None = None) -> list[Element]:
    """A figure element per picture, taking its caption from the paragraph just below (or above) it."""
    figures = []
    for n, box in enumerate(info.pictures):
        own, inside_caption = split_caption(picture_tokens[n] if n < len(picture_tokens) else [])
        figure = Element("figure", box[1], tokens=own, box=box, caption=inside_caption,
                         description=_describe(readings or {}, box))
        if inside_caption:
            figures.append(figure)
            continue
        for element in sorted(elements, key=lambda e: abs(e.top - box[3])):
            if element.kind != "paragraph" or not element.tokens:
                continue
            text = " ".join(t.text for t in element.tokens)
            near = 0 <= element.top - box[3] <= CAPTION_GAP or 0 <= box[1] - element.box[3] <= CAPTION_GAP
            if near and CAPTION.match(text):
                figure.caption = element.tokens
                elements.remove(element)
                break
        figures.append(figure)
    return figures


def compose_page(info: PageInfo, results: dict[str, EngineResult], flags: list[Flag], body: float) -> PageDoc:
    readings: dict[str, PageReading] = {e: r.page(info.page) for e, r in results.items() if r.page(info.page)}
    stats = PageDoc(info.page, info.kind, [], {})
    tables = page_tables(readings, info, flags)
    grids = [t for t, _f in tables]
    scan = info.kind == "scan"
    kind = "scan" if scan else info.kind
    # The text region: every word not on one of the pictures.
    text_words = {e: [w for w in r.words if not any(inside(w.center, b, 2.0) for b in info.pictures)]
                  for e, r in readings.items()}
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
    region = _region(text_words, kind, order, info.page, "page" if scan else "text", flags, stats, extra, blocks,
                     across=bool(stats.spread))
    elements: list[Element] = []
    if region:
        stats.voters["page" if scan else "text"] = region[3]
        elements = _structure(region[0], region[1], region[2], grids, body, blocks)
        _mark_tables(elements, tables)
    elif scan:
        stats.notes.append("No engine could read this page.")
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
                # and one review entry with what each read, instead of a mark on every scrap.
                del flags[before_flags:]
                stats.flags = before_count + 1
                said = {e: " ".join(w.text for w in in_order(ws)) for e, ws in on_it.items() if ws}
                said.update({name: " ".join(w.text for w in in_order(ws)) for name, (_f, _w, ws) in
                             picture_extra.items() if ws})
                flags.append(Flag(len(flags) + 1, info.page, f"picture {n}", "", "(no agreed text)", "", 0.0, False,
                                  said))
                ordered = [Token("(the readers didn't agree on the text in this picture)", len(flags)), *caption]
            picture_tokens.append(ordered)
        else:
            picture_tokens.append([])
    figures = _figures(info, elements, picture_tokens, readings)
    for figure in figures:
        figure.block = block_of(figure.box, blocks)
    # Reading order: a spread's left page before its right, then block by block, then top to bottom.
    stats.elements = sorted(elements + figures, key=lambda e: (
        bool(stats.spread and e.box and (e.box[0] + e.box[2]) / 2 > stats.spread), e.block, e.top))
    return stats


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


def compose(results: dict[str, EngineResult], infos: list[PageInfo], title: str, source: str,
            fallback: str = "") -> Document:
    """The whole document: every page composed, and the heading sizes (largest first) for their levels.

    The title is the PDF's own (`title`) or, without one, the biggest heading on the first page, or `fallback` (the
    file's name). A heading that is the title becomes the title element, shown once as the document's "#"."""
    usable = {e: r for e, r in results.items() if not r.problem}
    flags: list[Flag] = []
    bodies = (body_size(usable), body_size(usable, ocr=True))
    pages = [compose_page(info, usable, flags, bodies[1] if info.kind == "scan" else bodies[0]) for info in infos]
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
                    heading_levels([e.size for p in pages for e in p.elements if e.kind == "heading"]))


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
