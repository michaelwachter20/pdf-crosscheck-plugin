"""From every engine's reading to one document: per page, the regions voted on, then headings, paragraphs, tables and
pictures built around the voted words.

**Regions.** A text or mixed page has its text region, voted on by every engine (OCR lightly, engines/__init__.py),
and on a mixed page one region per picture, voted on by the OCR engines alone: text inside a scanned detail has no
text layer, so text-layer readers have no say there, and what is read goes with the picture. A scan is one region
of OCR engines.

**Order.** Readers list words in different orders (columns, tables, headers). Every reader that knows where its words
are is put in the same order first, line by line from the top (order_lines), so that lining them up compares the
same words. A reader without positions (PdfCraft) keeps its own order.

**Structure** comes from the *pivot*, the first reader of engines.STRUCTURE_TEXT (or STRUCTURE_OCR on a scan) that
read the region; the other readers only vote on its words. Each pivot word keeps its box, so the voted words land
where the pivot's word was: in a table cell, a heading, a paragraph. Words the pivot missed that the vote kept go
right after the pivot word before them.

Known limits for now: columns are read across (line by line over the whole width); tables are found on text pages
only (pdfplumber's ruled tables); a picture is described by its size, caption and the text in it.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field

from . import align
from .engines import ENGINES, STRUCTURE_OCR, STRUCTURE_TEXT
from .model import Box, EngineResult, PageReading, TableGrid, Word, inside
from .pdfinfo import PageInfo

CAPTION = re.compile(r"^(figure|fig\.|photo|exhibit|detail|plate|image)\b", re.IGNORECASE)
CAPTION_GAP = 30.0          # points between a picture and its caption, at most


@dataclass
class Token:
    text: str
    flag: int | None = None            # the number of the review entry this word belongs to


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
    """The words' indexes grouped into lines, top to bottom, each line left to right. A word joins a line when it
    overlaps the line's height by half its own (or the line's) height; words without a box keep their order, one line
    per engine line number.

    >>> ws = [Word("b", (50, 10, 60, 20)), Word("c", (10, 30, 20, 40)), Word("a", (10, 11, 20, 21))]
    >>> order_lines(ws)
    [[2, 0], [1]]
    """
    if not words or any(w.box is None for w in words):
        lines: dict[int, list[int]] = {}
        for i, w in enumerate(words):
            lines.setdefault(w.line or 0, []).append(i)
        return [lines[k] for k in sorted(lines)]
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


def in_order(words: list[Word]) -> list[Word]:
    return [words[i] for line in order_lines(words) for i in line]


# --- one region ------------------------------------------------------------------------------------------------------

def _voters(readings: dict[str, list[Word]], kind: str) -> list[tuple[str, align.Voter, list[Word]]]:
    found = []
    for engine, words in readings.items():
        spec = ENGINES.get(engine)
        if spec is None or kind not in spec.weight or not words:
            continue
        ordered = in_order(words)
        placed = all(w.box for w in words)
        found.append((engine, align.Voter(engine, spec.family, spec.weight[kind], [w.text for w in ordered],
                                          placed=placed), ordered))
    return found


def _region(readings: dict[str, list[Word]], kind: str, order: tuple[str, ...], page: int, label: str,
            flags: list[Flag], stats: PageDoc):
    """Vote on one region. Returns (the pivot's words in order, the tokens each pivot word became, tokens to put before
    each pivot word, the engines that voted) or None when nobody read anything here."""
    voters = _voters(readings, kind)
    if not voters:
        return None
    thin = align.abstaining([v for _e, v, _w in voters])
    ranked = [e for e in order if e in {x[0] for x in voters} and e not in thin]
    pivot_name = ranked[0] if ranked else max(voters, key=lambda x: len(x[2]))[0]
    pivot_words = next(w for e, _v, w in voters if e == pivot_name)
    pivot_voter = next(v for e, v, _w in voters if e == pivot_name)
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
        tokens = [Token(t, flag_no) for t in seg.chosen] or ([Token("", flag_no)] if flag_no else [])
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
        fonts = all(w.size for w in words)
        size = statistics.median(w.size if fonts else (w.box[3] - w.box[1] if w.box else body) for w in words)
        heading = (size >= 1.2 * body and (fonts or len(tokens) <= 8)) or (
            all(w.bold for w in words) and len(words) <= 10 and size >= body)
        same = 0.1 if fonts else 0.25
        last = found[-1] if found else None
        if (not heading and last is not None and last.kind == "paragraph" and abs(last.size - size) <= same * size
                and top - last.box[3] <= 0.8 * (bottom - top)):
            last.tokens += tokens
            last.box = (last.box[0], last.box[1], last.box[2], bottom)
        else:
            found.append(Element("heading" if heading else "paragraph", top, tokens, size, box=(0, top, 0, bottom)))
    return found


def _structure(pivot_words: list[Word], became, before, tables: list[TableGrid], body: float) -> list[Element]:
    """Headings, paragraphs and tables from the pivot's words and what each became."""
    placed: list[tuple[Word, list[Token]]] = [(w, before[i] + became[i]) for i, w in enumerate(pivot_words)]
    if before[len(pivot_words)] and placed:
        placed[-1] = (placed[-1][0], placed[-1][1] + before[len(pivot_words)])
    elements: list[Element] = []
    cells: dict[int, dict[tuple[int, int], list[Token]]] = {}
    loose: list[int] = []
    for i, (word, tokens) in enumerate(placed):
        n = _table_for(tables, word) if word.box else None
        spot = _cell(tables[n], word) if n is not None else None
        if spot is None:
            loose.append(i)
        else:
            cells.setdefault(n, {}).setdefault(spot, []).extend(tokens)
    for n, table in enumerate(tables):
        width = max(len(r) for r in table.rows)
        rows = [[cells.get(n, {}).get((r, c), []) for c in range(width)] for r in range(len(table.rows))]
        elements.append(Element("table", table.box[1], rows=rows, box=table.box))
    loose_words = [pivot_words[i] for i in loose]
    lines = [[placed[loose[k]] for k in line] for line in order_lines(loose_words)]
    elements += _paragraphs(lines, body)
    return elements


def _figures(info: PageInfo, elements: list[Element], picture_tokens: list[list[Token]]) -> list[Element]:
    """A figure element per picture, taking its caption from the paragraph just below (or above) it."""
    figures = []
    for n, box in enumerate(info.pictures):
        figure = Element("figure", box[1], tokens=picture_tokens[n] if n < len(picture_tokens) else [], box=box)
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
    pdfplumber_tables = readings["pdfplumber"].tables if "pdfplumber" in readings else []
    if info.kind == "scan":
        region = _region({e: r.words for e, r in readings.items()}, "scan", STRUCTURE_OCR, info.page, "page", flags,
                         stats)
        if region:
            stats.voters["page"] = region[3]
            stats.elements = _structure(region[0], region[1], region[2], [], body)
        else:
            stats.notes.append("No engine could read this page.")
        return stats
    # The text region: every word not on one of the pictures.
    text_words = {e: [w for w in r.words if not any(inside(w.center, b, 2.0) for b in info.pictures)]
                  for e, r in readings.items()}
    region = _region(text_words, info.kind, STRUCTURE_TEXT, info.page, "text", flags, stats)
    elements: list[Element] = []
    if region:
        stats.voters["text"] = region[3]
        elements = _structure(region[0], region[1], region[2], pdfplumber_tables, body)
    picture_tokens = []
    for n, box in enumerate(info.pictures, start=1):
        on_it = {e: [w for w in r.words if inside(w.center, box, 2.0)] for e, r in readings.items()
                 if ENGINES.get(e) and ENGINES[e].kind == "ocr"}
        found = _region(on_it, "picture", STRUCTURE_OCR, info.page, f"picture {n}", flags, stats)
        if found:
            stats.voters[f"picture {n}"] = found[3]
            ordered = [t for i in range(len(found[0])) for t in found[2][i] + found[1][i]] + found[2][-1]
            picture_tokens.append(ordered)
        else:
            picture_tokens.append([])
    stats.elements = sorted(elements + _figures(info, elements, picture_tokens), key=lambda e: e.top)
    return stats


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
    headings = [e for p in pages[:1] for e in p.elements if e.kind == "heading" and _plain(e.tokens)]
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
