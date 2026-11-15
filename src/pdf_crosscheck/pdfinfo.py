"""Sorting each page before anything is compared: what kind of page it is decides who votes on it.

- **text**: a real text layer (a PDF printed from Word or CAD). The text-layer readers vote; OCR votes lightly, so it
  can't outvote a clean text layer but still shows when one is broken.
- **scan**: no usable text layer (a scanned book, a photo of a page, or a text layer that is mostly garbage, see
  tokens.garbled). Only OCR engines vote.
- **mixed**: a text layer plus pictures without text in them (a spec page with a scanned detail pasted in). The text
  is voted on as on a text page; the pictures' own text by the OCR engines alone, and it goes with the picture.

`pictures` are the page's images large enough to matter (2 % of the page or more) that hold no text-layer characters:
those are the regions OCR has to read on its own.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import tokens
from .model import Box

MIN_TEXT_CHARS = 30          # fewer readable characters than this on a page: it's a scan
GARBLED_LIMIT = 0.2          # more than this share of unreadable characters: the text layer isn't trusted
PICTURE_SHARE = 0.02         # a picture smaller than this share of the page is a logo or a bullet: ignored
PICTURE_MAX_CHARS = 5        # a picture with more text-layer characters on it than this already has its text


@dataclass
class PageInfo:
    page: int
    width: float
    height: float
    kind: str                         # text, scan or mixed
    chars: int                        # readable text-layer characters
    garbled: float
    pictures: list[Box] = field(default_factory=list)


def page_count(pdf: Path) -> int:
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(pdf))
    try:
        return len(doc)
    finally:
        doc.close()


def title(pdf: Path) -> str:
    """The PDF's own title, when it has a real one ("" otherwise: Word's "Microsoft Word - x.docx" isn't one)."""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(pdf))
    try:
        found = str(doc.get_metadata_dict().get("Title") or "").strip()
    finally:
        doc.close()
    return "" if found.lower().startswith(("microsoft word -", "untitled")) else found


def classify(pdf: Path, pages: list[int] | None = None) -> list[PageInfo]:
    """Sort the given pages (all when None), from pdfplumber's characters and images."""
    import pdfplumber

    found = []
    with pdfplumber.open(str(pdf)) as doc:
        wanted = pages or list(range(1, len(doc.pages) + 1))
        for number in wanted:
            page = doc.pages[number - 1]
            text = "".join(c.get("text", "") for c in page.chars)
            bad = tokens.garbled(text)
            readable = sum(1 for c in text if not c.isspace()) if bad < GARBLED_LIMIT else 0
            area = float(page.width) * float(page.height)
            pictures = []
            for image in page.images:
                box = (float(image["x0"]), float(image["top"]), float(image["x1"]), float(image["bottom"]))
                if (box[2] - box[0]) * (box[3] - box[1]) < PICTURE_SHARE * area:
                    continue
                on_it = sum(1 for c in page.chars if box[0] <= (c["x0"] + c["x1"]) / 2 <= box[2]
                            and box[1] <= (c["top"] + c["bottom"]) / 2 <= box[3])
                if on_it <= PICTURE_MAX_CHARS:
                    pictures.append(box)
            kind = "scan" if readable < MIN_TEXT_CHARS else ("mixed" if pictures else "text")
            found.append(PageInfo(number, float(page.width), float(page.height), kind, readable, round(bad, 3),
                                  pictures))
    return found


def save(infos: list[PageInfo], path: Path) -> None:
    path.write_text(json.dumps([asdict(i) for i in infos]), encoding="utf-8")


def load(path: Path) -> list[PageInfo]:
    return [PageInfo(**{**d, "pictures": [tuple(b) for b in d["pictures"]]})
            for d in json.loads(path.read_text(encoding="utf-8"))]


def parse_pages(text: str, count: int) -> list[int]:
    """Pages as written by a person ("1-3,7", "all" or empty for every page), checked against `count`.

    >>> parse_pages("1-3, 7", 10), parse_pages("", 3)
    ([1, 2, 3, 7], [1, 2, 3])
    """
    text = (text or "").strip().lower()
    if text in ("", "all"):
        return list(range(1, count + 1))
    pages: set[int] = set()
    for part in text.replace(" ", "").split(","):
        first, _, last = part.partition("-")
        low, high = int(first), int(last or first)
        if not 1 <= low <= high <= count:
            raise ValueError(f"Pages {part} aren't in this PDF (it has {count}).")
        pages.update(range(low, high + 1))
    return sorted(pages)
