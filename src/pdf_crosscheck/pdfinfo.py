"""Sorting each page before anything is compared: what kind of page it is decides who votes on it.

- **text**: a real text layer (a PDF printed from Word or CAD). The text-layer readers vote; OCR votes lightly, so it
  can't outvote a clean text layer but still shows when one is broken.
- **scan**: no usable text layer (a scanned book, a photo of a page, or a text layer that is mostly garbage, see
  tokens.garbled). Only OCR engines vote.
- **mixed**: a text layer plus pictures without text in them (a spec page with a scanned detail pasted in). The text
  is voted on as on a text page; the pictures' own text by the OCR engines alone, and it goes with the picture.

**The page's frame** is its crop box, the part a viewer shows (a printed book's PDF often has a larger sheet around
it, with printer's marks and a file name in the margin): `width` and `height` are the crop box's, and every box here
and in compose.py counts from its top left corner. `crop` is where that corner is on the whole sheet; engines that
measure from the sheet are moved by it (engines.Engine.frame), and their words outside the crop box are dropped.

`pictures` are the page's images large enough to matter (2 % of the page or more) that hold no text-layer characters:
those are the regions OCR has to read on its own.

**A page scanned turned** (sideways, or upside down) is turned upright before anything reads it: `orientation` asks
Tesseract's orientation detection (OSD) how far each scanned page must turn, and `turn_pages` adds that to the page's
/Rotate in the working copy (never in the PDF asked for). Every engine then reads the page upright, in one frame.

**A scan with a hidden OCR layer** (a scanner's or someone's OCR saved as invisible text over the page picture: what
you select and copy, often poorly read) is a scan: a picture covers most of the page and nearly all its text is
invisible (PDFium's text render mode 3). Every text-layer reader would only read that same old OCR back, ten times,
so the page is voted on by the OCR engines, and the old layer gets one vote of its own (`ocr_layer`, compose.py).
Its pictures are the images on top of the page picture, whatever invisible text lies over them.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import frames, tokens
from .model import Box

MIN_TEXT_CHARS = 30          # fewer readable characters than this on a page: it's a scan
GARBLED_LIMIT = 0.2          # more than this share of unreadable characters: the text layer isn't trusted
PAGE_PICTURE = 0.7           # a picture covering this share of the page (or more) is the page itself: a scan
HIDDEN_SHARE = 0.8           # this share of the text invisible, over a page picture: a hidden OCR layer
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
    ocr_layer: bool = False           # a scan with an invisible OCR layer over it (see above)
    crop: tuple[float, float] = (0.0, 0.0)   # the crop box's top left corner on the whole sheet (see above)


def hidden_share(pdf: Path, number: int) -> float:
    """The share of the page's text objects that are invisible (render mode 3), 0 to 1 (0 with no text)."""
    import pypdfium2 as pdfium
    import pypdfium2.raw as raw

    doc = pdfium.PdfDocument(str(pdf))
    try:
        page = doc[number - 1]
        total = hidden = 0
        for obj in page.get_objects(filter=[raw.FPDF_PAGEOBJ_TEXT], max_depth=4):
            total += 1
            hidden += raw.FPDFTextObj_GetTextRenderMode(obj.raw) == 3
        page.close()
    finally:
        doc.close()
    return hidden / total if total else 0.0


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


def quiet_pdfminer() -> None:
    """Keep pdfminer's warnings (inside pdfplumber) out of the reading's output: a PDF that sets a colour with two
    numbers, which no colour space has, makes it say "Cannot set non-stroke color: 2 components specified ..." for
    every time it does, 311 lines for one textbook, which looked like errors. Its text is read all the same. Its
    errors still show."""
    import logging

    logging.getLogger("pdfminer").setLevel(logging.ERROR)


def classify(pdf: Path, pages: list[int] | None = None, progress=None) -> list[PageInfo]:
    """Sort the given pages (all when None), from pdfplumber's characters and images. `progress(done, of)` is told
    after each page. Each page is let go once sorted: pdfplumber keeps every page it has opened, with its characters,
    and a 961-page book took 6 GB."""
    import pdfplumber

    quiet_pdfminer()

    found = []
    with pdfplumber.open(str(pdf)) as doc:
        wanted = pages or list(range(1, len(doc.pages) + 1))
        for done, number in enumerate(wanted, 1):
            if progress:
                progress(done - 1, len(wanted))
            page = doc.pages[number - 1]
            # The crop box on the sheet as shown, from the PDF's own boxes and turn: pdfplumber's version of them counts
            # from the top or the bottom depending on its release, and is off on a turned page. A crop box can reach
            # past its sheet; a viewer shows what's on it.
            own = page.page_obj
            wide, high = frames.size(own.mediabox, own.rotate)
            x0, y0, x1, y1 = frames.on_sheet(own.cropbox or own.mediabox, own.mediabox, own.rotate)
            x0, y0, x1, y1 = max(x0, 0.0), max(y0, 0.0), min(x1, wide), min(y1, high)
            if x1 <= x0 or y1 <= y0:
                x0, y0, x1, y1 = 0.0, 0.0, wide, high
            cw, ch = x1 - x0, y1 - y0
            crop_at = (round(x0, 2), round(y0, 2))
            # ... and as pdfplumber's own positions count (from its bbox, not from the sheet's corner).
            dx, dy = x0 + float(page.bbox[0]), y0 + float(page.bbox[1])

            def seen(c) -> bool:
                cx, cy = (c["x0"] + c["x1"]) / 2 - dx, (c["top"] + c["bottom"]) / 2 - dy
                return 0 <= cx <= cw and 0 <= cy <= ch

            chars = [c for c in page.chars if seen(c)]
            text = "".join(c.get("text", "") for c in chars)
            bad = tokens.garbled(text)
            readable = sum(1 for c in text if not c.isspace()) if bad < GARBLED_LIMIT else 0
            area = cw * ch
            boxes = []
            for image in page.images:
                box = (max(float(image["x0"]) - dx, 0.0), max(float(image["top"]) - dy, 0.0),
                       min(float(image["x1"]) - dx, cw), min(float(image["bottom"]) - dy, ch))
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue
                share = (box[2] - box[0]) * (box[3] - box[1]) / area
                if share >= PICTURE_SHARE:
                    boxes.append((box, share))
            covered = any(share >= PAGE_PICTURE for _b, share in boxes)
            hidden = covered and chars and hidden_share(pdf, number) >= HIDDEN_SHARE
            pictures = []
            for box, share in boxes:
                if share >= PAGE_PICTURE:
                    continue
                on_it = sum(1 for c in chars if box[0] <= (c["x0"] + c["x1"]) / 2 - dx <= box[2]
                            and box[1] <= (c["top"] + c["bottom"]) / 2 - dy <= box[3])
                if hidden or on_it <= PICTURE_MAX_CHARS:
                    pictures.append(box)
            kind = "scan" if readable < MIN_TEXT_CHARS or hidden else ("mixed" if pictures else "text")
            found.append(PageInfo(number, round(cw, 2), round(ch, 2), kind, readable, round(bad, 3), pictures,
                                  bool(hidden), crop_at))
            page.close()        # its characters and images, cached by pdfplumber, go
    if progress:
        progress(len(found), len(found))
    return found


ORIENTATION_DPI = 200       # the picture Tesseract's orientation detection looks at
ORIENTATION_SURE = 2.0      # its confidence needed before a page is turned (an upright page of text scores 10 or more)
ORIENTATION_WORKERS = 8     # most Tesseracts checking pages at once (half the cores, at most this)
_render_lock = threading.Lock()     # PDFium mustn't be called from two threads at once


def orientation(pdf: Path, number: int) -> int:
    """How far a scanned page must turn clockwise to stand upright: 0, 90, 180 or 270, by Tesseract's orientation
    detection on a picture of it. 0 when Tesseract isn't installed or finds too little text to tell. When it isn't
    sure, the page is read both ways (clear_words), and turned only when it reads as words turned and not upright."""
    import re
    import subprocess
    import tempfile

    import pypdfium2 as pdfium

    from . import programs

    exe = programs.find("tesseract")
    if not exe:
        return 0
    with tempfile.TemporaryDirectory(prefix="pdf-crosscheck-osd-") as scratch:
        picture = Path(scratch) / "page.png"
        with _render_lock:
            doc = pdfium.PdfDocument(str(pdf))
            try:
                page = doc[number - 1]
                drawn = page.render(scale=ORIENTATION_DPI / 72, grayscale=True).to_pil()
                page.close()
            finally:
                doc.close()
        drawn.save(picture)
        try:
            # One thread each: orientations runs several at once.
            said = subprocess.run([str(exe), str(picture), "-", "--psm", "0"], capture_output=True, text=True,
                                  timeout=120, creationflags=programs.NO_WINDOW,
                                  env={**os.environ, "OMP_THREAD_LIMIT": "1"})
        except (OSError, subprocess.TimeoutExpired):
            return 0
        text = said.stdout + said.stderr
        turn = re.search(r"Rotate:\s*(\d+)", text)
        sure = re.search(r"Orientation confidence:\s*([\d.]+)", text)
        degrees = int(turn.group(1)) % 360 if turn and int(turn.group(1)) % 90 == 0 else 0
        if not degrees or not sure:
            return 0
        if float(sure.group(1)) >= ORIENTATION_SURE:
            return degrees
        # Unsure, but it says turn: read it both ways and go by which reads as words. A sideways table of small
        # serif print scored 0.66 and stayed sideways, and every engine read it as gibberish; read turned, Tesseract
        # was sure of 42 words on it, upright of none. Blank pages it says turn about score 0 both ways.
        upright = clear_words(exe, drawn, 0)
        turned = clear_words(exe, drawn, degrees)
        return degrees if turned >= RECHECK_WORDS and turned >= 2 * upright else 0


RECHECK_WORDS = 10          # words read clearly, turned, before an unsure page is turned (and twice as many as upright)
CLEAR = 80                  # Tesseract's confidence in a word, of 100, for it to count as read clearly


def clear_words(exe: Path, picture, degrees: int) -> int:
    """How many words of 3 letters or more Tesseract reads clearly (CLEAR) on a page's picture turned `degrees`
    clockwise: many on text standing upright, next to none on text lying on its side."""
    import subprocess
    import tempfile

    from . import programs

    with tempfile.TemporaryDirectory(prefix="pdf-crosscheck-osd-") as scratch:
        path = Path(scratch) / "turned.png"
        (picture.rotate(-degrees, expand=True) if degrees else picture).save(path)
        try:
            said = subprocess.run([str(exe), str(path), "-", "--psm", "3", "tsv"], capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", timeout=300, creationflags=programs.NO_WINDOW,
                                  env={**os.environ, "OMP_THREAD_LIMIT": "1"})
        except (OSError, subprocess.TimeoutExpired):
            return 0
    clear = 0
    for row in (said.stdout or "").splitlines()[1:]:
        cells = row.split("\t")
        try:
            sure = float(cells[10])
        except (IndexError, ValueError):
            continue
        if len(cells) >= 12 and sure >= CLEAR and sum(c.isalpha() for c in cells[11]) >= 3:
            clear += 1
    return clear


def orientations(pdf: Path, pages: list[int], progress=None, workers: int | None = None) -> dict[int, int]:
    """orientation for each of `pages`, several at a time ({page: degrees}): one after another, a 228-page scanned
    book took 5 minutes before anything was read. `progress(done, of)` is told as each one is answered."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    workers = workers or max(1, min(ORIENTATION_WORKERS, (os.cpu_count() or 2) // 2))
    answers = {}
    with ThreadPoolExecutor(workers) as pool:
        asked = {pool.submit(orientation, pdf, number): number for number in pages}
        for done, answer in enumerate(as_completed(asked), 1):
            answers[asked[answer]] = answer.result()
            if progress:
                progress(done, len(pages))
    return answers


def orientation_key() -> str:
    """What orientation's answers depend on, for keeping them (runner.kept_turns): its settings, and which Tesseract
    (where it is and when it last changed), so a new Tesseract, or one installed since, looks again.

    >>> len(orientation_key())
    8
    """
    import hashlib

    from . import programs

    exe = programs.find("tesseract")
    try:
        changed = os.stat(exe).st_mtime_ns if exe else 0
    except OSError:
        changed = 0
    said = f"{ORIENTATION_DPI}|{ORIENTATION_SURE}|{RECHECK_WORDS}|{CLEAR}|{exe}|{changed}"
    return hashlib.sha1(said.encode("utf-8")).hexdigest()[:8]


def turn_pages(pdf: Path, turns: dict[int, int]) -> None:
    """Turn pages of the working copy upright: {page: degrees clockwise} added to each page's /Rotate, the PDF's own
    way of showing a page turned, so every engine (those reading pictures of it and those reading the PDF) sees it
    upright. Only ever the working copy. With PDFium (pypdfium2), which the plug-in's own Python has: this runs in
    the reading's process, not an engine's, and pypdf is only in the engines' Python (a PDF with a sideways scan
    stopped the reading with "No module named 'pypdf'")."""
    import pypdfium2 as pdfium

    turned = pdf.with_name(pdf.stem + ".turned.pdf")
    doc = pdfium.PdfDocument(str(pdf))
    try:
        for number, degrees in turns.items():
            page = doc[number - 1]
            page.set_rotation((page.get_rotation() + degrees) % 360)
            page.close()
        doc.save(str(turned))
    finally:
        doc.close()
    turned.replace(pdf)


def save(infos: list[PageInfo], path: Path) -> None:
    path.write_text(json.dumps([asdict(i) for i in infos]), encoding="utf-8")


def load(path: Path) -> list[PageInfo]:
    return [PageInfo(**{**d, "pictures": [tuple(b) for b in d["pictures"]], "crop": tuple(d.get("crop", (0, 0)))})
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
