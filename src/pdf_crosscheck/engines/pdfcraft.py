"""ArtCraft's PdfCraft (`pdfcraft-cli`): its own text extraction, and its OCR.

PdfCraft gives text, not word positions, so its words are compared in its own order (align.py lines readings up
by sequence, so that works as long as its order is close to the page's).

For OCR it is given an image-only copy of the pages (the 300 dpi renders, render.py): that way what it returns is
its OCR alone, never the original text layer passed through, so its vote is independent of the text-layer readers.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from .. import programs
from ..model import PageReading, Word
from . import render


AT_ONCE = 16                # page pictures open together while the PDF for its OCR is made


def available_pdfcraft() -> tuple[bool, str]:
    exe = programs.find("pdfcraft")
    if not exe:
        return False, "PdfCraft isn't installed (it comes with ArtCraft)"
    first = programs.run(exe, ["--version"], timeout=30).stdout.splitlines()
    return True, (first[0].split()[-1] if first else "installed")


available_pdfcraft_ocr = available_pdfcraft


def _text_pages(exe: Path, pdf: Path, count_hint: int) -> list[str]:
    done = programs.run(exe, ["text", str(pdf)], timeout=120 + 5 * count_hint)
    return done.stdout.split("\f")


def _words(text: str) -> list[Word]:
    words = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        words += [Word(part, line=line_no) for part in line.split()]
    return words


def read_pdfcraft(pdf: Path, pages: list[int], work: Path, infos) -> list[PageReading]:
    exe = programs.find("pdfcraft")
    sizes = {i.page: (i.width, i.height) for i in infos}
    texts = _text_pages(exe, pdf, max(pages))
    found = []
    for number in pages:
        text = texts[number - 1] if number - 1 < len(texts) else ""
        found.append(PageReading(number, *sizes[number], _words(text)))
    return found


def read_pdfcraft_ocr(pdf: Path, pages: list[int], work: Path, infos) -> list[PageReading]:
    from PIL import Image

    exe = programs.find("pdfcraft")
    sizes = {i.page: (i.width, i.height) for i in infos}
    paths = [render.page_image(pdf, number, work) for number in pages]
    with tempfile.TemporaryDirectory(dir=work) as scratch:
        scratch = Path(scratch)
        pictures = scratch / "pictures.pdf"
        # AT_ONCE pictures in memory at a time (about 8 MB each): a whole 961-page book's took gigabytes.
        for start in range(0, len(paths), AT_ONCE):
            images = [Image.open(path) for path in paths[start:start + AT_ONCE]]
            images[0].save(pictures, save_all=True, append_images=images[1:], resolution=render.DPI, append=start > 0)
            for image in images:
                image.close()
        out = scratch / "ocr"
        out.mkdir()
        programs.run(exe, ["batch", str(pictures), "--steps", "ocr", "--out-dir", str(out), "--dpi", str(render.DPI),
                           "--language", "en", "--ocr-all-pages"], timeout=120 + 60 * len(pages))
        produced = sorted(out.rglob("*.pdf"))
        if not produced:
            raise RuntimeError("PdfCraft's OCR made no file")
        texts = _text_pages(exe, produced[0], len(pages))
    return [PageReading(number, *sizes[number], _words(texts[i] if i < len(texts) else ""))
            for i, number in enumerate(pages)]
