"""Tesseract OCR, on each page rendered at 300 dpi (render.py), as TSV: every word with its box, its confidence,
and Tesseract's own block, paragraph and line numbers (which give a scanned page its paragraphs)."""

from __future__ import annotations

import csv
import io
from pathlib import Path

from .. import programs
from ..model import PageReading, Word
from . import render


def available_tesseract() -> tuple[bool, str]:
    exe = programs.find("tesseract")
    if not exe:
        return False, "Tesseract isn't installed"
    first = programs.run(exe, ["--version"], timeout=30).stdout.splitlines()
    return True, (first[0].replace("tesseract", "").strip() if first else "installed")


def read_tesseract(pdf: Path, pages: list[int], work: Path, infos) -> list[PageReading]:
    exe = programs.find("tesseract")
    sizes = {i.page: (i.width, i.height) for i in infos}
    found = []
    for number in pages:
        image = render.page_image(pdf, number, work)
        done = programs.run(exe, [str(image), "stdout", "-l", "eng", "--dpi", str(render.DPI), "tsv"], timeout=600)
        width, height = sizes[number]
        found.append(PageReading(number, width, height, parse_tsv(done.stdout)))
    return found


def parse_tsv(text: str) -> list[Word]:
    """Tesseract's TSV rows of words (level 5) as Words in points, paragraphs as blocks.

    >>> rows = "level\\tpage_num\\tblock_num\\tpar_num\\tline_num\\tword_num\\tleft\\ttop\\twidth\\theight\\tconf\\ttext\\n"
    >>> rows += "5\\t1\\t1\\t1\\t1\\t1\\t300\\t600\\t150\\t40\\t91.5\\tRFI\\n"
    >>> w = parse_tsv(rows)[0]; (w.text, w.box, w.conf, w.block, w.line)
    ('RFI', (72.0, 144.0, 108.0, 153.6), 0.915, 1001, 1001001)
    """
    words = []
    for row in csv.DictReader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE):
        if row.get("level") != "5" or not (row.get("text") or "").strip():
            continue
        left, top = float(row["left"]), float(row["top"])
        right, bottom = left + float(row["width"]), top + float(row["height"])
        block = int(row["block_num"]) * 1000 + int(row["par_num"])
        words.append(Word(row["text"].strip(), (render.to_points(left), render.to_points(top), render.to_points(right),
                                                 render.to_points(bottom)),
                          conf=round(max(float(row["conf"]), 0.0) / 100, 3), block=block,
                          line=block * 1000 + int(row["line_num"])))
    return words
