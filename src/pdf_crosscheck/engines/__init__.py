"""The registry of engines: who they are, which family they belong to, how much their vote counts, what they need.

**Families.** Readers built on the same engine make the same mistakes, so they vote once: pdfplumber is built on
pdfminer, LiteParse's and OCRmyPDF's OCR is Tesseract, RapidOCR runs PaddleOCR's models. A family's vote goes to its
best-weighted member's reading (align.py).

**Weights** are per kind of page (pdfinfo.py). On a text page the text-layer readers carry the vote and OCR counts
lightly (0.3): three text-layer families that agree can't be outvoted by OCR, but OCR still decides when the text
layer is garbled (those readers then abstain). On a scan only OCR votes.

**Memory.** `min_free_gb` is what an engine needs free before it starts; runner.py also caps it there, so a big model
that grows past it is stopped instead of taking the computer down.

Each engine is a function `read(pdf, pages, work, infos) -> list[PageReading]` in its module, run in a process of its
own by worker.py, and an `available() -> (ok, version or why not)`.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Engine:
    name: str
    title: str
    family: str
    kind: str                                   # "text" (reads the text layer) or "ocr" (reads the page's picture)
    module: str
    weight: dict = field(default_factory=dict)  # page kind -> weight; a kind left out: the engine doesn't vote there
    min_free_gb: float = 0.5
    seconds_per_page: float = 10.0              # the timeout is this per page, plus a minute
    source: str = ""                            # where it comes from, for the "what's installed" list
    license: str = ""

    def reader(self):
        """The module's read function, imported only in the worker process that runs it."""
        return getattr(importlib.import_module(self.module), "read_" + self.name.replace("-", "_"))

    def available(self) -> tuple[bool, str]:
        try:
            check = getattr(importlib.import_module(self.module), "available_" + self.name.replace("-", "_"))
            return check()
        except Exception as error:  # noqa: BLE001 - a broken install is "not available", with why
            return False, f"{type(error).__name__}: {error}"


TEXT_WEIGHTS = {"text": 1.0, "mixed": 1.0}
OCR_WEIGHTS = {"text": 0.3, "mixed": 0.3, "scan": 1.0, "picture": 1.0}

ENGINES: dict[str, Engine] = {e.name: e for e in (
    Engine("pdfplumber", "pdfplumber", "pdfminer", "text", "pdf_crosscheck.engines.textlayer", TEXT_WEIGHTS,
           source="Python package (pypi.org)", license="MIT"),
    Engine("pdfminer", "pdfminer.six", "pdfminer", "text", "pdf_crosscheck.engines.textlayer",
           {"text": 0.9, "mixed": 0.9}, source="Python package, comes with pdfplumber", license="MIT"),
    Engine("pypdfium2", "PDFium (pypdfium2)", "pdfium", "text", "pdf_crosscheck.engines.textlayer", TEXT_WEIGHTS,
           seconds_per_page=5, source="Python package (pypi.org)", license="Apache-2.0 / BSD"),
    Engine("pdfcraft", "PdfCraft text", "pdfcraft", "text", "pdf_crosscheck.engines.pdfcraft", TEXT_WEIGHTS,
           seconds_per_page=5, source="ArtCraft's PdfCraft (installed separately)", license="PdfCraft's"),
    Engine("tesseract", "Tesseract OCR", "tesseract", "ocr", "pdf_crosscheck.engines.tesseract", OCR_WEIGHTS,
           min_free_gb=0.5, seconds_per_page=60, source="Tesseract (UB Mannheim build for Windows)",
           license="Apache-2.0"),
    # PdfCraft is a clean-room Rust reimplementation, so its OCR is taken as its own family. If a test ever shows
    # it reads exactly like another engine, it joins that family.
    Engine("pdfcraft-ocr", "PdfCraft OCR", "pdfcraft-ocr", "ocr", "pdf_crosscheck.engines.pdfcraft", OCR_WEIGHTS,
           min_free_gb=1.0, seconds_per_page=60, source="ArtCraft's PdfCraft (installed separately)",
           license="PdfCraft's"),
)}

# Which text-layer engine gives a page its structure (headings, paragraphs, tables), best first, and which OCR engine
# does on a scan. The first one that read the page is used; the others only vote on its words.
STRUCTURE_TEXT = ("pdfplumber", "pypdfium2", "pdfminer", "pdfcraft")
STRUCTURE_OCR = ("tesseract", "pdfcraft-ocr")
