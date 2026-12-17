"""The registry of engines: who they are, which family they belong to, how much their vote counts, what they need.

**Kinds.** `text` engines read the text layer, `ocr` engines read the page's picture, `table` engines only find
tables (their grids are compared with each other, compose.py), `describe` engines write a sentence about each
picture (Florence-2).

**Families.** Readers built on the same engine make the same mistakes, so they vote once: pdfplumber is built on
pdfminer, LiteParse on PDFium, OCRmyPDF's OCR is Tesseract. A family's vote goes to its best-weighted member's
reading (align.py).

**Weights** are per kind of page (pdfinfo.py). On a text page the text-layer readers carry the vote and OCR counts
lightly (0.3): the text-layer families that agree can't be outvoted by OCR, but OCR still decides when the text layer
is garbled (those readers then abstain). On a scan only OCR votes.

**What an engine needs** sizes the work to the computer (plan.py): `min_free_gb` is the memory it must have free to
start (and its cap, with room to grow, runner.py); `seconds_per_page` is its speed on the 7 GB reference laptop, for
the time estimate; `heavy` engines run alone, light ones side by side; `split` engines read one page at a time
single-threaded, so a long PDF is split between several of their processes, one per core that's free.

**The video card.** The AI models (`gpu_gb` set) read on an NVIDIA card when the engines' PyTorch is its CUDA build
and what they need is free on the card as they start (gpu.py); otherwise on the processor, as every other engine.

**Pythons.** Most engines run in the light engines' Python (.venv-engines); the ones that need PyTorch in .venv-torch,
so its size and pinned packages never touch the others. Both are in the engines folder (places.py), built with a
Python their packages are published for. `python` names that folder ("" = the Python running this); until it's
installed, the engine is asked in the Python running this (where the text-layer readers already are).

Each engine is a function `read_<name>(pdf, pages, work, infos) -> list[PageReading]` in its module, run in a process
of its own by worker.py, and an `available_<name>() -> (ok, version or why not)`.
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from ..places import LIGHT, ROOT, TORCH, engines_home  # noqa: F401 - ROOT: the plug-in's folder, where src is

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
HOME = engines_home()                          # the engines folder: their Pythons, tools\ and models\ (places.py)
MODELS = HOME / "models"
# Hugging Face's own folder (its notes on which version of a model was fetched, its token, its caches): in the
# engines' models folder like the models themselves, never ~\.cache\huggingface in the user's profile.
HF_HOME = MODELS / ".huggingface"


def model_env(offline: bool) -> dict[str, str]:
    """Settings for a process that downloads or loads an AI model, read by those libraries when they start:
    Hugging Face's folder in the engines', no progress bars (in a log they're lines of block characters), no
    suggestion to install its faster downloader on every file (`hf_xet`), no usage reports. `offline` (a reading)
    also forbids any download: the models are fetched only by the installer, after the person's yes."""
    # USE_HUB_KERNELS=NO: on a video card transformers fetches compiled code ("kernels") from Hugging Face for some
    # layers (granite-docling's), which a reading, offline, can't, and failed; the plug-in never runs code downloaded
    # with a model anyway. Its own layers are used instead.
    env = {"HF_HOME": str(HF_HOME), "HF_HUB_DISABLE_PROGRESS_BARS": "1", "HF_HUB_DISABLE_XET": "1",
           "HF_HUB_DISABLE_TELEMETRY": "1", "TQDM_DISABLE": "1", "USE_HUB_KERNELS": "NO"}
    if offline:
        env["HF_HUB_OFFLINE"] = "1"
    return env


@dataclass(frozen=True)
class Engine:
    name: str
    title: str
    family: str
    kind: str                                   # text, ocr, table or describe
    module: str
    weight: dict = field(default_factory=dict)  # page kind -> weight; a kind left out: the engine doesn't vote there
    min_free_gb: float = 0.3
    seconds_per_page: float = 0.2
    heavy: bool = False
    split: bool = False
    python: str = LIGHT
    frame: str = "crop"                         # where its boxes count from: the crop box, or "sheet" (pdfinfo.py)
    source: str = ""                            # where it comes from, for the "engines" list
    license: str = ""
    on_by_default: bool = True                  # used when no engines are named (an AI model only with `read --ai`)
    # An AI model that can run on an NVIDIA card (gpu.py): the card memory it needs, and its seconds a page there
    # (measured on an 8 GB RTX A1000; 0 = it never uses a card).
    gpu_gb: float = 0.0
    gpu_seconds_per_page: float = 0.0

    def function(self, prefix: str):
        return getattr(importlib.import_module(self.module), prefix + self.name.replace("-", "_"))

    def reader(self):
        """The module's read function, imported only in the worker process that runs it."""
        return self.function("read_")

    def interpreter(self) -> Path:
        """The Python this engine runs in: its own folder's, else the one running now."""
        if self.python:
            own = HOME / self.python / "Scripts" / "python.exe"
            if own.is_file():
                return own
        return Path(sys.executable)

    def available(self) -> tuple[bool, str]:
        """(ready, its version) or (False, why not). Asked in the engine's own Python when that isn't this one, so
        PyTorch never has to be importable here. Remembered for the rest of this process."""
        if self.name in _checked:
            return _checked[self.name]
        if self.interpreter().resolve() == Path(sys.executable).resolve():
            answer = check_here(self)
        else:
            answer = _check_there(self)
        _checked[self.name] = answer
        return answer


_checked: dict[str, tuple[bool, str]] = {}


def check_all(at_once: int = 4) -> dict[str, tuple[bool, str]]:
    """Every engine's (ready, version or why not), asked a few at a time: most are asked in a Python of their own,
    which takes seconds each (PyTorch's), so one after another took a quarter of a minute. Four at most, so the
    PyTorch ones never load side by side on a small computer."""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=at_once) as pool:
        answers = list(pool.map(lambda engine: engine.available(), ENGINES.values()))
    return dict(zip(ENGINES, answers))


def check_here(engine: Engine) -> tuple[bool, str]:
    try:
        ok, said = engine.function("available_")()
        return bool(ok), str(said)
    except Exception as error:  # noqa: BLE001 - a broken install is "not available", with why
        return False, f"{type(error).__name__}: {error}"[:300]


def _check_there(engine: Engine) -> tuple[bool, str]:
    src = str(ROOT / "src")
    try:
        done = subprocess.run([str(engine.interpreter()), "-m", "pdf_crosscheck.worker", "--check", engine.name],
                              capture_output=True, text=True, timeout=180, creationflags=NO_WINDOW,
                              env={**__import__("os").environ, "PYTHONPATH": src})
        answer = json.loads(done.stdout.strip().splitlines()[-1])
        return bool(answer["ok"]), str(answer["said"])
    except (OSError, ValueError, IndexError, KeyError, subprocess.TimeoutExpired) as error:
        return False, f"its Python couldn't say ({type(error).__name__})"


TEXT = {"text": 1.0, "mixed": 1.0}
TEXT_LOOSE = {"text": 0.9, "mixed": 0.9}       # a second reader of a family, or one whose output is reworked
OCR = {"text": 0.3, "mixed": 0.3, "scan": 1.0, "picture": 1.0}
OCR_LOOSE = {"text": 0.3, "mixed": 0.3, "scan": 0.9, "picture": 0.9}
PY = "Python package (pypi.org)"

ENGINES: dict[str, Engine] = {e.name: e for e in (
    # --- the text layer -------------------------------------------------------------------------------------------
    Engine("pdfplumber", "pdfplumber", "pdfminer", "text", "pdf_crosscheck.engines.textlayer", TEXT,
           frame="sheet", source=PY, license="MIT"),
    Engine("pdfminer", "pdfminer.six", "pdfminer", "text", "pdf_crosscheck.engines.textlayer", TEXT_LOOSE,
           seconds_per_page=0.3, frame="sheet", source="Python package, comes with pdfplumber", license="MIT"),
    Engine("pypdfium2", "PDFium (pypdfium2)", "pdfium", "text", "pdf_crosscheck.engines.textlayer", TEXT,
           frame="sheet", source=PY, license="Apache-2.0 / BSD"),
    Engine("pypdf", "pypdf", "pypdf", "text", "pdf_crosscheck.engines.more_text", TEXT, seconds_per_page=0.3,
           source=PY, license="BSD"),
    Engine("pymupdf", "PyMuPDF (MuPDF)", "mupdf", "text", "pdf_crosscheck.engines.more_text", TEXT,
           source=PY, license="AGPL-3.0 (used here locally)"),
    Engine("poppler", "Poppler pdftotext", "xpdf", "text", "pdf_crosscheck.engines.more_text", TEXT,
           frame="sheet", source="Poppler for Windows (tools folder)", license="GPL-2.0"),
    Engine("pdfcraft", "PdfCraft text", "pdfcraft", "text", "pdf_crosscheck.engines.pdfcraft", TEXT,
           source="ArtCraft's PdfCraft (installed separately)", license="PdfCraft's"),
    Engine("liteparse", "LiteParse", "pdfium", "text", "pdf_crosscheck.engines.node_engines", TEXT_LOOSE,
           seconds_per_page=0.3, source="npm @llamaindex/liteparse (tools folder)", license="Apache-2.0"),
    Engine("pdf2md", "pdf2md (PDF.js)", "pdfjs", "text", "pdf_crosscheck.engines.node_engines", TEXT_LOOSE,
           seconds_per_page=0.3, source="npm @opendocsg/pdf2md (tools folder)", license="MIT"),
    Engine("opendataloader", "OpenDataLoader PDF", "verapdf", "text", "pdf_crosscheck.engines.opendataloader", TEXT,
           min_free_gb=0.6, seconds_per_page=0.5, source="Python package + Java runtime (tools folder)",
           license="Apache-2.0"),
    # --- OCR ------------------------------------------------------------------------------------------------------
    Engine("tesseract", "Tesseract OCR", "tesseract", "ocr", "pdf_crosscheck.engines.tesseract", OCR,
           min_free_gb=0.4, seconds_per_page=3, split=True, source="Tesseract (UB Mannheim build for Windows)",
           license="Apache-2.0"),
    # OCRmyPDF straightens the page first and its OCR is Tesseract: one family with it, often its better reading
    # on a tilted scan. 6 seconds a scanned page on the 16-core PC alone (straightening and writing its PDF), so more
    # on the reference laptop: at 5, its processes were stopped on a busy run.
    Engine("ocrmypdf", "OCRmyPDF (Tesseract, straightened)", "tesseract", "ocr", "pdf_crosscheck.engines.more_ocr",
           {"text": 0.3, "mixed": 0.3, "scan": 1.05, "picture": 1.0}, min_free_gb=0.6, seconds_per_page=8, split=True,
           frame="sheet",
           source=PY + " + Tesseract", license="MPL-2.0"),
    # PdfCraft is a clean-room Rust reimplementation, so its OCR is taken as its own family.
    Engine("pdfcraft-ocr", "PdfCraft OCR", "pdfcraft-ocr", "ocr", "pdf_crosscheck.engines.pdfcraft", OCR_LOOSE,
           min_free_gb=0.8, seconds_per_page=2, source="ArtCraft's PdfCraft (installed separately)",
           license="PdfCraft's"),
    Engine("windows-ocr", "Windows OCR", "windows", "ocr", "pdf_crosscheck.engines.more_ocr", OCR,
           seconds_per_page=1, split=True, source="Built into Windows 10/11 (WinRT packages from pypi.org)",
           license="Windows'"),
    Engine("onnxtr", "docTR (OnnxTR)", "doctr", "ocr", "pdf_crosscheck.engines.more_ocr", OCR,
           min_free_gb=1.6, seconds_per_page=6, source=PY + "; models from Hugging Face", license="Apache-2.0"),
    Engine("rapidocr", "PaddleOCR models (RapidOCR)", "paddle", "ocr", "pdf_crosscheck.engines.more_ocr", OCR,
           min_free_gb=0.8, seconds_per_page=4, source=PY + "; PaddleOCR's models", license="Apache-2.0"),
    # PP-OCRv6's medium tier: the same family (its vote counts once with the small one), off unless named.
    Engine("rapidocr-medium", "PaddleOCR medium models (RapidOCR)", "paddle", "ocr", "pdf_crosscheck.engines.more_ocr",
           OCR, min_free_gb=1.2, seconds_per_page=8, source=PY + "; PaddleOCR's PP-OCRv6 medium models",
           license="Apache-2.0", on_by_default=False),
    # The AI models on the video card, measured 2026-12-17 on an 8 GB NVIDIA RTX A1000 (made-up scans, its model's
    # loading counted in): gpu_seconds_per_page a page, and gpu_gb the card memory it took at its peak with some to
    # spare (EasyOCR 1.7 GB, PaddleOCR-VL 2.3, Florence-2 1.3, granite-docling 1.2, Docling 1.0).
    Engine("easyocr", "EasyOCR", "easyocr", "ocr", "pdf_crosscheck.engines.torch_engines", OCR_LOOSE,
           min_free_gb=1.5, seconds_per_page=15, heavy=True, python=TORCH,
           source=PY + " (PyTorch)", license="Apache-2.0", gpu_gb=2.0, gpu_seconds_per_page=3),
    # PaddleOCR-VL: PaddleOCR's 0.9-billion-parameter document model reads the page picture whole, through
    # transformers. 8.4 minutes a page on the 24-core PC's processor (501 s), 49 s on the card: only when named.
    Engine("paddleocr-vl", "PaddleOCR-VL 1.8 (0.9B document model)", "paddleocr-vl", "ocr",
           "pdf_crosscheck.engines.vl_engines", OCR_LOOSE, min_free_gb=4.5, seconds_per_page=1000, heavy=True,
           python=TORCH, source="transformers + weights PaddlePaddle/PaddleOCR-VL-1.8 (PyTorch)",
           license="Apache-2.0", on_by_default=False, gpu_gb=2.6, gpu_seconds_per_page=50),
    # --- layout models (phase 2: they come in by themselves where there's memory for them) ------------------------
    Engine("docling", "Docling (layout, TableFormer)", "docling-parse", "text", "pdf_crosscheck.engines.docling_engines",
           TEXT, min_free_gb=2.5, seconds_per_page=8, heavy=True, python=TORCH,
           source=PY + " (PyTorch); models from Hugging Face", license="MIT", gpu_gb=1.5, gpu_seconds_per_page=4),
    Engine("granite-docling", "granite-docling (258M document model)", "granite", "ocr",
           "pdf_crosscheck.engines.docling_engines", OCR_LOOSE, min_free_gb=4.0, seconds_per_page=300, heavy=True,
           python=TORCH, source="Docling + weights ibm-granite/granite-docling-258M (PyTorch)",
           license="Apache-2.0", on_by_default=False,    # minutes a page on a CPU: only when it's asked for
           gpu_gb=1.5, gpu_seconds_per_page=12),
    # --- tables ---------------------------------------------------------------------------------------------------
    Engine("camelot", "Camelot (ruled tables)", "camelot", "table", "pdf_crosscheck.engines.tables",
           min_free_gb=0.5, seconds_per_page=1, source=PY, license="MIT"),
    Engine("tabula", "Tabula", "tabula", "table", "pdf_crosscheck.engines.tables", min_free_gb=0.6,
           seconds_per_page=1, source=PY + " + Java runtime", license="MIT"),
    Engine("img2table", "img2table (tables in scans)", "img2table", "table", "pdf_crosscheck.engines.tables",
           min_free_gb=0.8, seconds_per_page=4, source=PY + " (OpenCV, with Tesseract)", license="MIT"),
    # --- pictures -------------------------------------------------------------------------------------------------
    Engine("florence", "Florence-2 (describes pictures)", "florence", "describe", "pdf_crosscheck.engines.torch_engines",
           min_free_gb=1.2, seconds_per_page=10, heavy=True, python=TORCH,
           source="Weights florence-community/Florence-2-base from Hugging Face (PyTorch)", license="MIT",
           gpu_gb=1.5, gpu_seconds_per_page=8),
)}

# The engines a reading uses when none are named: every one but the AI models (`heavy`: a PyTorch model takes every
# core and gigabytes of memory while it reads) and those that must be asked for: the AI models never run unless the
# person ticks them.
DEFAULT = tuple(name for name, engine in ENGINES.items() if engine.on_by_default and not engine.heavy)
# What `read --ai` adds: the AI models that are on when asked for (granite-docling, minutes a page, still only when
# it's named).
AI_MODELS = tuple(name for name, engine in ENGINES.items() if engine.on_by_default and engine.heavy)

# Which text-layer engine gives a page its structure (headings, paragraphs, tables), best first, and which OCR engine
# does on a scan. The first one that read the page is used; the others only vote on its words.
STRUCTURE_TEXT = ("pdfplumber", "pymupdf", "pypdfium2", "poppler", "pdfminer", "liteparse", "pdfcraft")
STRUCTURE_OCR = ("tesseract", "ocrmypdf", "onnxtr", "rapidocr", "windows-ocr", "easyocr", "pdfcraft-ocr")
# Table engines whose grids give a page its tables, best first (pdfplumber's and PyMuPDF's come with their words).
STRUCTURE_TABLES = ("pdfplumber", "pymupdf", "docling", "camelot", "tabula", "img2table")
# The ones of those that find tables on scans (the others read the text layer, so they look on text pages only).
SCAN_TABLES = {"img2table", "docling"}
TEXT_TABLES = {"pdfplumber", "pymupdf", "docling", "camelot", "tabula"}
