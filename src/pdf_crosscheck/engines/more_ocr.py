"""More OCR engines, each from a different family:

- **OCRmyPDF**: straightens each page, then OCRs it with Tesseract (one family with Tesseract: on a tilted scan its
  reading is often that family's better one). Its output PDF's text layer is read back with PDFium, for boxes.
  It reads the PDF, not the shared pictures, so it skips a faded page (render.py cleans those): there it would be
  Tesseract on the faded scan, while Tesseract itself reads the cleaned picture (on a made-up faded photocopy, 67% of
  the right words against 80%), and being the family's heavier member its reading would speak for both.
- **Windows OCR**: the OCR built into Windows 10 and 11 (Windows.Media.Ocr, through WinRT): Microsoft's own engine.
- **docTR** (OnnxTR, its ONNX build): a detection model and a recognition model, every word with its box and
  confidence.
- **RapidOCR**: PaddleOCR's models run with ONNX Runtime (lines, split into words). `rapidocr` uses the PP-OCRv6
  small models that come with it; `rapidocr-medium` (off unless named) the medium ones, which read a little more of
  a scan right at about twice the time and memory. Same family: their vote counts once.

The OCR engines that read pictures read the page renders shared by every OCR engine (render.py): on a scan those are
straightened first, so every engine sees the same page.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from .. import programs
from .textlayer import read_pypdfium2
from ..model import PageReading, Word, words_from_line
from . import MODELS as ENGINE_MODELS
from . import render

# docTR's models go into the engines folder's `models\onnxtr` (not Git), like PaddleOCR-VL's: by default OnnxTR puts
# them in ~\.cache\onnxtr in the user's profile, which removing the engines wouldn't clean up.
ONNXTR_MODELS = ENGINE_MODELS / "onnxtr"
# PaddleOCR's PP-OCRv6 medium models (rapidocr-medium), about 140 MB: RapidOCR's wheel has only the small ones, and
# its own downloader checks certificates against certifi's list, which fails for modelscope.cn on some computers
# (download.py), so the installer fetches them itself, into the models folder like the others.
RAPIDOCR_MODELS = ENGINE_MODELS / "rapidocr"


def models_here() -> bool:
    """docTR's two models (finding words, reading them) and PaddleOCR's medium models are in the engines' models
    folder."""
    return len(list((ONNXTR_MODELS / "models").glob("*.onnx"))) >= 2 and medium_models_here()


def fetch_models(say=print) -> None:
    """Download docTR's models into ONNXTR_MODELS (building its reader fetches them) and PaddleOCR's medium models
    into RAPIDOCR_MODELS, each checked against the SHA-256 RapidOCR publishes. Run by the installer, in
    .venv-engines."""
    from .. import download

    os.environ["ONNXTR_CACHE_DIR"] = str(ONNXTR_MODELS)
    from onnxtr.models import ocr_predictor

    ocr_predictor()
    paths = medium_paths()
    for task, (url, sha256) in medium_sources().items():
        if Path(url).name != paths[task].name:
            raise RuntimeError(f"RapidOCR now names its medium model {Path(url).name}: the plug-in needs updating")
        if not paths[task].is_file():
            say(f"    PaddleOCR medium model: {paths[task].name}")
        download.fetch(url, paths[task], sha256, say=say)


def _threads() -> int:
    return max(1, int(os.environ.get("PDF_CROSSCHECK_THREADS", "1") or 1))


def _sizes(infos) -> dict:
    return {i.page: (i.width, i.height) for i in infos}


# --- OCRmyPDF --------------------------------------------------------------------------------------------------------

def _tesseract_on_path() -> None:
    """OCRmyPDF finds Tesseract and Ghostscript on PATH: put ours there, for this process only."""
    for name in ("tesseract", "gswin64c"):
        exe = programs.find(name)
        if exe and str(exe.parent) not in os.environ.get("PATH", ""):
            os.environ["PATH"] = str(exe.parent) + os.pathsep + os.environ.get("PATH", "")


def available_ocrmypdf() -> tuple[bool, str]:
    import ocrmypdf

    _tesseract_on_path()
    if not programs.find("tesseract"):
        return False, "OCRmyPDF needs Tesseract, which isn't installed"
    return True, ocrmypdf.__version__


def just_pages(pdf: Path, pages: list[int], path: Path) -> Path:
    """A PDF of `pages` (numbered from 1) of `pdf`, in that order, at `path`: each page as it is, boxes and turn
    included."""
    import pypdfium2

    whole, part = pypdfium2.PdfDocument(str(pdf)), pypdfium2.PdfDocument.new()
    try:
        part.import_pages(whole, [n - 1 for n in pages])
        part.save(str(path))
    finally:
        part.close()
        whole.close()
    return path


def read_ocrmypdf(pdf: Path, pages: list[int], work: Path, infos) -> list[PageReading]:
    """OCRmyPDF on the given pages, every page OCR'd afresh (--force-ocr: the text layer is set aside, so its vote is
    its OCR alone), straightened (--deskew); its output's words read back with their boxes."""
    import ocrmypdf

    _tesseract_on_path()
    sizes = _sizes(infos)
    faded = [n for n in pages if render.cleaned(work, n)]
    found = [PageReading(n, *sizes[n], []) for n in faded]        # nothing read: it abstains there (align.py)
    pages = [n for n in pages if n not in faded]
    if not pages:
        return found
    with tempfile.TemporaryDirectory(dir=work) as scratch:
        part, out = Path(scratch) / "pages.pdf", Path(scratch) / "ocr.pdf"
        # It's given a PDF of just its pages: told which pages of the whole PDF to OCR, it still copies every other
        # page into its output, so each of a long PDF's processes wrote the whole book (on a 228-page scan, 15 pages
        # took 147 seconds that way against 90, and 15 processes at once ran past their time).
        just_pages(pdf, pages, part)
        ocrmypdf.ocr(str(part), str(out), force_ocr=True, deskew=True, output_type="pdf", progress_bar=False,
                     jobs=_threads(), optimize=0, language=["eng"])
        # Its words are read back with PDFium, which joins characters at the spaces OCRmyPDF wrote between words, in
        # the order it wrote them (a turned note up a margin too). pdfplumber joins them by how close they sit, and
        # OCRmyPDF spaces a word's letters wider than that: on a two-page book scan 1,489 of its 1,917 "words" were
        # single letters ("p o i n t i s s e t"), against 762 words read with PDFium.
        for reading, number in zip(read_pypdfium2(out, list(range(1, len(pages) + 1)), work, []), pages):
            found.append(PageReading(number, *sizes[number], reading.words))
    return sorted(found, key=lambda r: r.page)


# --- Windows OCR -----------------------------------------------------------------------------------------------------

def available_windows_ocr() -> tuple[bool, str]:
    from winrt.windows.media.ocr import OcrEngine

    engine = OcrEngine.try_create_from_user_profile_languages()
    if engine is None:
        return False, "Windows has no OCR language installed (Settings > Time & language > Language)"
    return True, f"Windows {engine.recognizer_language.language_tag}"


async def _windows_ocr_one(path: Path):
    from winrt.windows.graphics.imaging import BitmapDecoder
    from winrt.windows.media.ocr import OcrEngine
    from winrt.windows.storage import FileAccessMode, StorageFile

    file = await StorageFile.get_file_from_path_async(str(path))
    stream = await file.open_async(FileAccessMode.READ)
    decoder = await BitmapDecoder.create_async(stream)
    bitmap = await decoder.get_software_bitmap_async()
    engine = OcrEngine.try_create_from_user_profile_languages()
    return await engine.recognize_async(bitmap)


def read_windows_ocr(pdf: Path, pages: list[int], work: Path, infos) -> list[PageReading]:
    """Windows OCR on each page render. It reads pictures up to OcrEngine.max_image_dimension on a side: a bigger
    page (a large drawing sheet) is shrunk to fit first, and its boxes scaled back."""
    import asyncio

    from PIL import Image
    from winrt.windows.media.ocr import OcrEngine

    limit = OcrEngine.max_image_dimension
    sizes = _sizes(infos)
    found = []
    with tempfile.TemporaryDirectory(dir=work) as scratch:
        for number in pages:
            image_path = render.page_image(pdf, number, work)
            scale = 1.0
            with Image.open(image_path) as image:
                if max(image.size) > limit:
                    scale = limit / max(image.size)
                    small = Path(scratch) / f"p{number}.png"
                    image.resize((int(image.width * scale), int(image.height * scale))).save(small)
                    image_path = small
            result = asyncio.run(_windows_ocr_one(image_path))
            words = []
            for n, line in enumerate(result.lines, start=1):
                for word in line.words:
                    r = word.bounding_rect
                    words.append(Word(word.text, (render.to_points(r.x / scale), render.to_points(r.y / scale),
                                                  render.to_points((r.x + r.width) / scale),
                                                  render.to_points((r.y + r.height) / scale)), line=n))
            found.append(PageReading(number, *sizes[number], words))
    return found


# --- docTR (OnnxTR) --------------------------------------------------------------------------------------------------

def available_onnxtr() -> tuple[bool, str]:
    """Ready only with its models downloaded: a reading never downloads them on its own (the installer asks)."""
    import onnxtr

    if not models_here():
        return False, "its models aren't downloaded yet: Install PDF engines (the AI models part)"
    return True, getattr(onnxtr, "__version__", "installed")


def read_onnxtr(pdf: Path, pages: list[int], work: Path, infos) -> list[PageReading]:
    """docTR's words (relative boxes on the page picture, turned into points) with their confidence. The models are
    downloaded the first time, into ONNXTR_MODELS."""
    # OnnxTR reads ONNXTR_CACHE_DIR when it fetches a model; this process runs only this engine (runner.py).
    os.environ["ONNXTR_CACHE_DIR"] = str(ONNXTR_MODELS)
    from onnxtr.io import DocumentFile
    from onnxtr.models import ocr_predictor

    model = ocr_predictor()
    sizes = _sizes(infos)
    found = []
    for number in pages:
        width, height = sizes[number]
        result = model(DocumentFile.from_images([str(render.page_image(pdf, number, work))]))
        words, line_no = [], 0
        for page in result.pages:
            for block_no, block in enumerate(page.blocks, start=1):
                for line in block.lines:
                    line_no += 1
                    for word in line.words:
                        (x0, y0), (x1, y1) = word.geometry
                        words.append(Word(word.value, (round(x0 * width, 2), round(y0 * height, 2),
                                                       round(x1 * width, 2), round(y1 * height, 2)),
                                          conf=round(float(word.confidence), 3), line=line_no, block=block_no))
        found.append(PageReading(number, width, height, words))
    return found


# --- RapidOCR (PaddleOCR's models) -----------------------------------------------------------------------------------

def available_rapidocr() -> tuple[bool, str]:
    import importlib.metadata

    import rapidocr  # noqa: F401

    return True, importlib.metadata.version("rapidocr")


def medium_sources() -> dict[str, tuple[str, str]]:
    """Where RapidOCR itself says its PP-OCRv6 medium models are, with their SHA-256, from its own list of models
    (`default_models.yaml`, the ONNX Runtime ones): {"det": (url, sha256), "rec": (url, sha256)}. Read from the
    installed RapidOCR, so a newer RapidOCR's models come with it."""
    import rapidocr
    import yaml

    listing = yaml.safe_load((Path(rapidocr.__file__).parent / "default_models.yaml").read_text(encoding="utf-8"))
    v6 = listing["onnxruntime"]["PP-OCRv6"]
    found = {}
    for task in ("det", "rec"):
        entry = v6[task][f"multi_PP-OCRv6_{task}_medium"]
        found[task] = (entry["model_dir"], entry["SHA256"])
    return found


def medium_paths() -> dict[str, Path]:
    """The medium models' files in the engines' models folder: {"det": ..., "rec": ...}. Named as RapidOCR names
    them, without asking RapidOCR, so the installer's check works in the plug-in's own Python too, which hasn't it.

    >>> sorted(p.name for p in medium_paths().values())
    ['PP-OCRv6_det_medium.onnx', 'PP-OCRv6_rec_medium.onnx']
    """
    return {task: RAPIDOCR_MODELS / f"PP-OCRv6_{task}_medium.onnx" for task in ("det", "rec")}


def available_rapidocr_medium() -> tuple[bool, str]:
    """Ready when RapidOCR is and the PP-OCRv6 medium models are in the engines' models folder (`install` fetches
    them; a reading never downloads)."""
    import importlib.metadata

    missing = [path.name for path in medium_paths().values() if not path.is_file()]
    if missing:
        return False, "PaddleOCR's medium models aren't downloaded (Install PDF engines): " + ", ".join(missing)
    return True, importlib.metadata.version("rapidocr") + " PP-OCRv6 medium"


def medium_models_here() -> bool:
    """Both medium models are in the models folder (for the installer, in any of the plug-in's Pythons)."""
    return all(path.is_file() for path in medium_paths().values())


def read_rapidocr_medium(pdf: Path, pages: list[int], work: Path, infos) -> list[PageReading]:
    """read_rapidocr with PaddleOCR's PP-OCRv6 medium models (the most accurate tier, larger and slower)."""
    return read_rapidocr(pdf, pages, work, infos, tier="medium")


def read_rapidocr(pdf: Path, pages: list[int], work: Path, infos, tier: str = "") -> list[PageReading]:
    """RapidOCR's text lines (four-corner boxes on the page picture), each split into words. `tier` "medium" uses
    PP-OCRv6's medium models; empty, RapidOCR's default (PP-OCRv6 small)."""
    from rapidocr import RapidOCR

    if tier == "medium":
        from rapidocr import ModelType, OCRVersion

        # The files by path, so RapidOCR never looks for (or downloads) them itself; the recognizer's characters are
        # inside its ONNX file.
        paths = medium_paths()
        engine = RapidOCR(params={"Det.ocr_version": OCRVersion.PPOCRV6, "Det.model_type": ModelType.MEDIUM,
                                  "Det.model_path": str(paths["det"]),
                                  "Rec.ocr_version": OCRVersion.PPOCRV6, "Rec.model_type": ModelType.MEDIUM,
                                  "Rec.model_path": str(paths["rec"])})
    else:
        engine = RapidOCR()
    sizes = _sizes(infos)
    found = []
    for number in pages:
        result = engine(str(render.page_image(pdf, number, work)))
        words = []
        boxes = result.boxes if result.boxes is not None else []
        for n, (corners, text, score) in enumerate(zip(boxes, result.txts or (), result.scores or ()), start=1):
            xs, ys = [p[0] for p in corners], [p[1] for p in corners]
            box = (render.to_points(min(xs)), render.to_points(min(ys)), render.to_points(max(xs)),
                   render.to_points(max(ys)))
            for word in words_from_line(text, box, conf=round(float(score), 3)):
                word.block = n      # a piece of a line, not a whole one
                words.append(word)
        found.append(PageReading(number, *sizes[number], words))
    return found
