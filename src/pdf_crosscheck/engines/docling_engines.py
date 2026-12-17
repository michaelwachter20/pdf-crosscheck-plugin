"""Docling (IBM, MIT) in the engines' PyTorch Python, on the NVIDIA video card when runner.py chose it (gpu.py), else
on the processor (never Docling's own "auto", which takes the card whether or not it has room):

- **docling**: its standard pipeline. The text layer read by its own parser (docling-parse: a family of its own), a
  layout model that finds headings, paragraphs, tables and pictures in reading order, and TableFormer for each
  table's rows, columns and merged cells. It votes on text pages; on a scan it gives its tables only (its OCR there
  would be EasyOCR's, which already votes). Its pictures come with Docling's classification (a photo, a chart, a
  map, a drawing...).
- **granite-docling**: IBM's 258-million-parameter document model, run through Docling's VLM pipeline. It reads the
  page picture and writes the page out whole: an OCR-like reader of its own family, slow on a CPU (tens of seconds a
  page) but small enough for a laptop.

Docling's models are downloaded into the engines folder's `models\\docling` (not Git), as plain files: the
Hugging Face cache would make Windows symbolic links, which an ordinary account isn't allowed to make. The
installer's "AI models" part downloads them all (fetch_models: the layout model, TableFormer, the picture classifier,
granite-docling's weights); a reading never does: until they're here, the engine says it isn't ready (available_*).

Docling's elements carry one box each (a paragraph's covers its lines), so their words get no box of their own and
are compared in Docling's reading order (align.py lets a reader without positions agree in its own order). Tables
keep their cells' boxes.
"""

from __future__ import annotations

import os
from pathlib import Path

from ..model import PageReading, TableGrid, Word
from . import MODELS as ENGINE_MODELS
from .where import device


MODELS = ENGINE_MODELS / "docling"
# Which of Docling's models each engine needs: its standard pipeline, and granite-docling alone.
STANDARD = dict(with_layout=True, with_tableformer=True, with_picture_classifier=True, with_easyocr=True)
GRANITE = dict(with_layout=False, with_tableformer=False, with_picture_classifier=False, with_granitedocling=True)


def _marker(which: dict) -> Path:
    """The file written once the models `which` names are downloaded."""
    return MODELS / (".have-" + "-".join(sorted(k for k, v in which.items() if v)))


def models_here() -> bool:
    """Docling's models and granite-docling's are in the engines' models folder (what the installer looks for)."""
    return _marker(STANDARD).is_file() and _marker(GRANITE).is_file()


def fetch_models() -> None:
    """Download Docling's models and granite-docling's into MODELS, skipping what's already there. Run by the
    installer, in this Python (.venv-torch)."""
    _models(**STANDARD)
    _models(**GRANITE)


def _models(**which) -> Path:
    """The folder of Docling's models, downloading the ones asked for that aren't there yet."""
    from docling.utils.model_downloader import download_models

    marker = _marker(which)
    if not marker.is_file():
        MODELS.mkdir(parents=True, exist_ok=True)
        download_models(output_dir=MODELS, progress=False, with_code_formula=False, with_rapidocr=False, **which)
        marker.write_text("downloaded\n", encoding="utf-8")
    return MODELS


def _threads() -> int:
    return max(1, int(os.environ.get("PDF_CROSSCHECK_THREADS", "1") or 1))


def _version() -> str:
    import importlib.metadata

    return importlib.metadata.version("docling")


def _top_left(bbox, page_height: float) -> tuple[float, float, float, float]:
    """A Docling box in top-left PDF points, whatever corner it counts from."""
    if hasattr(bbox, "to_top_left_origin"):
        bbox = bbox.to_top_left_origin(page_height=page_height)
    return round(float(bbox.l), 2), round(float(bbox.t), 2), round(float(bbox.r), 2), round(float(bbox.b), 2)


def _readings(document, pages: list[int], sizes: dict, with_tables: bool = True) -> list[PageReading]:
    """Docling's document, page by page: its text in reading order (one line per element), its tables, its pictures
    (with their classification, when there is one)."""
    from docling_core.types.doc import PictureItem, TableItem

    found = {n: PageReading(n, *sizes[n]) for n in pages}
    line_no = 0
    for item, _level in document.iterate_items():
        if not getattr(item, "prov", None):
            continue
        page_no = int(item.prov[0].page_no)
        if page_no not in found:
            continue
        height = sizes[page_no][1]
        if isinstance(item, TableItem):
            grid = _table(item, height)
            if grid:
                if with_tables:
                    found[page_no].tables.append(grid)
                # Its cells' words vote like any others, row by row (the order the other readers give a table).
                for row in grid.texts:
                    line_no += 1
                    found[page_no].words += [Word(w, line=line_no) for cell in row for w in cell.split()]
            continue
        if isinstance(item, PictureItem):
            kinds = [c.class_name for a in getattr(item, "annotations", []) or []
                     for c in getattr(a, "predicted_classes", [])[:1]]
            found[page_no].pictures.append({"box": _top_left(item.prov[0].bbox, height),
                                            "text": f"Docling sees: {kinds[0].replace('_', ' ')}" if kinds else ""})
            continue
        text = getattr(item, "text", "") or ""
        if text.strip():
            line_no += 1
            found[page_no].words += [Word(w, line=line_no) for w in text.split()]
    return [found[n] for n in pages]


def _table(item, page_height: float) -> TableGrid | None:
    """A Docling table as a grid: each row's cell boxes (None where a merged cell continues), and its text."""
    data = item.data
    rows_n, cols_n = int(data.num_rows), int(data.num_cols)
    if not rows_n or not cols_n:
        return None
    rows: list[list] = [[None] * cols_n for _ in range(rows_n)]
    texts = [[""] * cols_n for _ in range(rows_n)]
    for cell in data.table_cells:
        r, c = int(cell.start_row_offset_idx), int(cell.start_col_offset_idx)
        if r < rows_n and c < cols_n and cell.bbox is not None:
            rows[r][c] = _top_left(cell.bbox, page_height)
            texts[r][c] = cell.text or ""
    return TableGrid(_top_left(item.prov[0].bbox, page_height), rows, texts)


# --- Docling ---------------------------------------------------------------------------------------------------------

NOT_DOWNLOADED = "its models aren't downloaded yet: Install PDF engines (the AI models part)"


def available_docling() -> tuple[bool, str]:
    """Ready only with its models downloaded: a reading never downloads them on its own (the installer asks)."""
    import docling  # noqa: F401

    if not _marker(STANDARD).is_file():
        return False, NOT_DOWNLOADED
    return True, _version()


def runs(pages: list[int], scans: frozenset[int] = frozenset()) -> list[tuple[int, int]]:
    """The pages as runs of consecutive pages, each (first, last), a run never mixing scans with other pages: Docling
    reads a page range (given the range from the first page asked for to the last it read every page between: pages
    57, 87 and 111 of a scanned book, 55 pages OCR'd and stopped for taking too long), and only scans are OCR'd.

    >>> runs([57, 87, 111]), runs([3, 4, 5, 9, 10]), runs([7])
    ([(57, 57), (87, 87), (111, 111)], [(3, 5), (9, 10)], [(7, 7)])
    >>> runs([1, 2, 3, 4, 5], scans=frozenset({3, 4}))
    [(1, 2), (3, 4), (5, 5)]
    """
    found: list[list[int]] = []
    for n in sorted(set(pages)):
        if found and n == found[-1][1] + 1 and (n in scans) == (found[-1][1] in scans):
            found[-1][1] = n
        else:
            found.append([n, n])
    return [(a, b) for a, b in found]


def read_docling(pdf: Path, pages: list[int], work: Path, infos) -> list[PageReading]:
    """Docling's text, tables and picture kinds. Its OCR is on for scans only: turned on for a page with a text layer
    (it was, for every page of a reading with any picture in it), its OCR's words replaced the text layer's, and a
    born-digital book's page came out with dozens of errors ("However;", "consideration:", "ofhouseholds", "+500" for
    "±500") that voted as a text reader's. The words inside a picture on such a page are the OCR engines' to read."""
    from docling.datamodel.accelerator_options import AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    sizes = {i.page: (i.width, i.height) for i in infos}
    kinds = {i.page: i.kind for i in infos}
    scans = frozenset(n for n in pages if kinds.get(n) == "scan")
    converters = {}

    def converter(ocr: bool):
        if ocr not in converters:
            options = PdfPipelineOptions(artifacts_path=str(_models(**STANDARD)))
            options.do_ocr = ocr
            options.do_table_structure = True
            options.do_picture_classification = True
            options.accelerator_options = AcceleratorOptions(num_threads=_threads(), device=device())
            converters[ocr] = DocumentConverter(
                format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
        return converters[ocr]

    readings = []
    for first, last in runs(pages, scans):
        result = converter(first in scans).convert(str(pdf), page_range=(first, last))
        readings += _readings(result.document, [n for n in pages if first <= n <= last], sizes)
    # On a scan Docling's words are its OCR's (EasyOCR's family): it keeps its tables there, and no words.
    for reading in readings:
        if kinds.get(reading.page) == "scan":
            reading.words = []
    return readings


# --- granite-docling -------------------------------------------------------------------------------------------------

def available_granite_docling() -> tuple[bool, str]:
    from docling.datamodel import vlm_model_specs

    if not hasattr(vlm_model_specs, "GRANITEDOCLING_TRANSFORMERS"):
        return False, "this Docling has no granite-docling"
    if not _marker(GRANITE).is_file():
        return False, NOT_DOWNLOADED
    return True, f"granite-docling-258M (docling {_version()})"


# Generation for granite-docling: Docling's spec decodes greedily with no repetition penalty, and on a page of a deed
# form's blanks the model wrote the same thing over and over until it ran out of room (701 seconds, then the page's
# last two thirds missing, unsaid). Docling's own newer page conversion uses 1.05; with it the page took 102 seconds
# and came out whole, and three dense pages of a handbook came out the same word for word.
GRANITE_GENERATION = {"repetition_penalty": 1.05}


def read_granite_docling(pdf: Path, pages: list[int], work: Path, infos) -> list[PageReading]:
    from docling.datamodel import vlm_model_specs
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import VlmPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.pipeline.vlm_pipeline import VlmPipeline

    import torch

    torch.set_num_threads(_threads())
    sizes = {i.page: (i.width, i.height) for i in infos}
    spec = vlm_model_specs.GRANITEDOCLING_TRANSFORMERS
    spec = spec.model_copy(update={"extra_generation_config": {**spec.extra_generation_config, **GRANITE_GENERATION}})
    from docling.datamodel.accelerator_options import AcceleratorOptions

    options = VlmPipelineOptions(vlm_options=spec, artifacts_path=str(_models(**GRANITE)))
    # Docling's own default is "auto", which takes a video card whenever PyTorch sees one, full or not: runner.py
    # decides instead (gpu.py), and the processor is used unless it chose the card.
    options.accelerator_options = AcceleratorOptions(num_threads=_threads(), device=device())
    converter = DocumentConverter(format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_cls=VlmPipeline, pipeline_options=options)})
    found = []
    for number in pages:      # a page at a time: a model writing a whole page is easier to stop and to keep
        result = converter.convert(str(pdf), page_range=(number, number))
        found += _readings(result.document, [number], sizes, with_tables=True)
    return found
