"""The engines that run on Node, from the engines' tools folder: LiteParse (built on PDFium: the same family as
pypdfium2) and pdf2md (built on PDF.js, Mozilla's PDF reader: a family of its own).

They're started as `node <the package's own script>`, never through a .cmd file, so no command shell ever sees the
file names.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from pathlib import Path

from .. import programs
from ..model import PageReading, Word, words_from_line

NODE_MODULES = Path("node") / "node_modules"


def _package(name: str) -> Path:
    return programs.tools_folder() / NODE_MODULES / name


def _script(name: str) -> Path | None:
    """The package's command-line script, from its package.json "bin"."""
    folder = _package(name)
    try:
        data = json.loads((folder / "package.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    bin_ = data.get("bin")
    target = next(iter(bin_.values())) if isinstance(bin_, dict) else bin_
    return folder / target if target and (folder / target).is_file() else None


def _version(name: str) -> str:
    try:
        return json.loads((_package(name) / "package.json").read_text(encoding="utf-8")).get("version", "")
    except (OSError, ValueError):
        return ""


def _ready(name: str) -> tuple[bool, str]:
    node = programs.find("node")
    if not node:
        return False, "Node isn't installed"
    if not _script(name):
        return False, f"{name} isn't in the tools folder"
    return True, _version(name)


# --- LiteParse -------------------------------------------------------------------------------------------------------

def available_liteparse() -> tuple[bool, str]:
    return _ready("@llamaindex/liteparse")


def read_liteparse(pdf: Path, pages: list[int], work: Path, infos) -> list[PageReading]:
    """LiteParse's text items (runs of text with their box, font and size) split into words. OCR is off: LiteParse's
    OCR is Tesseract, which already votes. It stops after 1000 pages unless told how many (--max-pages): without
    that, a 5,425-page book came back with every page past the 1000th empty."""
    node, script = programs.find("node"), _script("@llamaindex/liteparse")
    with tempfile.TemporaryDirectory(dir=work) as scratch:
        out = Path(scratch) / "lit.json"
        programs.run(node, [str(script), "parse", str(pdf), "--format", "json", "--no-ocr", "--target-pages",
                            ",".join(map(str, pages)), "--max-pages", str(max(pages)), "-o", str(out)],
                     timeout=120 + 2 * len(pages))
        data = json.loads(out.read_text(encoding="utf-8"))
    read = {}
    for page in data.get("pages", []):
        words = []
        for item in page.get("text_items", []):
            box = (item["x"], item["y"], item["x"] + item["width"], item["y"] + item["height"])
            words += words_from_line(item.get("text", ""), box, size=item.get("font_size"),
                                     bold="bold" in str(item.get("font_name", "")).lower())
        read[int(page["page"])] = PageReading(int(page["page"]), float(page["width"]), float(page["height"]), words)
    sizes = {i.page: (i.width, i.height) for i in infos}
    return [read.get(n) or PageReading(n, *sizes[n]) for n in pages]


# --- pdf2md ----------------------------------------------------------------------------------------------------------

def available_pdf2md() -> tuple[bool, str]:
    return _ready("@opendocsg/pdf2md")


_MARKUP = re.compile(r"^\s{0,3}(#{1,6}\s+|[-*+]\s+|>\s+)|[*_`]+|\|")


def read_pdf2md(pdf: Path, pages: list[int], work: Path, infos) -> list[PageReading]:
    """pdf2md's Markdown, its markup taken off, page by page (it reads the whole PDF; the pages asked for are kept).
    It gives no word positions."""
    node, script = programs.find("node"), _script("@opendocsg/pdf2md")
    sizes = {i.page: (i.width, i.height) for i in infos}
    with tempfile.TemporaryDirectory(dir=work) as scratch:
        inbox, outbox = Path(scratch) / "in", Path(scratch) / "out"
        inbox.mkdir()
        outbox.mkdir()
        shutil.copyfile(pdf, inbox / "source.pdf")
        programs.run(node, [str(script), f"--inputFolderPath={inbox}", f"--outputFolderPath={outbox}"],
                     timeout=120 + 3 * max(pages))
        text = (outbox / "source.md").read_text(encoding="utf-8", errors="replace")
    parts = text.split("<!-- PAGE_BREAK -->")
    found = []
    for n in pages:
        part = parts[n - 1] if n - 1 < len(parts) else ""
        words = [Word(w, line=k) for k, line in enumerate(part.splitlines(), start=1)
                 for w in _MARKUP.sub(" ", line).split()]
        found.append(PageReading(n, *sizes[n], words))
    return found
