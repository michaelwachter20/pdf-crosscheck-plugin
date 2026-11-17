"""Installing the engines: what each part is, where it comes from, about how big it is, whether it's here, and how to
put it here. `python -m pdf_crosscheck install` lists what's missing; `install --yes` installs it (the window's
"Install PDF engines" page asks first, then runs that).

Everything goes into the plug-in's own folder, never into the computer's Python or Program Files: its two Pythons
(.venv, .venv-torch), `tools\\` for Poppler, a Java runtime and the Node engines, and `models\\` for the AI models
(each engine module downloads its own: fetch_models). The one exception is Tesseract,
which has a Windows installer of its own (it asks Windows for permission). PdfCraft comes with ArtCraft, which
Project Analyzer's "What's installed" page sets up.

Downloads come only from the projects' own places: pypi.org and download.pytorch.org (Python packages), the Eclipse
Temurin builds (Java, checked against its published SHA-256), Poppler for Windows' GitHub releases, npm. A zip is
unpacked only when none of its files would land outside its folder.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from . import programs
from .engines import ROOT, model_env

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
NODE_PACKAGES = ("@llamaindex/liteparse@2.19.0", "@opendocsg/pdf2md@0.4.0")
JAVA_API = ("https://api.adoptium.net/v3/assets/latest/21/hotspot?architecture=x64&image_type=jre&os=windows"
            "&vendor=eclipse")
POPPLER_API = "https://api.github.com/repos/oschwartz10612/poppler-windows/releases/latest"
TORCH_INDEX = "https://download.pytorch.org/whl/cpu"
USER_AGENT = "pdf-crosscheck-plugin"


@dataclass(frozen=True)
class Part:
    key: str
    title: str
    engines: str           # the engines it brings, in words
    size_mb: int           # about how much it downloads and unpacks
    source: str


PARTS = (
    Part("python", "Light engines", "pypdf, PyMuPDF, OCRmyPDF, Windows OCR, docTR, RapidOCR, OpenDataLoader, Camelot, "
         "Tabula, img2table", 1400, "pypi.org, into the plug-in's own Python (.venv)"),
    Part("torch", "PyTorch engines", "EasyOCR, Florence-2, Docling, granite-docling", 2500,
         "pypi.org and download.pytorch.org (CPU builds), into .venv-torch; their models are the AI models part"),
    Part("poppler", "Poppler", "pdftotext", 45, "Poppler for Windows (GitHub releases), into tools\\poppler"),
    Part("java", "Java runtime", "for OpenDataLoader and Tabula", 50, "Eclipse Temurin 21 JRE, into tools\\java"),
    Part("node", "Node engines", "LiteParse, pdf2md", 60, "npm, into tools\\node (needs Node.js on the computer)"),
    Part("tesseract", "Tesseract OCR", "Tesseract (and OCRmyPDF, img2table use it)", 80,
         "UB Mannheim's Windows installer, through winget"),
    # Last: it needs the two Pythons above. Without it the engines that need a model are left out of a reading.
    Part("models", "AI models", "EasyOCR, docTR, Docling, Florence-2, granite-docling", 2200,
         "Hugging Face and EasyOCR's and docTR's own releases, into models\\ (needs the light and PyTorch engines)"),
)

# The engine modules that download their own models (fetch_models) and say whether they're here (models_here), and
# the Python each runs in.
MODEL_MODULES = (("more_ocr", ".venv", "docTR"), ("torch_engines", ".venv-torch", "EasyOCR and Florence-2"),
                 ("docling_engines", ".venv-torch", "Docling and granite-docling"))


def _python(folder: str) -> Path:
    return ROOT / folder / "Scripts" / "python.exe"


def _imports(python: Path, modules: list[str]) -> bool:
    if not python.is_file():
        return False
    code = "import importlib.util, sys; sys.exit(0 if all(importlib.util.find_spec(m) for m in %r) else 1)" % modules
    try:
        return subprocess.run([str(python), "-c", code], capture_output=True, timeout=120,
                              creationflags=NO_WINDOW).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def is_here(part: Part) -> bool:
    if part.key == "python":
        return _imports(_python(".venv"), ["pdfplumber", "pypdf", "pymupdf", "ocrmypdf", "onnxtr", "rapidocr",
                                           "camelot", "tabula", "img2table", "opendataloader_pdf", "deskew"])
    if part.key == "torch":
        return _imports(_python(".venv-torch"), ["torch", "easyocr", "transformers", "docling"])
    if part.key == "poppler":
        return programs.find("pdftotext") is not None
    if part.key == "java":
        return programs.find("java") is not None
    if part.key == "node":
        base = programs.tools_folder() / "node" / "node_modules"
        return all((base / name.rsplit("@", 1)[0] / "package.json").is_file() for name in NODE_PACKAGES)
    if part.key == "tesseract":
        return programs.find("tesseract") is not None
    if part.key == "models":
        import importlib

        return all(importlib.import_module(f"pdf_crosscheck.engines.{module}").models_here()
                   for module, _python_folder, _what in MODEL_MODULES)
    return False


# --- installing --------------------------------------------------------------------------------------------------

def _run(command: list[str], say, cwd: Path | None = None, env: dict | None = None) -> None:
    """Run a command, passing its lines on as they come. Raises RuntimeError when it fails."""
    process = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               encoding="utf-8", errors="replace", creationflags=NO_WINDOW, env=env)
    last = ""
    for line in process.stdout:
        line = line.rstrip()
        if line and not line.startswith(("  Downloading", "  Using cached", "Requirement already")) \
                and not _noise(line):
            say("    " + line[:150])
        last = line or last
    if process.wait() != 0:
        raise RuntimeError(f"{Path(command[0]).name} failed: {last[:200]}")


def _noise(line: str) -> bool:
    """A line that says nothing to the person, kept out of the log in case a library prints it anyway: a progress bar
    ("Fetching 11 files:  73%|###  | 8/11"), a library's suggestion to install its faster downloader, or the source
    line Python prints under a warning.

    >>> [_noise(t) for t in ("Fetching 11 files:  73%|###  | 8/11 [00:00<00:00]",
    ...                      "Xet Storage is enabled for this repo, but the 'hf_xet' package is not installed.",
    ...                      "  w_ih = torch.quantize_per_tensor(", "Successfully installed torch-2.9.0")]
    [True, True, True, False]
    """
    import re

    return bool(re.search(r"\d+%\|.*\|", line) or "Xet Storage is enabled" in line or "hf_xet" in line
                or re.match(r"\s+\w+ = [\w.]+\($", line))


def _base_python() -> str:
    """The computer's own Python, to make the plug-in's Pythons from (this may be one of them)."""
    return getattr(sys, "_base_executable", sys.executable) or sys.executable


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as answer:
        return answer.read()


def _unzip(data: bytes, target: Path) -> None:
    """Unpack a zip into `target`, refusing it whole if any file would land outside."""
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "download.zip"
        path.write_bytes(data)
        with zipfile.ZipFile(path) as archive:
            dest = target.resolve()
            for name in archive.namelist():
                out = (dest / name).resolve()
                if out != dest and dest not in out.parents:
                    raise RuntimeError(f"the download holds a file that would land outside its folder ({name})")
            target.mkdir(parents=True, exist_ok=True)
            archive.extractall(dest)


def install(part: Part, say=print) -> None:
    """Put one part on this computer. Raises RuntimeError with what went wrong."""
    if part.key == "python":
        if not _python(".venv").is_file():
            _run([_base_python(), "-m", "venv", str(ROOT / ".venv")], say)
        _run([str(_python(".venv")), "-m", "pip", "install", "--progress-bar", "off", "-r",
              str(ROOT / "requirements" / "engines.txt"), "-e", str(ROOT)], say)
    elif part.key == "torch":
        if not _python(".venv-torch").is_file():
            _run([_base_python(), "-m", "venv", str(ROOT / ".venv-torch")], say)
        _run([str(_python(".venv-torch")), "-m", "pip", "install", "--progress-bar", "off", "--index-url", TORCH_INDEX,
              "--extra-index-url", "https://pypi.org/simple", "-r", str(ROOT / "requirements" / "torch.txt")], say)
    elif part.key == "poppler":
        release = json.loads(_get(POPPLER_API))
        asset = next(a for a in release["assets"] if a["name"].lower().endswith(".zip"))
        say(f"    Poppler {release['tag_name']}: {asset['size'] // 2**20} MB")
        _unzip(_get(asset["browser_download_url"]), programs.tools_folder() / "poppler")
    elif part.key == "java":
        build = json.loads(_get(JAVA_API))[0]["binary"]["package"]
        say(f"    {build['name']}: {build['size'] // 2**20} MB")
        data = _get(build["link"])
        if hashlib.sha256(data).hexdigest() != build["checksum"]:
            raise RuntimeError("the Java download doesn't match its published SHA-256: nothing was unpacked")
        _unzip(data, programs.tools_folder() / "java")
    elif part.key == "node":
        npm = shutil.which("npm.cmd") or shutil.which("npm")
        if not npm or not programs.find("node"):
            raise RuntimeError("Node.js isn't installed: get it from nodejs.org (the LTS), then install this again")
        folder = programs.tools_folder() / "node"
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder / "package.json").is_file():
            (folder / "package.json").write_text('{"name": "pdf-crosscheck-node-engines", "private": true}\n',
                                                 encoding="utf-8")
        _run([npm, "install", "--no-fund", "--no-audit", "--loglevel=error", *NODE_PACKAGES], say, cwd=folder)
    elif part.key == "tesseract":
        winget = shutil.which("winget")
        if not winget:
            raise RuntimeError("winget isn't here: get Tesseract from github.com/UB-Mannheim/tesseract/wiki")
        _run([winget, "install", "--id", "UB-Mannheim.TesseractOCR", "-e", "--accept-source-agreements",
              "--accept-package-agreements"], say)
    elif part.key == "models":
        # Each engine module downloads its own, in the Python it runs in (as runner.py starts it), so the files are
        # the ones a reading looks for. Quietly: no progress bars or library warnings in the log, Hugging Face's own
        # notes in the plug-in's models folder too (model_env).
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONWARNINGS": "ignore", "PYTHONIOENCODING": "utf-8",
               **model_env(offline=False)}
        for module, folder, what in MODEL_MODULES:
            if not _python(folder).is_file():
                raise RuntimeError(f"{what} needs {folder}: install the light and PyTorch engines first")
            say(f"    {what}...")
            _run([str(_python(folder)), "-c", f"from pdf_crosscheck.engines import {module} as m; m.fetch_models()"],
                 say, env=env)
    if not is_here(part):
        raise RuntimeError("it was installed, but still can't be found")


def missing() -> list[Part]:
    return [part for part in PARTS if not is_here(part)]


def where(part: Part) -> str:
    """Where an installed part is, in a few words, for the list."""
    def short(path: Path | None) -> str:
        if not path:
            return ""
        try:
            return str(path.relative_to(ROOT))
        except ValueError:
            return str(path)

    if part.key == "python":
        return short(ROOT / ".venv")
    if part.key == "torch":
        return short(ROOT / ".venv-torch")
    if part.key == "poppler":
        return short(programs.find("pdftotext"))
    if part.key == "java":
        return short(programs.find("java"))
    if part.key == "node":
        return short(programs.tools_folder() / "node")
    if part.key == "tesseract":
        return short(programs.find("tesseract"))
    if part.key == "models":
        return short(ROOT / "models")
    return ""


def _size(mb: int) -> str:
    return f"{mb / 1000:.1f} GB" if mb >= 1000 else f"{mb} MB"


def listing(say=print) -> list[Part]:
    """Every part: what's installed (and where), then what's missing (its size and where it comes from). Returns the
    missing ones."""
    here = [(part, is_here(part)) for part in PARTS]
    gone = [part for part, ok in here if not ok]
    say("INSTALLED")
    installed = [part for part, ok in here if ok]
    if not installed:
        say("  nothing yet")
    for part in installed:
        lines = textwrap.wrap(part.engines, 70) or [""]
        say(f"  + {part.title:16} {lines[0]}")
        for more in lines[1:]:
            say(f"    {'':16} {more}")
        say(f"    {'':16} in {where(part)}")
    say("  + PdfCraft         " + ("found: comes with ArtCraft" if programs.find("pdfcraft") else
                                  "missing: it comes with ArtCraft (Project Analyzer's What's installed)"))
    say("")
    say("MISSING" + (f": about {_size(sum(p.size_mb for p in gone))} in all" if gone else ""))
    if not gone:
        say("  nothing: every part is installed")
    for part in gone:
        lines = textwrap.wrap(part.engines, 59) or [""]
        say(f"  x {part.title:16} {_size(part.size_mb):>8}   {lines[0]}")
        for more in [*lines[1:], *textwrap.wrap("from " + part.source, 59)]:
            say(f"    {'':16} {'':>8}   {more}")
    return gone


def main(yes: bool, say=print) -> int:
    """List every part, installed and missing; with `yes`, install the missing ones, one at a time, saying how each
    went."""
    gone = listing(say)
    if not gone:
        return 0
    if not yes:
        # Under 100 characters a line, like the engines page, so it fits the window's results box.
        say("\nNothing was downloaded: this only checked. To install what's missing, tick \"Download and install\n"
            "what's missing\" on this page and press Check again (from the command line: install --yes).")
        return 0
    failed = 0
    for part in gone:
        say(f"\nInstalling {part.title}...")
        try:
            install(part, say)
            say(f"  {part.title}: installed, in {where(part)}.")
        except Exception as error:  # noqa: BLE001 - one part failing doesn't stop the others
            failed += 1
            say(f"  {part.title}: not installed. {error}")
    say("\nDone." if not failed else f"\n{failed} part{'s' if failed != 1 else ''} couldn't be installed (above).")
    return 1 if failed else 0
