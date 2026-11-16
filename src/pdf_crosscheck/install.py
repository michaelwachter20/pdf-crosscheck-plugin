"""Installing the engines: what each part is, where it comes from, about how big it is, whether it's here, and how to
put it here. `python -m pdf_crosscheck install` lists what's missing; `install --yes` installs it (the window's
"Install PDF engines" page asks first, then runs that).

Everything goes into the plug-in's own folder, never into the computer's Python or Program Files: its two Pythons
(.venv, .venv-torch), and `tools\\` for Poppler, a Java runtime and the Node engines. The one exception is Tesseract,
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
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from . import programs
from .engines import ROOT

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
         "pypi.org and download.pytorch.org (CPU builds), into .venv-torch; their models come on first use"),
    Part("poppler", "Poppler", "pdftotext", 45, "Poppler for Windows (GitHub releases), into tools\\poppler"),
    Part("java", "Java runtime", "for OpenDataLoader and Tabula", 50, "Eclipse Temurin 21 JRE, into tools\\java"),
    Part("node", "Node engines", "LiteParse, pdf2md", 60, "npm, into tools\\node (needs Node.js on the computer)"),
    Part("tesseract", "Tesseract OCR", "Tesseract (and OCRmyPDF, img2table use it)", 80,
         "UB Mannheim's Windows installer, through winget"),
)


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
    return False


# --- installing --------------------------------------------------------------------------------------------------

def _run(command: list[str], say, cwd: Path | None = None) -> None:
    """Run a command, passing its lines on as they come. Raises RuntimeError when it fails."""
    process = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
    last = ""
    for line in process.stdout:
        line = line.rstrip()
        if line and not line.startswith(("  Downloading", "  Using cached", "Requirement already")):
            say("    " + line[:150])
        last = line or last
    if process.wait() != 0:
        raise RuntimeError(f"{Path(command[0]).name} failed: {last[:200]}")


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
    if not is_here(part):
        raise RuntimeError("it was installed, but still can't be found")


def missing() -> list[Part]:
    return [part for part in PARTS if not is_here(part)]


def main(yes: bool, say=print) -> int:
    """List what's missing; with `yes`, install it, one part at a time, saying how each went."""
    gone = missing()
    if not gone:
        say("Every PDF engine part is installed. (PdfCraft comes with ArtCraft: Project Analyzer's What's installed.)")
        return 0
    total = sum(p.size_mb for p in gone)
    say(f"Missing: {len(gone)} part{'s' if len(gone) != 1 else ''}, about {total / 1000:.1f} GB in all." if total >= 1000
        else f"Missing: {len(gone)} part{'s' if len(gone) != 1 else ''}, about {total} MB in all.")
    for part in gone:
        size = f"{part.size_mb / 1000:.1f} GB" if part.size_mb >= 1000 else f"{part.size_mb} MB"
        say(f"  {part.title:16} {size:>8}   {part.engines}")
        say(f"  {'':16} {'':>8}   from {part.source}")
    if not yes:
        say('\nNothing was downloaded. "Install PDF engines" (or `install --yes`) installs them.')
        return 0
    failed = 0
    for part in gone:
        say(f"\nInstalling {part.title}...")
        try:
            install(part, say)
            say(f"  {part.title}: installed.")
        except Exception as error:  # noqa: BLE001 - one part failing doesn't stop the others
            failed += 1
            say(f"  {part.title}: not installed. {error}")
    say("\nDone." if not failed else f"\n{failed} part{'s' if failed != 1 else ''} couldn't be installed (above).")
    return 1 if failed else 0
