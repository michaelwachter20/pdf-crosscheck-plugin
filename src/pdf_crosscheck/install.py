"""Installing the engines: what each part is, where it comes from, about how big it is, whether it's here, and how to
put it here. `python -m pdf_crosscheck install` lists what's missing; `install --yes` installs it (the window's
"Install PDF engines" page asks first, then runs that).

Everything goes into the engines folder (places.py: the plug-in's own folder unless the person chose another with
`install --to FOLDER`), never into the computer's Python or Program Files: the engines' two Pythons (.venv-engines,
.venv-torch: with an NVIDIA video card of 4 GB or more, PyTorch's CUDA build for it, gpu.py), `tools\\` for Poppler, a Java runtime and the Node engines, and `models\\` for the AI models (each
engine module downloads its own: fetch_models). The two Pythons are built from a Python their packages are published
for (places.engine_python: 3.12 when the computer's newest is 3.15), and one built from another version is made
again. The one exception is Tesseract,
which has a Windows installer of its own (it asks Windows for permission). PdfCraft comes with ArtCraft, which
Project Analyzer's "What's installed" page sets up.

Downloads come only from the projects' own places: pypi.org and download.pytorch.org (Python packages; PyTorch's
NVIDIA build brings NVIDIA's CUDA libraries from pypi.nvidia.com), the Eclipse
Temurin builds (Java, checked against its published SHA-256), Poppler for Windows' GitHub releases, npm, and the
models' own places (Hugging Face; RapidOCR's medium models from modelscope.cn, checked against the SHA-256 RapidOCR
lists). Certificates are checked against Windows' own list, never turned off (download.py). A zip is unpacked only
when none of its files would land outside its folder.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import textwrap
import zipfile
from dataclasses import dataclass
from pathlib import Path

from . import download
from . import gpu
from . import programs
from . import places
from .engines import ROOT, model_env
from .places import LIGHT, TORCH

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
NODE_PACKAGES = ("@llamaindex/liteparse@2.21.4", "@opendocsg/pdf2md@0.4.0")
JAVA_API = ("https://api.adoptium.net/v3/assets/latest/21/hotspot?architecture=x64&image_type=jre&os=windows"
            "&vendor=eclipse")
POPPLER_API = "https://api.github.com/repos/oschwartz10612/poppler-windows/releases/latest"
TORCH_INDEX = "https://download.pytorch.org/whl/cpu"


@dataclass(frozen=True)
class Part:
    key: str
    title: str
    engines: str           # the engines it brings, in words
    size_mb: int           # about how much it downloads and unpacks
    source: str


PARTS = (
    Part("python", "Light engines", "pypdf, PyMuPDF, OCRmyPDF, Windows OCR, docTR, RapidOCR, OpenDataLoader, Camelot, "
         "Tabula, img2table", 1400, "pypi.org, into the engines' own Python (.venv-engines)"),
    Part("torch", "PyTorch engines", "EasyOCR, Florence-2, Docling, granite-docling, PaddleOCR-VL", 2500,
         "pypi.org and download.pytorch.org, into .venv-torch: PyTorch's NVIDIA (CUDA) build when there's an NVIDIA "
         "video card of 4 GB or more, about 2.5 GB more, else its processor build; their models are the AI models "
         "part"),
    Part("poppler", "Poppler", "pdftotext", 45, "Poppler for Windows (GitHub releases), into tools\\poppler"),
    Part("java", "Java runtime", "for OpenDataLoader and Tabula", 50, "Eclipse Temurin 21 JRE, into tools\\java"),
    Part("node", "Node engines", "LiteParse, pdf2md", 60, "npm, into tools\\node (needs Node.js on the computer)"),
    Part("tesseract", "Tesseract OCR", "Tesseract (and OCRmyPDF, img2table use it)", 80,
         "UB Mannheim's Windows installer, through winget"),
    # Last: it needs the two Pythons above. Without it the engines that need a model are left out of a reading.
    Part("models", "AI models", "EasyOCR, docTR, Docling, Florence-2, granite-docling, PaddleOCR medium, "
         "PaddleOCR-VL", 4300,
         "Hugging Face, EasyOCR's and docTR's own releases and RapidOCR's (modelscope.cn), into models\\ (needs the "
         "light and PyTorch engines)"),
)

# The engine modules that download their own models (fetch_models) and say whether they're here (models_here), and
# the Python each runs in.
MODEL_MODULES = (("more_ocr", LIGHT, "docTR and PaddleOCR's medium models"),
                 ("torch_engines", TORCH, "EasyOCR and Florence-2"),
                 ("docling_engines", TORCH, "Docling and granite-docling"), ("vl_engines", TORCH, "PaddleOCR-VL"))

# PyTorch's NVIDIA builds, newest first, by the CUDA each needs the card's driver to run (gpu.driver_cuda). Not every
# one has every PyTorch for every Python, so they're tried in turn.
CUDA_INDEXES = (("13.4", "cu134"), ("13.2", "cu132"), ("13.0", "cu130"), ("12.8", "cu128"), ("12.6", "cu126"))


def cuda_indexes(driver: str) -> list[str]:
    """PyTorch's CUDA package indexes a driver that runs CUDA `driver` can use, newest first.

    >>> cuda_indexes("13.2")
    ['https://download.pytorch.org/whl/cu132', 'https://download.pytorch.org/whl/cu130', 'https://download.pytorch.org/whl/cu128', 'https://download.pytorch.org/whl/cu126']
    >>> cuda_indexes("")
    []
    """
    def number(version: str) -> tuple[int, ...]:
        return tuple(int(p) for p in version.split(".") if p.isdigit())

    if not driver:
        return []
    return [f"https://download.pytorch.org/whl/{tag}" for needs, tag in CUDA_INDEXES if number(needs) <= number(driver)]


def wants_card() -> gpu.Card | None:
    """The NVIDIA card PyTorch's CUDA build is for, when the AI models may use one (gpu.allowed) and there is one of
    4 GB or more."""
    return gpu.best() if gpu.allowed() else None


def dist_version(venv: Path, name: str) -> str:
    """An installed package's version in `venv`, from its dist-info folder's name, without starting that Python."""
    site = venv / "Lib" / "site-packages"
    for found in site.glob(f"{name}-*.dist-info") if site.is_dir() else ():
        return found.name[len(name) + 1:-len(".dist-info")]
    return ""


def _python(folder: str) -> Path:
    return places.python_in(folder)


def opencv_requirement() -> str:
    """The OpenCV line of requirements/engines.txt (the contrib build, which img2table needs).

    >>> opencv_requirement()
    'opencv-contrib-python>=5,<6'
    """
    for line in (ROOT / "requirements" / "engines.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("opencv-contrib-python"):
            return line.split("#", 1)[0].strip()
    raise RuntimeError("requirements/engines.txt has no opencv-contrib-python line")


def _right_version(folder: str) -> bool:
    """The engines' Python in `folder` was built from a Python its packages are published for."""
    return places.venv_version(places.engines_home() / folder) in places.SUPPORTED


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
        return _right_version(LIGHT) and _imports(_python(LIGHT), ["pdfplumber", "pypdf", "pymupdf", "ocrmypdf", "onnxtr", "rapidocr",
                                           "camelot", "tabula", "img2table", "opendataloader_pdf", "deskew",
                                           "cv2.ximgproc"])
    if part.key == "torch":
        venv = places.engines_home() / TORCH
        # transformers 5 (PaddleOCR-VL needs it); and with an NVIDIA card, PyTorch's build for it.
        major = dist_version(venv, "transformers").split(".")[0]
        new_enough = major.isdigit() and int(major) >= 5
        return (_right_version(TORCH) and new_enough and (not wants_card() or bool(gpu.torch_build(venv)))
                and _imports(_python(TORCH), ["torch", "easyocr", "transformers", "docling"]))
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

def work_folders() -> dict[str, Path]:
    """Where the installer's downloads wait and unpack: in the engines folder, not on C:. pip keeps every download in
    %LOCALAPPDATA%\\pip\\cache and unpacks in %TEMP%, both on C:, so with the engines on another drive a full install
    still put several GB on C: (PyTorch alone is ~0.5 GB of downloads, unpacked several times over)."""
    work = places.engines_home() / ".install"
    return {"pip": work / "pip-cache", "npm": work / "npm-cache", "temp": work / "temp"}


def install_env(env: dict | None = None) -> dict:
    """The environment every download runs in: pip's cache, npm's cache and the temporary folder in the engines
    folder's `.install` (work_folders)."""
    folders = work_folders()
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
    return {**(env or os.environ), "PIP_CACHE_DIR": str(folders["pip"]), "npm_config_cache": str(folders["npm"]),
            "TEMP": str(folders["temp"]), "TMP": str(folders["temp"]), "PIP_DISABLE_PIP_VERSION_CHECK": "1"}


def _run(command: list[str], say, cwd: Path | None = None, env: dict | None = None) -> None:
    """Run a command, passing its lines on as they come, its downloads kept off C: (install_env). Raises
    RuntimeError when it fails."""
    process = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               encoding="utf-8", errors="replace", creationflags=NO_WINDOW, env=install_env(env))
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


def _make_python(folder: str, say) -> Path:
    """The engines' Python in `folder`, made from a Python their packages are published for. One made from another
    version (3.15, where onnxruntime and scikit-image had no packages) is thrown away and made again: pip can't
    change a Python's version, and its half-installed packages are no use."""
    venv = places.engines_home() / folder
    have = places.venv_version(venv)
    if venv.exists() and have not in places.SUPPORTED:
        said = f"Python {have[0]}.{have[1]}" if have else "a Python that can't say its version"
        say(f"    {folder} was made with {said}, which the engines' packages aren't published for: making it again")
        shutil.rmtree(venv)
    if not _python(folder).is_file():
        base = places.engine_python()
        say(f"    Making {folder} from {base}")
        _run([str(base), "-m", "venv", str(venv)], say)
        _run([str(_python(folder)), "-m", "pip", "install", "--progress-bar", "off", "--disable-pip-version-check",
              "--upgrade", "pip"], say)
    return _python(folder)


def _card_torch(python: Path, card: gpu.Card, say) -> None:
    """Put PyTorch's build for the NVIDIA card in place of the processor build: torch and torchvision from the newest
    of PyTorch's CUDA indexes the card's driver runs that has them for this Python (its index alone, so pypi.org's
    processor build can't win on a newer version number). The other packages stay as they are."""
    say(f"    {card.name} ({card.total_gb} GB, its driver runs CUDA {card.cuda or '?'}): PyTorch's build for it")
    tried = []
    for index in cuda_indexes(card.cuda):
        try:
            _run([str(python), "-m", "pip", "install", "--progress-bar", "off", "--disable-pip-version-check",
                  "--upgrade", "torch", "torchvision", "--index-url", index], say)
        except RuntimeError as error:
            tried.append(f"{index.rsplit('/', 1)[-1]}: {error}")
            continue
        if gpu.torch_build(places.engines_home() / TORCH):
            return
    raise RuntimeError("no PyTorch build for this card's driver could be installed ("
                       + ("; ".join(tried) or "its driver doesn't say which CUDA it runs") + "); the AI models still "
                       "run on the processor. Updating NVIDIA's driver may help, or set PDF_CROSSCHECK_DEVICE=cpu")


def _get(url: str) -> bytes:
    """A download, its certificate checked against Windows' own list (download.py)."""
    return download.get(url)


def _unzip(data: bytes, target: Path) -> None:
    """Unpack a zip into `target`, refusing it whole if any file would land outside."""
    temp = work_folders()["temp"]
    temp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=temp) as scratch:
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
        # The plug-in's own code isn't installed into it: every process started in it is given src on PYTHONPATH
        # (runner.py), so it never holds a copy of the code that an update of the plug-in leaves behind.
        python = _make_python(LIGHT, say)
        _run([str(python), "-m", "pip", "install", "--progress-bar", "off",
              "--disable-pip-version-check", "-r", str(ROOT / "requirements" / "engines.txt")], say)
        # Three OpenCV packages (opencv-python, its -headless and -contrib builds) each write the same cv2 folder,
        # and the one pip happened to install last wins. img2table needs contrib's (cv2.ximgproc): put it back last.
        _run([str(python), "-m", "pip", "install", "--progress-bar", "off", "--disable-pip-version-check",
              "--force-reinstall", "--no-deps", opencv_requirement()], say)
    elif part.key == "torch":
        python = _make_python(TORCH, say)
        _run([str(python), "-m", "pip", "install", "--progress-bar", "off",
              "--disable-pip-version-check", "--index-url", TORCH_INDEX, "--extra-index-url", "https://pypi.org/simple",
              "-r", str(ROOT / "requirements" / "torch.txt")], say)
        card = wants_card()
        if card and not gpu.torch_build(places.engines_home() / TORCH):
            _card_torch(python, card, say)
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
        # Only winget's own source: without it winget also searches the Microsoft Store's, and where the network
        # inspects HTTPS that search fails on the Store's pinned certificate and stops the whole install.
        _run([winget, "install", "--id", "UB-Mannheim.TesseractOCR", "-e", "--source", "winget",
              "--accept-source-agreements", "--accept-package-agreements"], say)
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
            return str(path.relative_to(places.engines_home()))
        except ValueError:
            return str(path)

    if part.key == "python":
        return short(places.engines_home() / LIGHT)
    if part.key == "torch":
        return short(places.engines_home() / TORCH)
    if part.key == "poppler":
        return short(programs.find("pdftotext"))
    if part.key == "java":
        return short(programs.find("java"))
    if part.key == "node":
        return short(programs.tools_folder() / "node")
    if part.key == "tesseract":
        return short(programs.find("tesseract"))
    if part.key == "models":
        return short(places.engines_home() / "models")
    return ""


def _size(mb: int) -> str:
    return f"{mb / 1000:.1f} GB" if mb >= 1000 else f"{mb} MB"


def listing(say=print) -> list[Part]:
    """Every part: what's installed (and where), then what's missing (its size and where it comes from). Returns the
    missing ones."""
    here = [(part, is_here(part)) for part in PARTS]
    gone = [part for part, ok in here if not ok]
    say(f"ENGINES FOLDER  {places.engines_home()}")
    say("")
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
    # PdfCraft isn't installed from here (the ArtCraft Launcher installs it, in a folder of the person's choosing),
    # so it's under the heading that's true of it, with where it was found or how to get it.
    pdfcraft = programs.find("pdfcraft")
    if pdfcraft:
        say(f"  + {'PdfCraft':16} PdfCraft text, PdfCraft OCR (from the ArtCraft Launcher)")
        say(f"    {'':16} in {pdfcraft}")
    say("")
    say("MISSING" + (f": about {_size(sum(p.size_mb for p in gone))} in all" if gone else ""))
    if not gone and pdfcraft:
        say("  nothing: every part is installed")
    if not pdfcraft:
        lines = textwrap.wrap("PdfCraft text, PdfCraft OCR: not installed from here. Install it with the ArtCraft "
                              "Launcher (https://getartcraft.com); in a folder of your own, Windows records it and "
                              "it's found there, or tell Project Analyzer's What's installed where it is (It's "
                              "elsewhere)", 70)
        say(f"  x {'PdfCraft':16} {lines[0]}")
        for more in lines[1:]:
            say(f"    {'':16} {more}")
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
    # The downloads' waiting room: emptied once everything is in; kept after a failure, so trying again doesn't
    # download what already came.
    work = work_folders()
    shutil.rmtree(work["temp"], ignore_errors=True)
    if not failed:
        shutil.rmtree(work["temp"].parent, ignore_errors=True)
    say("\nDone." if not failed else f"\n{failed} part{'s' if failed != 1 else ''} couldn't be installed (above).")
    return 1 if failed else 0
