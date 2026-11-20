"""Where the engines live, which Python they're built with, and where a reading works.

**Where a reading works.** Everything a reading writes besides its Markdown (its work folder with the PDF's copy and
the page pictures, the kept readings, every engine's temporary files) goes into the output folder's
`.pdf-crosscheck`, so it's on the output's drive and not C: (reading_places).

**The engines folder.** Everything the installer downloads goes into one folder: the engines' two Pythons
(`.venv-engines` for the light engines, `.venv-torch` for the PyTorch ones), `tools\\` (Poppler, a Java runtime, the
Node engines) and `models\\` (the AI models). It is the plug-in's own folder unless the person has chosen another
(`install --to D:\\PDF engines`, the "Where the engines go" box of Install PDF engines). A folder of its own is better
when the plug-in is updated often: Project Analyzer replaces the plug-in's folder on an update (the old one goes to
the Recycle Bin), and engines kept elsewhere aren't downloaded again.

The choice is remembered in `%LOCALAPPDATA%\\PDF Crosscheck\\engines-folder.txt`, outside the plug-in's folder so an
update keeps it; it is the only file the plug-in keeps in the user's profile. PDF_CROSSCHECK_HOME wins over it (for
the tests and for a person trying another folder once).

**The engines' Python.** The plug-in's own Python (.venv) is made by Project Analyzer from whichever Python runs its
window: on a computer whose newest Python is 3.15 that's 3.15, which onnxruntime (docTR, RapidOCR) and scikit-image
(EasyOCR) had no packages for yet, so the light and PyTorch engines couldn't install at all. The engines' Pythons are
therefore built from a version their packages are published for (SUPPORTED), found with Windows' `py` launcher when
the running Python is another version. The plug-in's own Python only runs the commands and the text-layer readers.
"""

from __future__ import annotations

import contextlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
ROOT = Path(__file__).resolve().parents[2]          # the plug-in's folder: src/pdf_crosscheck -> the folder

# The Pythons every engine's packages are published for, the best first: 3.12 is the one the plug-in is checked on.
# A newer Python is added here once every package in requirements\engines.txt and torch.txt has wheels for it.
SUPPORTED = ((3, 12), (3, 13))

# The engines' Pythons, as folders of the engines folder.
LIGHT = ".venv-engines"
TORCH = ".venv-torch"

# A folder the installer made, so choosing it again uses it as it is (see choose_home).
MARKER = "pdf-crosscheck-engines.txt"
SUBFOLDER = "PDF Crosscheck engines"


# --- the engines folder ------------------------------------------------------------------------------------------

def settings_folder() -> Path:
    return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "PDF Crosscheck"


def _setting() -> Path:
    return settings_folder() / "engines-folder.txt"


def engines_home() -> Path:
    """The folder the engines are in: PDF_CROSSCHECK_HOME, else the one chosen, else the plug-in's own."""
    override = os.environ.get("PDF_CROSSCHECK_HOME")
    if override:
        return Path(override)
    try:
        chosen = _setting().read_text(encoding="utf-8").strip()
    except OSError:
        chosen = ""
    return Path(chosen) if chosen else ROOT


def choose_home(folder: Path) -> Path:
    """Where the engines go when the person names `folder`, and remember it. An empty folder, a new one or one the
    installer made before is used as it is; any other (a drive, Documents) gets a folder of its own inside it,
    "PDF Crosscheck engines", so the engines never mix with the person's files. Returns the folder used.

    Raises ValueError for a folder inside the plug-in's (an update would throw it away) or on a network drive (the
    engines' Pythons would run from the network)."""
    folder = Path(folder).expanduser()
    if not folder.is_absolute():
        raise ValueError(f"{folder} isn't a full path (for example D:\\PDF engines)")
    if str(folder).startswith("\\\\"):
        raise ValueError(f"{folder} is on the network: the engines must be on this computer's own drive")
    resolved = folder.resolve()
    if resolved != ROOT and ROOT in resolved.parents:
        raise ValueError(f"{folder} is inside the plug-in's folder, which an update replaces")
    if resolved == ROOT:
        target = ROOT
    elif not folder.exists() or (folder.is_dir() and (not any(folder.iterdir()) or (folder / MARKER).is_file())):
        target = folder
    elif folder.is_dir():
        target = folder / SUBFOLDER
    else:
        raise ValueError(f"{folder} is a file, not a folder")
    target.mkdir(parents=True, exist_ok=True)
    if target != ROOT and not (target / MARKER).is_file():
        (target / MARKER).write_text(
            "PDF Crosscheck's engines: their Pythons, programs and AI models, put here by Install PDF engines.\n"
            "Deleting this folder deletes them; Install PDF engines puts them back.\n", encoding="utf-8")
    _setting().parent.mkdir(parents=True, exist_ok=True)
    _setting().write_text(str(target) + "\n", encoding="utf-8")
    return target


# --- where a reading works ----------------------------------------------------------------------------------------

READING = ".pdf-crosscheck"     # in the output folder: a reading's work, kept readings and temporary files


def reading_cache(out: Path) -> Path:
    """Where readings are kept (by the PDF's fingerprint, so reading it again costs nothing): PDF_CROSSCHECK_CACHE,
    else the output folder's .pdf-crosscheck\\cache."""
    return Path(os.environ.get("PDF_CROSSCHECK_CACHE") or Path(out) / READING / "cache")


def _hide(folder: Path) -> None:
    """Mark the folder hidden, so the output folder shows the Markdown files and not the reading's workings."""
    try:
        import ctypes

        attributes = ctypes.windll.kernel32.GetFileAttributesW(str(folder))
        if attributes != -1:
            ctypes.windll.kernel32.SetFileAttributesW(str(folder), attributes | 0x2)   # FILE_ATTRIBUTE_HIDDEN
    except (AttributeError, OSError):
        pass                                                                        # not Windows: a dot folder


@contextlib.contextmanager
def reading_places(out: Path):
    """While a reading runs, everything it writes besides its Markdown is in the output folder's .pdf-crosscheck, on
    the output's drive, not C:: its work folder (runner.prepare makes it in the temporary folder), the kept
    readings (runner.cache_folder reads PDF_CROSSCHECK_CACHE), and the temporary files of every program it starts
    (Tesseract, OCRmyPDF, Java, Node, the AI libraries all follow TEMP and TMP; Camelot's matplotlib its own
    folder). Put back as they were after, and the temporary files removed; the kept readings stay."""
    base = Path(out) / READING
    temp = base / "temp"
    temp.mkdir(parents=True, exist_ok=True)
    _hide(base)
    names = ("TEMP", "TMP", "PDF_CROSSCHECK_CACHE", "MPLCONFIGDIR")
    saved = {name: os.environ.get(name) for name in names}
    saved_tempdir = tempfile.tempdir
    os.environ["PDF_CROSSCHECK_CACHE"] = str(reading_cache(out))
    os.environ.update(TEMP=str(temp), TMP=str(temp), MPLCONFIGDIR=str(base / "matplotlib"))
    tempfile.tempdir = str(temp)
    try:
        yield base
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        tempfile.tempdir = saved_tempdir
        shutil.rmtree(temp, ignore_errors=True)


def python_in(folder: str) -> Path:
    """The python.exe of one of the engines' Pythons (LIGHT or TORCH)."""
    return engines_home() / folder / "Scripts" / "python.exe"


# --- which Python the engines are built with -----------------------------------------------------------------------

def venv_version(venv: Path) -> tuple[int, int] | None:
    """The Python version a venv was made with, from its pyvenv.cfg ("version = 3.12.10" or "version_info = ...")."""
    try:
        text = (venv / "pyvenv.cfg").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    found = re.search(r"(?m)^\s*version(?:_info)?\s*=\s*(\d+)\.(\d+)", text)
    return (int(found.group(1)), int(found.group(2))) if found else None


def _launcher_pythons() -> dict[tuple[int, int], Path]:
    """The Pythons Windows' `py` launcher knows: `py -0p` prints " -V:3.12   F:\\Python312\\python.exe" (with " *" by
    the default). 64-bit ones only: "-V:3.12-32" is left out."""
    launcher = shutil.which("py")
    if not launcher:
        return {}
    try:
        said = subprocess.run([launcher, "-0p"], capture_output=True, text=True, timeout=30, creationflags=NO_WINDOW,
                              encoding="utf-8", errors="replace").stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    return parse_launcher(said)


def parse_launcher(said: str) -> dict[tuple[int, int], Path]:
    r"""The Pythons in `py -0p`'s list.

    >>> sorted(parse_launcher(" -V:3.15 *        C:\\Python315\\python.exe\n -V:3.12          F:\\Py312\\python.exe\n"
    ...                       " -V:3.11-32       C:\\Py311-32\\python.exe\n").items())
    [((3, 12), WindowsPath('F:/Py312/python.exe')), ((3, 15), WindowsPath('C:/Python315/python.exe'))]
    """
    found: dict[tuple[int, int], Path] = {}
    for line in said.splitlines():
        m = re.match(r"\s*-V:(\d+)\.(\d+)(\S*)\s+\*?\s*(.+\.exe)\s*$", line)
        if m and not m.group(3):
            found.setdefault((int(m.group(1)), int(m.group(2))), Path(m.group(4).strip()))
    return found


def _running() -> tuple[tuple[int, int], Path]:
    base = getattr(sys, "_base_executable", sys.executable) or sys.executable
    return sys.version_info[:2], Path(base)


def engine_python() -> Path:
    """The Python to build the engines' Pythons from: PDF_CROSSCHECK_PYTHON if set; else the one running now when its
    version is SUPPORTED; else the best SUPPORTED one the `py` launcher knows. Raises RuntimeError saying what to
    install when there's none."""
    override = os.environ.get("PDF_CROSSCHECK_PYTHON")
    if override:
        if not Path(override).is_file():
            raise RuntimeError(f"PDF_CROSSCHECK_PYTHON names {override}, which isn't there")
        return Path(override)
    version, running = _running()
    if version in SUPPORTED:
        return running
    known = _launcher_pythons()
    for wanted in SUPPORTED:
        if wanted in known and known[wanted].is_file():
            return known[wanted]
    have = ", ".join(f"{v[0]}.{v[1]}" for v in sorted({version, *known}))
    raise RuntimeError(
        f"the engines need Python {SUPPORTED[0][0]}.{SUPPORTED[0][1]}, and this computer has {have}: some of the "
        f"engines' packages (onnxruntime, scikit-image) aren't published for the others yet. Install Python "
        f"{SUPPORTED[0][0]}.{SUPPORTED[0][1]} from python.org (it can sit beside the others), then install again")
