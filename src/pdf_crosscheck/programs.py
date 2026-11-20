"""Finding the programs some engines run, wherever and in whatever version they're installed.

Two kinds of place:
- the engines folder's `tools` (places.py: the plug-in's own folder unless another was chosen), where its setup unpacks what has no installer worth running:
  Poppler, a Java runtime, the Node engines (LiteParse, pdf2md). Nothing there touches the rest of the computer.
- the computer's own programs: Tesseract and ArtCraft's PdfCraft, in Program Files or the user's programs folder,
  newest version first (the ArtCraft apps update themselves often and move between "Program Files\\PdfCraft" and
  "Program Files\\ArtCraft\\PdfCraft <version>").

A program installed in a folder of the person's choosing (the ArtCraft Launcher lets them pick one:
F:\\pdfcraft\\PdfCraft) is found through Windows' App Paths, where its installer records its main program
(pdfcraft.exe; the command-line one is beside it): Apps & features records no folder for the ArtCraft apps. Or
through the folder given Project Analyzer's What's installed ("It's elsewhere", in its programs.json).

An environment variable PDF_CROSSCHECK_<NAME> (PDF_CROSSCHECK_TESSERACT=D:\\Tools\\tesseract.exe) wins over all;
then the tools folder; then PATH; then App Paths; then Project Analyzer's saved folder; then Program Files.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
from .places import ROOT, engines_home  # noqa: F401 - ROOT: the plug-in's folder

# name -> (file names, folders under the tools folder, folders under Program Files; "*" is any version)
KNOWN = {
    "tesseract": (("tesseract.exe",), (), ("Tesseract-OCR",)),
    "pdfcraft": (("pdfcraft-cli.exe", "pdfcraft.exe"), (), ("PdfCraft", "PdfCraft *", "ArtCraft/PdfCraft",
                                                            "ArtCraft/PdfCraft *", "ArtCraft/PdfCraft/*")),
    "pdftotext": (("pdftotext.exe",), ("poppler/*/Library/bin", "poppler/*/bin"), ()),
    "java": (("java.exe",), ("java/*/bin",), ()),
    "node": (("node.exe",), ("node",), ("nodejs",)),
    "liteparse": (("lit.cmd",), ("node/node_modules/.bin",), ()),
    "pdf2md": (("pdf2md-cli.js",), ("node/node_modules/@opendocsg/pdf2md/lib",), ()),
    "gswin64c": (("gswin64c.exe",), ("ghostscript/*/bin", "ghostscript/bin"), ("gs/gs*/bin",)),
}


# name -> the names Windows' App Paths may record it under, besides its own file names (the ArtCraft apps record their
# window program, pdfcraft.exe, beside which the command-line pdfcraft-cli.exe is).
APP_PATHS = {"pdfcraft": ("pdfcraft.exe",), "tesseract": ("tesseract.exe",)}
APP_PATHS_KEY = r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths"


def app_path_folders(names: tuple[str, ...]) -> list[Path]:
    """The folders Windows' App Paths records for these program names, the person's own (HKCU) first; only read."""
    try:
        import winreg
    except ImportError:
        return []
    folders = []
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        for name in names:
            try:
                with winreg.OpenKey(hive, rf"{APP_PATHS_KEY}\{name}") as key:
                    value = str(winreg.QueryValueEx(key, "")[0]).strip().strip('"')
            except OSError:
                continue
            if value:
                folders.append(Path(os.path.expandvars(value)).parent)
    return list(dict.fromkeys(folders))


def analyzer_saved(name: str) -> Path | None:
    """The program's path given Project Analyzer's What's installed ("It's elsewhere"), when it's still there."""
    import json

    local = os.environ.get("LOCALAPPDATA")
    if not local:
        return None
    try:
        saved = json.loads((Path(local) / "Project Analyzer" / "programs.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    path = Path(str(saved.get(name, ""))) if isinstance(saved, dict) and saved.get(name) else None
    return path if path and path.is_file() else None


def tools_folder() -> Path:
    return Path(os.environ.get("PDF_CROSSCHECK_TOOLS") or engines_home() / "tools")


def _roots() -> list[Path]:
    roots = [os.environ.get("ProgramFiles", r"C:\Program Files"), os.environ.get("ProgramFiles(x86)", ""),
             str(Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "Programs")]
    return [Path(r) for r in roots if r]


def _version_key(path: Path) -> list[int]:
    return [int(n) for n in re.findall(r"\d+", str(path.parent))] or [0]


def _newest(root: Path, folders: tuple[str, ...], exes: tuple[str, ...]) -> Path | None:
    found = [p for folder in folders for exe in exes for p in root.glob(f"{folder}/{exe}") if p.is_file()]
    return max(found, key=_version_key) if found else None


_checked: dict[Path, bool] = {}


def is_poppler(said: str) -> bool:
    """`pdftotext -v`'s words are Poppler's. Another program has the same name: xpdf's pdftotext (Git for Windows
    ships one in ucrt64\\bin, so it's often on PATH), which has no -bbox-layout and stops with its usage (exit 99).

    >>> is_poppler("pdftotext version 26.09.0\\nCopyright 2005-2026 The Poppler Developers - http://poppler.freedesktop.org")
    True
    >>> is_poppler("pdftotext version 4.06 [www.xpdfreader.com]\\nCopyright 1996-2025 Glyph & Cog, LLC")
    False
    """
    return "poppler" in said.lower()


def _right_program(name: str, path: Path) -> bool:
    """A program of this name that is the one the engine needs (only pdftotext has a namesake); asked once."""
    if name != "pdftotext":
        return True
    if path not in _checked:
        try:
            done = subprocess.run([str(path), "-v"], capture_output=True, text=True, timeout=30,
                                  creationflags=NO_WINDOW, encoding="utf-8", errors="replace")
            _checked[path] = is_poppler((done.stdout or "") + (done.stderr or ""))
        except (OSError, subprocess.TimeoutExpired):
            _checked[path] = False
    return _checked[path]


def find(name: str) -> Path | None:
    """The program's full path, or None when it isn't on this computer (or only a namesake is: _right_program)."""
    exes, in_tools, in_programs = KNOWN[name]
    override = os.environ.get(f"PDF_CROSSCHECK_{name.upper()}")
    if override:
        return Path(override) if Path(override).is_file() else None
    found = _newest(tools_folder(), in_tools, exes) if in_tools else None
    if found and _right_program(name, found):
        return found
    for exe in exes:
        on_path = shutil.which(exe)
        if on_path and _right_program(name, Path(on_path)):
            return Path(on_path)
    for folder in app_path_folders(tuple(dict.fromkeys((*APP_PATHS.get(name, ()), *exes)))):
        for exe in exes:
            if (folder / exe).is_file() and _right_program(name, folder / exe):
                return folder / exe
    saved = analyzer_saved(name)
    if saved and saved.name.lower() in (exe.lower() for exe in exes) and _right_program(name, saved):
        return saved
    for root in _roots():
        found = _newest(root, in_programs, exes) if in_programs else None
        if found and _right_program(name, found):
            return found
    return None


def run(program: Path, args: list[str], timeout: float, cwd: Path | None = None,
        env: dict | None = None) -> subprocess.CompletedProcess:
    """Run a program without a window, text out as UTF-8. Raises subprocess.TimeoutExpired / CalledProcessError
    (whose message then carries the program's own last words)."""
    try:
        return subprocess.run([str(program), *args], capture_output=True, timeout=timeout, cwd=cwd, check=True,
                              creationflags=NO_WINDOW, encoding="utf-8", errors="replace", env=env)
    except subprocess.CalledProcessError as error:
        said = (error.stderr or error.stdout or "").strip().splitlines()
        raise RuntimeError(f"{Path(program).name} failed (exit {error.returncode})"
                           + (f": {said[-1][:300]}" if said else "")) from None
