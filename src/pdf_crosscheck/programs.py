"""Finding the programs some engines run (Tesseract, PdfCraft), wherever and in whatever version they're installed.

An environment variable PDF_CROSSCHECK_<NAME> (PDF_CROSSCHECK_TESSERACT=D:\\Tools\\tesseract.exe) wins; then PATH;
then the usual folders, newest version first: the ArtCraft apps update themselves often and move between
"Program Files\\PdfCraft" and "Program Files\\ArtCraft\\PdfCraft <version>".
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# name -> (exe file names, folders to look in relative to Program Files / the user's programs; "*" is any version)
KNOWN = {
    "tesseract": (("tesseract.exe",), ("Tesseract-OCR",)),
    "pdfcraft": (("pdfcraft-cli.exe", "pdfcraft.exe"), ("PdfCraft", "PdfCraft *", "ArtCraft/PdfCraft",
                                                        "ArtCraft/PdfCraft *", "ArtCraft/PdfCraft/*")),
}


def _roots() -> list[Path]:
    roots = [os.environ.get("ProgramFiles", r"C:\Program Files"), os.environ.get("ProgramFiles(x86)", ""),
             str(Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "Programs")]
    return [Path(r) for r in roots if r]


def _version_key(path: Path) -> list[int]:
    return [int(n) for n in re.findall(r"\d+", str(path.parent))] or [0]


def find(name: str) -> Path | None:
    """The program's full path, or None when it isn't on this computer."""
    exes, folders = KNOWN[name]
    override = os.environ.get(f"PDF_CROSSCHECK_{name.upper()}")
    if override:
        return Path(override) if Path(override).is_file() else None
    for exe in exes:
        on_path = shutil.which(exe)
        if on_path:
            return Path(on_path)
    found = []
    for root in _roots():
        for folder in folders:
            for exe in exes:
                found += [p for p in root.glob(f"{folder}/{exe}") if p.is_file()]
    return max(found, key=_version_key) if found else None


def run(program: Path, args: list[str], timeout: float, cwd: Path | None = None) -> subprocess.CompletedProcess:
    """Run a program without a window, text out as UTF-8. Raises subprocess.TimeoutExpired / CalledProcessError."""
    return subprocess.run([str(program), *args], capture_output=True, timeout=timeout, cwd=cwd, check=True,
                          creationflags=NO_WINDOW, encoding="utf-8", errors="replace")
