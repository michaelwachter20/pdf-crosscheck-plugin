"""Running the engines: one at a time, each in a process of its own (worker.py) under a memory cap (limits.py), with
a cache so a reading stopped half way, or the same PDF read again, doesn't make an engine read pages twice.

The work folder (in the temporary folder) holds a copy of the PDF, which is all any engine ever opens, the page
renders the OCR engines share, and each engine's reading. The original PDF is opened once, to be copied.

The cache key is the PDF's SHA-256, the engine and its version, and the pages: a new version of an engine reads again.
Only complete readings are kept; one that failed is tried again next time.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from . import machine
from .engines import Engine
from .limits import MemoryCap
from .model import EngineResult

MARGIN_GB = 0.75            # memory left for Windows and everything else when an engine is capped
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def cache_folder() -> Path:
    base = os.environ.get("PDF_CROSSCHECK_CACHE") or str(
        Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "pdf-crosscheck-plugin" / "cache")
    return Path(base)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(pdf: Path) -> tuple[Path, Path, str]:
    """A new work folder holding a copy of the PDF: (work folder, the copy, the PDF's SHA-256). The original is only
    read, by this copy."""
    work = Path(tempfile.mkdtemp(prefix="pdf-crosscheck-"))
    copy = work / "source.pdf"
    shutil.copyfile(pdf, copy)
    return work, copy, sha256(copy)


def _key(digest: str, engine: Engine, version: str, pages: list[int]) -> str:
    pages_hash = hashlib.sha1(",".join(map(str, pages)).encode()).hexdigest()[:10]
    safe_version = "".join(c if c.isalnum() or c in ".-" else "_" for c in version)[:40]
    return f"{digest[:24]}-{engine.name}-{safe_version}-{pages_hash}.json"


def run_engine(engine: Engine, work: Path, copy: Path, digest: str, pages: list[int],
               use_cache: bool = True) -> EngineResult:
    """One engine's reading of `pages`, from the cache or by running it. Never raises: what went wrong is the
    result's `problem`."""
    ok, version = engine.available()
    if not ok:
        return EngineResult(engine.name, "", problem=version)
    cached = cache_folder() / _key(digest, engine, version, pages)
    if use_cache and cached.is_file():
        try:
            result = EngineResult.from_dict(json.loads(cached.read_text(encoding="utf-8")))
            result.problem = ""
            return result
        except (ValueError, KeyError, TypeError):
            cached.unlink(missing_ok=True)
    _total, free = machine.memory_gb()
    if free and free < engine.min_free_gb:
        return EngineResult(engine.name, version, problem=f"it needs {engine.min_free_gb} GB of memory free, and "
                                                          f"{free} GB is free now")
    cap = max(engine.min_free_gb, (free or 4.0) - MARGIN_GB)
    out = work / f"reading-{engine.name}.json"
    out.unlink(missing_ok=True)
    timeout = 60 + engine.seconds_per_page * len(pages)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(Path(__file__).resolve().parent.parent),
                                                         os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)}
    command = [sys.executable, "-m", "pdf_crosscheck.worker", engine.name, str(copy), str(out), str(work),
               "--pages", ",".join(map(str, pages))]
    with MemoryCap(cap) as job:
        process = subprocess.Popen(command, cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   creationflags=NO_WINDOW)
        job.add(process)
        try:
            _out, err = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            return EngineResult(engine.name, version, problem=f"it took longer than {int(timeout)} seconds")
        peak = job.peak_gb()
    if not out.is_file():
        said = err.decode("utf-8", "replace").strip().splitlines()
        return EngineResult(engine.name, version, problem=(
            f"it stopped without an answer (exit code {process.returncode}; at most {peak} GB used of {cap:.1f})"
            + (f": {said[-1][:300]}" if said else "")))
    result = EngineResult.from_dict(json.loads(out.read_text(encoding="utf-8")))
    if not result.problem and use_cache:
        cached.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out, cached)
    return result


def remove_work(work: Path) -> None:
    """The work folder goes at the end (only ever one we made: its name starts with pdf-crosscheck-)."""
    if work.name.startswith("pdf-crosscheck-") and Path(tempfile.gettempdir()) in work.parents:
        shutil.rmtree(work, ignore_errors=True)
