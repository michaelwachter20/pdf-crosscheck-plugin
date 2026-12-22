"""Running one engine: in processes of its own (worker.py), in its own Python, under a memory cap (limits.py), with
a cache so a reading stopped half way, or the same PDF read again, doesn't make an engine read pages twice.

The work folder (in the temporary folder, which during a reading is the output folder's .pdf-crosscheck\temp:
places.reading_places) holds a copy of the PDF, which is all any engine ever opens, the page
renders the OCR engines share, and each engine's reading. The original PDF is opened once, to be copied.

A `split` engine (one page at a time, single-threaded: Tesseract, Windows OCR) can be given several processes: the
pages are dealt out between them and the readings put back together in page order. plan.py decides how many.

An AI model reads on the NVIDIA video card when it fits there as it starts (gpu.choose_device: the engines' PyTorch
is the card's build, and the memory it needs is free on the card); its worker is told with PDF_CROSSCHECK_DEVICE.

The cache key is the PDF's SHA-256, the engine and its version, the fingerprint of the code that turns its output into
words (its module and model.py), and the pages: a new version of an engine, or a fix to how its output is read, reads
again.
Only complete readings are kept; one that failed is tried again next time.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

import sys

from . import gpu, machine, pdfinfo
from .engines import HOME, ROOT, Engine, model_env
from .places import LIGHT, python_in
from .limits import MemoryCap
from .model import LASTING, EngineResult, PageReading

MARGIN_GB = 0.75            # memory left for Windows and everything else when an engine is capped
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_pages_lock = threading.Lock()


def cache_folder() -> Path:
    """Where readings are kept: PDF_CROSSCHECK_CACHE, which a reading sets to its output folder's
    .pdf-crosscheck\\cache (places.reading_places); else, outside a reading, the old place in the user's profile."""
    base = os.environ.get("PDF_CROSSCHECK_CACHE") or str(
        Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "pdf-crosscheck-plugin" / "cache")
    return Path(base)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def turned_digest(digest: str, turns: dict[int, int]) -> str:
    """The key a working copy with pages turned upright is kept under: the original PDF's SHA-256 and the turns, not
    the turned copy's own (PDFium writes a new random file ID every time it saves, so a copy turned again had another
    SHA-256, and a reading of a PDF with a sideways scan, stopped or read again, never found what it had kept).

    >>> turned_digest("ab" * 32, {72: 90, 70: 90}) == turned_digest("ab" * 32, {70: 90, 72: 90}) != "ab" * 32
    True
    """
    said = digest + "|turned " + ",".join(f"{page}:{degrees}" for page, degrees in sorted(turns.items()))
    return hashlib.sha256(said.encode("utf-8")).hexdigest()


def turns_file(digest: str) -> Path:
    return cache_folder() / f"{digest[:24]}-orientation-{pdfinfo.orientation_key()}.json"


def kept_turns(digest: str) -> dict[int, int]:
    """Which way up each scanned page of the PDF with this SHA-256 was found to be ({page: degrees}, 0 for upright),
    kept by keep_turns: Tesseract looks at each page once, not on every reading of it."""
    try:
        said = json.loads(turns_file(digest).read_text(encoding="utf-8"))["pages"]
        return {int(page): int(degrees) for page, degrees in said.items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def keep_turns(digest: str, answers: dict[int, int]) -> None:
    path = turns_file(digest)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"pages": {str(p): d for p, d in sorted(answers.items())}}), encoding="utf-8")


def prepare(pdf: Path) -> tuple[Path, Path, str]:
    """A new work folder holding a copy of the PDF: (work folder, the copy, the PDF's SHA-256). The original is only
    read, by this copy."""
    work = Path(tempfile.mkdtemp(prefix="pdf-crosscheck-"))
    copy = work / "source.pdf"
    shutil.copyfile(pdf, copy)
    return work, copy, sha256(copy)


def code_fingerprint(engine: Engine) -> str:
    """A short hash of the code that reads this engine's output: its module, model.py and render.py."""
    here = Path(__file__).resolve().parent
    module = here.parent / (engine.module.replace(".", "/") + ".py")
    digest = hashlib.sha1()
    for path in (module, here / "model.py", here / "engines" / "render.py"):
        try:
            digest.update(path.read_bytes())
        except OSError:
            digest.update(str(path).encode())
    return digest.hexdigest()[:8]


def cache_file(digest: str, engine: Engine, version: str, pages: list[int]) -> Path:
    pages_hash = hashlib.sha1(",".join(map(str, pages)).encode()).hexdigest()[:10]
    safe_version = "".join(c if c.isalnum() or c in ".-" else "_" for c in version)[:40]
    return cache_folder() / f"{digest[:24]}-{engine.name}-{safe_version}-{code_fingerprint(engine)}-{pages_hash}.json"


def cached(engine: Engine, digest: str, pages: list[int]) -> EngineResult | None:
    """The kept reading, when there is one for this engine version and these pages."""
    ok, version = engine.available()
    path = cache_file(digest, engine, version, pages) if ok else None
    if not path or not path.is_file():
        return None
    try:
        return EngineResult.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except (ValueError, KeyError, TypeError):
        path.unlink(missing_ok=True)
        return None


def cap_for(engine: Engine, free: float) -> float:
    """An engine's memory cap: room to grow past what it needs to start (2.5 times), or all the free memory but the
    margin when that's more, never more than the computer has less 1 GB. Windows can page what doesn't fit, so a cap
    above the free memory slows an engine down instead of stopping it; the cap is there to stop a runaway.

    >>> cap_for(Engine("x", "x", "x", "ocr", "m", min_free_gb=0.8), 1.3), cap_for(Engine("x", "x", "x", "ocr", "m"), 40)
    (2.0, 39.25)
    """
    total = machine.memory_gb()[0] or 8.0
    return round(min(max(engine.min_free_gb * 2.5, (free or 4.0) - MARGIN_GB), max(total - 1.0, 1.0)), 2)


START_SECONDS = 120         # time any engine's process may take to start, before it reads a page
LOAD_SECONDS = 600          # ... and more for an AI model (`heavy`), which loads its models from disk first


def patience() -> float:
    """How many times the usual time an engine is given (PDF_CROSSCHECK_PATIENCE, 1 when unset). A reading nobody
    waits on, such as a queue of long books, gives more: an engine that reads a whole book in one process and runs past
    its time loses all of it (EasyOCR took 61% of its time on a 228-page scan; a book with twice the words a page
    could lose hours of it), while a stuck one only holds up the queue."""
    try:
        return max(1.0, float(os.environ.get("PDF_CROSSCHECK_PATIENCE", "1") or 1))
    except ValueError:
        return 1.0


def time_allowed(engine: Engine, pages: int) -> float:
    """How long one worker process may take for `pages` pages before it's stopped: four times its speed (times
    patience()), with time to start. An AI model takes minutes to load its models before its first page, so a short
    reading (4 pages, 8 seconds each) mustn't be stopped while it's still loading. On the video card it's
    given its processor time all the same: the card's speed is an estimate until measured, and a card another program
    is busy with is slower.

    >>> time_allowed(Engine("x", "x", "x", "text", "m", seconds_per_page=0.3), 10)
    132.0
    >>> time_allowed(Engine("x", "x", "x", "text", "m", seconds_per_page=8, heavy=True), 4)
    848.0
    """
    return START_SECONDS + (LOAD_SECONDS if engine.heavy else 0) + engine.seconds_per_page * pages * 4 * patience()


# Where each AI model read last ("on NVIDIA RTX A1000" / "on the processor: ..."), for the plan's line as it ends.
DEVICES: dict[str, str] = {}


def _one_process(engine: Engine, work: Path, copy: Path, pages: list[int], cap: float, threads: int,
                 part: str, device: str = "cpu", card: str = "") -> EngineResult:
    """One worker process for `pages`. `device` "cuda": an AI model reads on the video card, the one whose id is `card`
    (the only one it's shown: on a computer with two, it would take the first, not the one with room)."""
    out = work / f"reading-{engine.name}{part}.json"
    out.unlink(missing_ok=True)
    timeout = time_allowed(engine, len(pages))
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PDF_CROSSCHECK_THREADS": str(threads),
           "PDF_CROSSCHECK_DEVICE": device,
           **({"CUDA_VISIBLE_DEVICES": card} if card and device == "cuda" else {}),
           # The maths libraries set aside working memory for every thread they start: they get the engine's count.
           **{name: str(threads) for name in ("OMP_THREAD_LIMIT", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                "MKL_NUM_THREADS", "NUMEXPR_MAX_THREADS")},
           # An AI model is only ever loaded from the plug-in's models folder here: never downloaded by a reading.
           **model_env(offline=True)}
    command = [str(engine.interpreter()), "-m", "pdf_crosscheck.worker", engine.name, str(copy), str(out), str(work),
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
            return EngineResult(engine.name, "", problem=f"it took longer than {int(timeout)} seconds")
        peak = job.peak_gb()
    if not out.is_file():
        said = err.decode("utf-8", "replace").strip().splitlines()
        return EngineResult(engine.name, "", problem=(
            f"it stopped without an answer (exit code {process.returncode}; at most {peak} GB used of {cap:.1f})"
            + (f": {said[-1][:300]}" if said else "")))
    return EngineResult.from_dict(json.loads(out.read_text(encoding="utf-8")))


PICTURE_KINDS = ("ocr", "table")     # the engines that read the page pictures
RENDER_GB = 0.5             # what one process drawing pictures needs (a 300 dpi page, its Python, PDFium)


def picture_path(work: Path, number: int) -> Path:
    return work / "pages" / f"p{number:04d}.png"


def drawn(work: Path, pages: list[int]) -> int:
    """How many of `pages` have their picture."""
    return sum(1 for n in pages if picture_path(work, n).is_file())


def render_processes(pages: int, cores: int | None = None, free_gb: float | None = None) -> int:
    """How many processes draw `pages` pictures side by side: one per core but one, as memory allows.

    >>> render_processes(228, cores=16, free_gb=40.0), render_processes(3, cores=16, free_gb=40.0)
    (15, 3)
    >>> render_processes(228, cores=16, free_gb=2.0), render_processes(228, cores=1, free_gb=40.0)
    (2, 1)
    """
    cores = cores or os.cpu_count() or 1
    free = machine.memory_gb()[1] if free_gb is None else free_gb
    by_memory = int(max((free or 4.0) - MARGIN_GB, RENDER_GB) // RENDER_GB)
    return max(1, min(pages, max(cores - 1, 1), by_memory))


def draw_pages(copy: Path, work: Path, pages: list[int], processes: int | None = None) -> None:
    """Draw the pictures of `pages` the OCR engines share (render.page_image) that aren't drawn yet, in `processes`
    processes side by side (render_processes when not given), each a share of the pages. One at a time, in one
    process, a 961-page book's 228 pictures took 4 minutes on one core while 15 others waited. Drawn in the light
    engines' Python (.venv-engines), whatever Python started the reading, so a scan is straightened the same way every
    time (that Python has `deskew`). Only one drawing at a time (_pages_lock), so no two processes write the same
    picture. Raises RuntimeError with the last words of a process that failed."""
    with _pages_lock:
        missing = [n for n in pages if not picture_path(work, n).is_file()]
        if not missing:
            return
        python = python_in(LIGHT)
        if not python.is_file():
            from .engines import render

            for number in missing:
                render.page_image(copy, number, work)
            return
        count = max(1, min(processes or render_processes(len(missing)), len(missing)))
        chunks = [missing[i::count] for i in range(count)]
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        started = [(chunk, subprocess.Popen([str(python), "-m", "pdf_crosscheck.worker", "--render", str(copy),
                                             str(work), ",".join(map(str, chunk))], stdout=subprocess.PIPE,
                                            stderr=subprocess.PIPE, text=True, env=env, creationflags=NO_WINDOW))
                   for chunk in chunks]
        failed = ""
        for chunk, process in started:
            try:
                out, err = process.communicate(timeout=60 + 20 * len(chunk))
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
                failed = failed or f"drawing pages {chunk[0]}... took longer than {60 + 20 * len(chunk)} seconds"
                continue
            if process.returncode != 0:
                said = (err or out).strip().splitlines()
                failed = failed or (said[-1] if said else f"exit code {process.returncode}")
        if failed:
            raise RuntimeError(failed)


def _render_first(engine: Engine, copy: Path, work: Path, pages: list[int]) -> None:
    """An engine that reads pictures gets its pages' pictures first (draw_pages; usually drawn already, by the plan,
    before any such engine started: plan.execute)."""
    if engine.kind in PICTURE_KINDS:
        draw_pages(copy, work, pages)


def run_engine(engine: Engine, work: Path, copy: Path, digest: str, pages: list[int], use_cache: bool = True,
               processes: int = 1, threads: int = 1) -> EngineResult:
    """One engine's reading of `pages`, from the cache or by running it in `processes` worker processes of `threads`
    threads each. Never raises: what went wrong is the result's `problem`."""
    try:
        return _run_engine(engine, work, copy, digest, pages, use_cache, processes, threads)
    except Exception as error:  # noqa: BLE001 - the plan waits for every engine: one raising here would never end
        return EngineResult(engine.name, "", problem=f"{type(error).__name__}: {error}"[:300])


def _run_engine(engine: Engine, work: Path, copy: Path, digest: str, pages: list[int], use_cache: bool,
                processes: int, threads: int) -> EngineResult:
    ok, version = engine.available()
    if not ok:
        return EngineResult(engine.name, "", problem=version)
    if use_cache:
        kept = cached(engine, digest, pages)
        if kept:
            return kept
    _total, free = machine.memory_gb()
    if free and free < engine.min_free_gb * 0.8:
        return EngineResult(engine.name, version, problem=f"it needs about {engine.min_free_gb} GB of memory free, "
                                                          f"and {free} GB is free now")
    try:
        _render_first(engine, copy, work, pages)
    except Exception as error:  # noqa: BLE001 - a page that can't be rendered is this engine's problem, said
        return EngineResult(engine.name, version, problem=f"the pages couldn't be drawn for OCR: {error}"[:300])
    processes = max(1, min(processes, len(pages))) if engine.split else 1
    cap = cap_for(engine, free)
    # An AI model goes on the video card when it fits there now (gpu.py); the card's free memory is read as it starts,
    # since another program may have taken it since the plan was made.
    card = gpu.best() if engine.gpu_gb else None
    device, where = gpu.choose_device(engine.gpu_gb, HOME / engine.python if engine.python else Path(sys.prefix), card)
    if engine.gpu_gb:
        DEVICES[engine.name] = where if device == "cuda" else f"on the processor: {where}"
    if processes == 1:
        result = _one_process(engine, work, copy, pages, cap, threads, "", device, card.uuid if card else "")
    else:
        chunks = [pages[i::processes] for i in range(processes)]
        parts: list[EngineResult | None] = [None] * processes

        def go(n: int) -> None:
            try:
                parts[n] = _one_process(engine, work, copy, chunks[n], cap / processes + 0.3, 1, f"-{n}")
            except Exception as error:  # noqa: BLE001 - its pages carry why, and aren't kept as read
                parts[n] = EngineResult(engine.name, "", problem=f"{type(error).__name__}: {error}"[:300])

        runners = [threading.Thread(target=go, args=(n,)) for n in range(processes)]
        for t in runners:
            t.start()
        for t in runners:
            t.join()
        problems = [p.problem for p in parts if p and p.problem]
        result = EngineResult(engine.name, version, sorted((pg for p in parts if p for pg in p.pages),
                                                           key=lambda pg: pg.page),
                              round(max((p.seconds for p in parts if p), default=0.0), 2),
                              problems[0] if len(problems) == processes else "")
        if problems and not result.problem:
            # Some processes read their pages: those are kept; the others' pages carry why (and nothing is cached,
            # below, so they're read again next time).
            read = {pg.page for pg in result.pages}
            infos = {i.page: i for i in pdfinfo.load(work / "pages.json")}
            for number in pages:
                if number not in read and number in infos:
                    result.pages.append(PageReading(number, infos[number].width, infos[number].height,
                                                    note=problems[0]))
            result.pages.sort(key=lambda pg: pg.page)
    result.version = result.version or version
    if use_cache and worth_keeping(result, pages):
        target = cache_file(digest, engine, result.version, pages)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result.to_dict()), encoding="utf-8")
    return result


def worth_keeping(result: EngineResult, pages: list[int]) -> bool:
    """Whether an engine's reading is kept for next time: every page there, and none with a note that reading it again
    could change (a timeout, a process that died). A page the engine itself can't read (LASTING) doesn't stop it.

    >>> def reading(*notes): return EngineResult("tabula", "2.11", [PageReading(n, 612, 792, note=s) for n, s in enumerate(notes, 1)])
    >>> worth_keeping(reading("", ""), [1, 2]), worth_keeping(reading("", LASTING + "lines must be orthogonal"), [1, 2])
    (True, True)
    >>> worth_keeping(reading("", "it timed out"), [1, 2]), worth_keeping(reading(""), [1, 2])
    (False, False)
    """
    return (not result.problem and bool(result.pages) and len(result.pages) == len(pages)
            and not any(pg.note and not pg.note.startswith(LASTING) for pg in result.pages))


def remove_work(work: Path) -> None:
    """The work folder goes at the end (only ever one we made: its name starts with pdf-crosscheck-)."""
    if work.name.startswith("pdf-crosscheck-") and Path(tempfile.gettempdir()) in work.parents:
        shutil.rmtree(work, ignore_errors=True)
