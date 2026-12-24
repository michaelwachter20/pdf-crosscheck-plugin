"""Sizing a reading to the computer and to the PDF, then running it with the whole computer.

**Which engines.** Every engine that is installed and fits the computer: one that needs more memory than the computer
has at all is left out, and said so (on the 96 GB PC the heavy ones come in by themselves). Text engines read every
page; OCR engines the scans and the pages with pictures, and the text pages too unless `fast`; table engines every
page.

**How many at once.** Light engines run side by side while there is memory for them (each needs its `min_free_gb`
free, and MARGIN_GB stays for everything else; engines already running count at their `min_free_gb`, measured
against what was free before any started, since one just started hasn't loaded its models yet) and a core free for each; a heavy engine (a PyTorch model) runs alone,
with every core. A `split` engine (one single-threaded page at a time) on a long PDF gets several processes, one per
core it can have, each with its own share of the pages. Engines that thread themselves (ONNX, PyTorch) are told how
many cores they may use. Free memory is looked at again before each start, so Project Analyzer reading a job at the
same time is given room instead of crashing.

**The video card.** An AI model reads on an NVIDIA card when the engines' PyTorch is the card's build and what it needs
is free there (gpu.py): it still runs alone (it holds the card and a share of the processor), and its estimate is
its card speed (measured on an 8 GB RTX A1000). runner.py looks at the card again as it starts and falls back to the processor when it's full.

**The estimate** adds each engine's time (its seconds per page on the 7 GB reference laptop, for its pages, shared
between its processes, and for threaded engines scaled to the cores) the way the run will lay them out: heavy ones
one after another, light ones in as many lanes as fit. It's an estimate: a scan with small print takes longer.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field

from . import gpu, machine, runner
from .engines import ENGINES, HOME, Engine
from .model import EngineResult
from .pdfinfo import PageInfo

MARGIN_GB = 0.75
REFERENCE_CORES = 12        # the reference laptop's logical cores, for scaling threaded engines' speed
THREADED = {"onnxtr", "rapidocr", "rapidocr-medium", "img2table", "ocrmypdf"}
SLOW_SECONDS = 60           # slower than this a page here, an engine isn't ticked by "Check this computer"


@dataclass
class Step:
    engine: Engine
    pages: list[int]
    processes: int = 1
    threads: int = 1
    seconds: float = 0.0           # estimated
    memory_gb: float = 0.0
    on_card: bool = False          # an AI model expected to read on the video card (runner.py decides as it starts)


@dataclass
class Plan:
    steps: list[Step]
    skipped: list[tuple[str, str]] = field(default_factory=list)    # (engine, why)
    seconds: float = 0.0
    lanes: int = 1
    computer: str = ""

    def describe(self) -> str:
        minutes = self.seconds / 60
        took = f"about {max(1, round(minutes))} minute{'s' if round(minutes) > 1 else ''}" if minutes >= 1 else \
            "under a minute"
        return (f"{len(self.steps)} engines, up to {self.lanes} at once on {self.computer}: {took}.")


def fits(engine: Engine, here: machine.Machine) -> bool:
    """Whether this computer has the memory for the engine at all (with room for everything else): one that doesn't
    is never used here, however much is free (PaddleOCR-VL on a 4 GB laptop)."""
    return not (here.total_gb and engine.min_free_gb > here.total_gb - MARGIN_GB - 1.0)


def on_card(engine: Engine, card: gpu.Card | None) -> bool:
    """Whether an AI model would read on the video card now (gpu.choose_device with the card as read for the plan)."""
    if not (engine.gpu_gb and card):
        return False
    return gpu.choose_device(engine.gpu_gb, HOME / engine.python, card)[0] == "cuda"


def per_page_here(engine: Engine, here: machine.Machine, card: gpu.Card | None = None) -> float:
    """Its seconds a page on this computer: on the video card, its card speed (an estimate until measured); else the
    reference laptop's, faster with more cores for the engines that use every core (a split engine's processes share
    the pages instead, in make)."""
    if on_card(engine, card) and engine.gpu_seconds_per_page:
        return engine.gpu_seconds_per_page
    if (engine.name in THREADED or engine.heavy) and here.cores > REFERENCE_CORES:
        return engine.seconds_per_page * REFERENCE_CORES / here.cores
    return engine.seconds_per_page


def why_not_here(engine: Engine, here: machine.Machine, card: gpu.Card | None = None) -> str:
    """Why "Check this computer" leaves an installed engine unticked here, in a few words; "" when it ticks it. Too
    big for the computer, not enough memory free now for an AI model (it runs alone, with what's free), or so slow
    here that a long PDF would take hours (PaddleOCR-VL: 8 minutes a page on a processor; on a video card it may be
    quick enough)."""
    if not fits(engine, here):
        return f"needs {engine.min_free_gb} GB of memory, this computer has {here.total_gb} GB"
    if engine.heavy and here.free_gb and engine.min_free_gb > here.free_gb + 0.5:
        return f"needs {engine.min_free_gb} GB free, {here.free_gb} GB is free now"
    seconds = per_page_here(engine, here, card)
    if seconds > SLOW_SECONDS:
        return f"about {round(seconds / 60)} minutes a page here"
    return ""


def pages_for(engine: Engine, infos: list[PageInfo], fast: bool) -> list[int]:
    if engine.kind == "text":
        return [i.page for i in infos]
    if engine.kind == "ocr":
        return [i.page for i in infos if i.kind != "text" or not fast]
    if engine.kind == "table":
        return [i.page for i in infos]
    return []


def make(names: list[str], infos: list[PageInfo], fast: bool = False, here: machine.Machine | None = None,
         kept=None) -> Plan:
    """The plan for reading these pages with these engines on this computer (see the module's description).
    `kept(engine, pages)` says whether that engine's reading of those pages is in the cache: such a step takes no
    memory and no time, so it's never left out for want of memory."""
    here = here or machine.this_machine()
    cores = max(1, here.cores)
    budget = max(0.5, here.free_gb - MARGIN_GB) if here.free_gb else 4.0
    plan = Plan([], computer=here.describe())
    # The video card, read once for the estimate when an AI model that can use one is asked for (runner.py decides
    # again as each one starts).
    card = gpu.best() if any(ENGINES[n].gpu_gb for n in names if n in ENGINES) else None
    for name in names:
        engine = ENGINES[name]
        ok, said = engine.available()
        if not ok:
            plan.skipped.append((name, said))
            continue
        pages = pages_for(engine, infos, fast)
        if pages and kept and kept(engine, pages):
            plan.steps.append(Step(engine, pages, memory_gb=0.0, seconds=0.5))
            continue
        if not fits(engine, here):
            plan.skipped.append((name, f"it needs about {engine.min_free_gb} GB of memory and this computer has "
                                       f"{here.total_gb} GB in all"))
            continue
        if here.free_gb and engine.heavy and engine.min_free_gb > here.free_gb + 0.5:
            # A heavy engine runs alone, so it gets what's free now and little more: left out, and said so, instead
            # of counted in the estimate and refused when its turn comes.
            plan.skipped.append((name, f"it needs about {engine.min_free_gb} GB of memory free, and {here.free_gb} GB "
                                       "is free now"))
            continue
        if not pages:
            continue
        step = Step(engine, pages, memory_gb=engine.min_free_gb)
        work = engine.seconds_per_page * len(pages)
        if engine.split:
            step.processes = max(1, min(len(pages), cores - 1, int(budget // max(engine.min_free_gb, 0.3)) or 1))
            step.memory_gb = engine.min_free_gb * step.processes
            work /= step.processes
        elif name in THREADED or engine.heavy:
            step.threads = cores
            work = per_page_here(engine, here, card) * len(pages)
            step.on_card = on_card(engine, card)
        step.seconds = round(work + 3, 1)      # + starting the process and its Python
        plan.steps.append(step)
    heavy = [s for s in plan.steps if s.engine.heavy]
    light = [s for s in plan.steps if not s.engine.heavy]
    average = sum(s.memory_gb for s in light) / len(light) if light else 1.0
    plan.lanes = max(1, min(cores, int(budget // max(average, 0.3)) or 1, len(light) or 1))
    plan.seconds = sum(s.seconds for s in heavy) + max(sum(s.seconds for s in light) / plan.lanes,
                                                       max((s.seconds for s in light), default=0.0))
    return plan


def execute(plan: Plan, work, copy, digest: str, use_cache: bool = True, say=print,
            status=None) -> dict[str, EngineResult]:
    """Run the plan: light steps side by side as memory and cores allow, heavy ones alone. `say` gets a line as each
    engine ends; `status` (progress.Status), every few seconds, how many are done, which are reading now and about
    how long is left (from the plan's estimates, then from how fast it's going).

    The page pictures the OCR, table and picture engines read are drawn first, on half the cores side by side
    (runner.draw_pages), while the engines that read the text layer start at once; an engine that reads pictures
    starts once they're drawn. Before, the first OCR engine drew them itself, one at a time on one core, while it
    held every core (docTR takes them all), so nothing else could start: 4 minutes of an idle computer for 228
    pictures."""
    from . import progress

    results: dict[str, EngineResult] = {}
    lock = threading.Lock()
    running: list[Step] = []
    cores = os.cpu_count() or 1
    pending = sorted(plan.steps, key=lambda s: (s.engine.heavy, -s.seconds))
    total = len(pending)
    done = [0]
    baseline = [0.0]
    began: dict[str, float] = {}
    finished_work = [0.0]
    all_work = sum(s.seconds for s in plan.steps) or 1.0
    start = time.monotonic()
    over = threading.Event()
    # The pictures every engine that reads them needs (not one whose reading is kept: it reads nothing).
    pictures = sorted({n for s in plan.steps if s.engine.kind in runner.PICTURE_KINDS
                       and not (use_cache and runner.cached(s.engine, digest, s.pages)) for n in s.pages})
    drawer: list[threading.Thread] = []
    draw_cores = 0
    baseline[0] = machine.memory_gb()[1] or 4.0     # what's free before any of ours runs, the drawing included
    if pictures and runner.drawn(work, pictures) < len(pictures):
        draw_cores = runner.render_processes(len(pictures), cores=max(cores // 2, 2))

        def draw() -> None:
            try:
                runner.draw_pages(copy, work, pictures, draw_cores)
            except Exception:  # noqa: BLE001 - each engine then draws its own and says what went wrong
                pass

        drawer.append(threading.Thread(target=draw, daemon=True))
        drawer[0].start()

    def drawing() -> bool:
        return bool(drawer) and drawer[0].is_alive()

    def tell(force: bool = False) -> None:
        """One status line: the work done (finished engines' estimates, and the running ones' share of theirs, never
        all of it before they end) over the whole plan's."""
        if status is None:
            return
        now = time.monotonic()
        with lock:
            names = [s.engine.title.split(" (")[0] for s in running]
            part = (finished_work[0] + sum(min((now - began.get(s.engine.name, now)) / max(s.seconds, 1.0), 0.95)
                                           * s.seconds for s in running)) / all_work
            count = done[0]
        elapsed = now - start
        left = elapsed / part * (1 - part) if part >= 0.05 and elapsed > 30 else max(plan.seconds - elapsed, 0.0)
        pictures_now = (runner.drawn(work, pictures), len(pictures)) if drawing() else None
        status(progress.READ, part, progress.reading_words(count, total, names, elapsed, left, pictures_now), force)

    def keep_telling() -> None:
        while not over.wait(progress.EVERY):
            tell()

    def run(step: Step) -> None:
        name = step.engine.name
        started = time.monotonic()
        result = runner.run_engine(step.engine, work, copy, digest, step.pages, use_cache=use_cache,
                                   processes=step.processes, threads=step.threads)
        with lock:
            results[name] = result
            running.remove(step)
            finished_work[0] += step.seconds
            done[0] += 1
            said = (f"not used: {result.problem}" if result.problem else
                    f"{sum(len(p.words) for p in result.pages)} words, {sum(len(p.tables) for p in result.pages)} "
                    f"tables in {round(time.monotonic() - started, 1)} s")
            if name in runner.DEVICES and not result.problem:
                said += f" ({runner.DEVICES[name]})"      # on the video card, or why not
            say(f"[{done[0]}/{total}] {step.engine.title}: {said}")

    threads: list[threading.Thread] = []
    teller = threading.Thread(target=keep_telling, daemon=True)
    teller.start()
    while pending:
        with lock:
            # While the pictures are drawn, only engines that don't read them may start; the drawing counts as
            # running, with its cores and memory.
            busy_drawing = drawing()
            ready = [s for s in pending if not (busy_drawing and s.engine.kind in runner.PICTURE_KINDS)]
            step = ready[0] if ready else None
            # What's free is measured when none of ours runs; running engines are counted at what they're expected
            # to use (an engine just started hasn't loaded its models yet, so free memory then flatters).
            if not running and not busy_drawing:
                baseline[0] = machine.memory_gb()[1] or 4.0
            reserved = sum(s.memory_gb for s in running) + (draw_cores * runner.RENDER_GB if busy_drawing else 0.0)
            free = min(baseline[0] - reserved, machine.memory_gb()[1] or 4.0)
            used_cores = (sum(s.processes * max(s.threads, 1) if not s.engine.heavy else cores for s in running)
                          + (draw_cores if busy_drawing else 0))
            heavy_running = any(s.engine.heavy for s in running)
            fits = step is not None and ((not running and not busy_drawing) or (
                not step.engine.heavy and not heavy_running
                and step.memory_gb + MARGIN_GB <= free and used_cores + step.processes <= cores))
            if fits:
                pending.remove(step)
                running.append(step)
                began[step.engine.name] = time.monotonic()
                thread = threading.Thread(target=run, args=(step,), daemon=True)
                threads.append(thread)
                thread.start()
        if fits:
            tell()                 # a new engine reading now (unless a line went out a moment ago)
        else:
            time.sleep(0.25)
    for thread in threads:
        thread.join()
    over.set()
    teller.join()
    # In the registry's order, not the one they happened to end in: a tie in the vote goes to the first, so the same PDF
    # came out a little different from one reading to the next.
    return {name: results[name] for name in ENGINES if name in results}
