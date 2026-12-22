"""The commands.

    python -m pdf_crosscheck read FILE.pdf [FILE.pdf...] [--out FOLDER] [--pages 1-3,7] [--engines a,b] [--ai] [--fast]
                                  [--no-marks]
    python -m pdf_crosscheck pages FILE.pdf...   each page's kind, one JSON line per PDF (no OCR: quick)
    python -m pdf_crosscheck engines        which engines are on this computer, and which family each votes for
    python -m pdf_crosscheck engines --names     the ones installed that fit this computer, as JSON (a page's ticks)
    python -m pdf_crosscheck engines --suggest   the ones this computer runs well now, as JSON ("Check this computer")
    python -m pdf_crosscheck machine        this computer's memory, cores and graphics card
    python -m pdf_crosscheck install [--yes] [--to FOLDER]   what's missing; --yes installs it, into FOLDER if named
    python -m pdf_crosscheck install --updates   ... and which installed engines have a newer version (only asks)

`read` reads each PDF given, one after another, and writes NAME.md, NAME.review.md and NAME.json for each into the
output folder (default Documents\\PDF Crosscheck); a second PDF of the same name gets "NAME (2)". The output folder
may not be a PDF's own folder or inside it: a PDF in a job folder leaves that folder untouched. One PDF that can't be
read doesn't stop the others. Without `--engines` it uses every engine but the AI model (PaddleOCR-VL: it takes the
NVIDIA video card, or every core for minutes a page, while it reads: gpu.py), which comes in only with `--ai`, and
RapidOCR medium, used only when named. `--fast` doesn't OCR pages that have a clean text layer (OCR still reads scans
and pictures). `--pages` applies to every PDF given. Before reading each PDF it says the
plan (plan.py): which engines, how many at once on this computer, about how long; `--plan` stops there.

It is Project Analyzer's plug-in page "Read PDFs thoroughly": the person picks the PDFs; Project Analyzer never reads
a job through it.

`pages` says quickly, without OCR, what kind each page of each PDF is (to choose which are worth a full reading): for
each file one line of JSON, `{"file": ..., "pages": [{"page": 1, "kind": "text", "ocr_layer": false}, ...]}` (kinds
as in pdfinfo.py: text, mixed, scan; `ocr_layer`: a scan whose old OCR is saved as invisible text over it), or
`{"file": ..., "error": "why"}` for one it can't open. It only reads the files.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__, compose, machine, markdown, pdfinfo, places, plan, progress, runner
from .engines import AI_MODELS, DEFAULT, ENGINES, check_all
from .model import EngineResult


# What a reading is doing, for the bar at the bottom of Project Analyzer's window (progress.py).
STATUS = progress.Status(lambda line: print(line, flush=True))


def default_out() -> Path:
    return Path.home() / "Documents" / "PDF Crosscheck"


def _inside(path: Path, folder: Path) -> bool:
    try:
        path.resolve().relative_to(folder.resolve())
        return True
    except ValueError:
        return False


def cmd_read(args) -> int:
    """`read`: each PDF given, one after another, into the output folder. One that can't be read is said and the
    others still are; the exit code is 1 when any couldn't be (the last line says which)."""
    pdfs = [Path(p) for p in args.pdf]
    # Every PDF's folder is checked before any is read: the first one's files would otherwise already be in the folder
    # of a later one (a job folder).
    out = Path(args.out) if args.out else default_out()
    beside = [pdf for pdf in pdfs if pdf.is_file() and _inside(out, pdf.parent)]
    if beside:
        print(f"The output folder {out} is the PDF's own folder or inside it"
              + (f" ({beside[0].name})" if len(pdfs) > 1 else "") + ". Choose another folder: nothing is ever "
              "written next to the PDF (it may be in a job folder).")
        return 1
    if len(pdfs) == 1:
        return _read_one(pdfs[0], args, pdfs[0].stem)
    failed = []
    for at, (pdf, stem) in enumerate(zip(pdfs, _stems(pdfs)), 1):
        print(f"\n=== {pdf.name} ({at} of {len(pdfs)})", flush=True)
        STATUS.prefix = f"PDF {at} of {len(pdfs)}, "
        if _read_one(pdf, args, stem) != 0:
            failed.append(pdf.name)
    print(f"\nRead {len(pdfs) - len(failed)} of {len(pdfs)} PDFs." + (f" Not read: {', '.join(failed)}." if failed else ""))
    return 1 if failed else 0


def _stems(pdfs: list[Path]) -> list[str]:
    """The name each PDF's files get in the output folder: its own, with " (2)", " (3)"... for a second PDF of the same
    name (from another folder), so no reading writes over another's, nor over a PDF's really named "Spec (2)".

    >>> _stems([Path("a/Spec.pdf"), Path("b/Spec.pdf"), Path("b/Plan.pdf"), Path("c/spec.PDF")])
    ['Spec', 'Spec (2)', 'Plan', 'spec (3)']
    >>> _stems([Path("a/Spec.pdf"), Path("b/Spec.pdf"), Path("b/Spec (2).pdf")])
    ['Spec', 'Spec (3)', 'Spec (2)']
    """
    own = {pdf.stem.lower() for pdf in pdfs}
    taken: set[str] = set()
    stems = []
    for pdf in pdfs:
        stem, count = pdf.stem, 1
        while stem.lower() in taken or (count > 1 and stem.lower() in own):
            count += 1
            stem = f"{pdf.stem} ({count})"
        taken.add(stem.lower())
        stems.append(stem)
    return stems


def _read_one(pdf: Path, args, stem: str) -> int:
    """Read one PDF (see the module's description) and write its files as `stem` in the output folder."""
    if not pdf.is_file():
        print(f"There's no file {pdf}.")
        return 1
    with open(pdf, "rb") as f:
        if not f.read(1024).lstrip().startswith(b"%PDF"):
            print(f"{pdf.name} isn't a PDF.")
            return 1
    out = Path(args.out) if args.out else default_out()
    # Everything the reading writes besides the Markdown goes into the output folder's .pdf-crosscheck: the work
    # folder (the PDF's copy, the page pictures), the kept readings, and every engine's temporary files. Before, they
    # went to %TEMP% and %LOCALAPPDATA%, on C:, whatever drive the output was on (a 961-page book: about 1 GB).
    with places.reading_places(out):
        return _read_into(pdf, args, stem, out)


def _read_into(pdf: Path, args, stem: str, out: Path) -> int:
    """The reading itself, its work kept in the output folder (_read_one)."""
    # The engines named, else the default list; the AI model only when it's named or asked for (--ai, which adds it
    # to either: the window's tick and its "Engines to use" boxes can both be used).
    wanted = [e.strip() for e in args.engines.split(",")] if args.engines else list(DEFAULT)
    if args.ai:
        wanted += [name for name in AI_MODELS if name not in wanted]
    unknown = [e for e in wanted if e not in ENGINES]
    if unknown:
        print(f"Unknown engine {', '.join(unknown)}. `engines` lists them.")
        return 1
    STATUS(None, None, f"copying {pdf.name} into the work folder (the PDF itself is only read)", force=True)
    work, copy, digest = runner.prepare(pdf)

    def sorting(done: int, of: int) -> None:
        STATUS(progress.SORT, done / max(of, 1), f"sorting the pages (text, mixed or scanned): {done} of {of}",
               force=done == 0)

    try:
        pages = pdfinfo.parse_pages(args.pages, pdfinfo.page_count(copy))
        infos = pdfinfo.classify(copy, pages, sorting)
        # A page scanned sideways or upside down is turned upright in the working copy first (pdfinfo.orientation);
        # the copy is then a different PDF, kept apart from the unturned one's readings.
        # Each page's answer is kept with the readings (runner.kept_turns), so reading the PDF again only asks about
        # pages it hasn't: a 228-page scanned book spent 5 of its 6 minutes read again here, with every reading kept.
        scanned = [i.page for i in infos if i.kind == "scan"]
        answers = runner.kept_turns(digest)
        unchecked = [number for number in scanned if number not in answers]

        def checking(done: int, of: int) -> None:
            STATUS(None, None, f"checking which way up each scanned page is: {done} of {of}", force=done == 0)

        if unchecked:
            checking(0, len(unchecked))
            answers.update(pdfinfo.orientations(copy, unchecked, checking))
            runner.keep_turns(digest, answers)
        turns = {number: answers[number] for number in scanned if answers.get(number)}
        if turns:
            STATUS(None, None, f"turning {len(turns)} scanned page{'s' if len(turns) != 1 else ''} upright", force=True)
            pdfinfo.turn_pages(copy, turns)
            digest = runner.turned_digest(digest, turns)
            # Only the turned pages changed: sorting all of them again took a 228-page book 20 s more.
            again = {i.page: i for i in pdfinfo.classify(copy, sorted(turns), sorting)}
            infos = [again.get(i.page, i) for i in infos]
            print("Turned upright: " + ", ".join(f"page {p} by {d} degrees" for p, d in sorted(turns.items())) + ".",
                  flush=True)
        pdfinfo.save(infos, work / "pages.json")
        kinds = {k: sum(1 for i in infos if i.kind == k) for k in ("text", "mixed", "scan")}
        print(f"{pdf.name}: {len(pages)} page{'s' if len(pages) != 1 else ''} "
              f"({', '.join(f'{n} {k}' for k, n in kinds.items() if n)}).", flush=True)
        reading = plan.make(wanted, infos, fast=args.fast, kept=None if args.again else
                            lambda engine, pages: runner.cached(engine, digest, pages) is not None)
        print(f"Plan: {reading.describe()}", flush=True)
        for step in reading.steps:
            how = (f"{step.processes} processes" if step.processes > 1 else
                   f"{step.threads} cores" if step.threads > 1 else "1 core")
            print(f"  {step.engine.title}: {len(step.pages)} pages, {how}, about {round(step.seconds)} s", flush=True)
        for name, why in reading.skipped:
            print(f"  not used: {ENGINES[name].title}: {why}", flush=True)
        # Only OCR reads a scanned page. Without an OCR engine it would come out as "no engine could read this page",
        # which a program storing the reading would take for the page's text: say so and stop instead.
        scans = [i.page for i in infos if i.kind == "scan"]
        if scans and not any(step.engine.kind == "ocr" for step in reading.steps):
            print(f"No OCR engine is installed here, and {_pages(scans)} {'is a scan' if len(scans) == 1 else 'are scans'}"
                  ": nothing was read. Install the OCR engines first (Install PDF engines).", flush=True)
            return 1
        if args.plan:
            return 0
        results = plan.execute(reading, work, copy, digest, use_cache=not args.again,
                               say=lambda line: print(line, flush=True), status=STATUS)
        for name, why in reading.skipped:
            results.setdefault(name, EngineResult(name, "", problem=why))
        if not any(not r.problem and r.pages for r in results.values()):
            print("No engine could read it.")
            return 1
        own_title = pdfinfo.title(copy)
        if own_title.strip().lower() in (pdf.stem.lower(), pdf.name.lower()):
            own_title = ""   # a title that is only the file's name (Pillow writes one into every PDF it saves)
        STATUS(progress.COMPOSE, 0.0, f"comparing the readings word by word, {len(pages)} pages", force=True)
        document = compose.compose(results, infos, own_title, pdf.name, fallback=pdf.stem)
        STATUS(progress.COMPOSE, 0.8, "writing the Markdown and the review", force=True)
        written = markdown.write(document, out, stem, marks=not args.no_marks)
    finally:
        runner.remove_work(work)
    flags = len(document.flags)
    print(f"\n{flags} place{'s' if flags != 1 else ''} where the readers disagreed"
          + (" (each marked [?n] in the Markdown, and listed in the review)." if flags else "."))
    for path in written:
        print(f"  {path}")
    # Every OCR engine failed on some scanned page: the files are written for a person to see, but the reading isn't
    # whole, so it ends with an error (the last line says why) and isn't taken for the PDF's text.
    unread = [p.page for p in document.pages if compose.NO_READING in p.notes]
    if unread:
        print(f"No engine could read {_pages(unread)}: the reading isn't complete.", flush=True)
        return 1
    return 0


def _pages(numbers: list[int]) -> str:
    """Page numbers in words: "page 3", "pages 1, 2 and 5".

    >>> _pages([3]), _pages([1, 2, 5])
    ('page 3', 'pages 1, 2 and 5')
    """
    if len(numbers) == 1:
        return f"page {numbers[0]}"
    return "pages " + ", ".join(map(str, numbers[:-1])) + f" and {numbers[-1]}"


# What each engine is good for, in a few words, for the engines page.
ABOUT = {
    "pdfplumber": "text, ruled tables, font sizes", "pdfminer": "text, its own layout analysis",
    "pypdfium2": "text (Google's PDF engine)", "pypdf": "text (pure Python)", "pymupdf": "text and tables (MuPDF)",
    "poppler": "text (the xpdf line)", "pdfcraft": "text (ArtCraft's PdfCraft)", "liteparse": "text (PDFium, Node)",
    "pdf2md": "text (Mozilla's PDF.js, Node)", "opendataloader": "text in its own reading order (Java)",
    "tesseract": "OCR (Google's Tesseract)",
    "ocrmypdf": "OCR, straightens pages first (Tesseract)", "pdfcraft-ocr": "OCR (ArtCraft's PdfCraft)",
    "windows-ocr": "OCR built into Windows", "onnxtr": "OCR, neural (docTR)", "rapidocr": "OCR, PaddleOCR's models",
    "rapidocr-medium": "OCR, PaddleOCR's larger models (slower)",
    "paddleocr-vl": "reads whole pages (PaddleOCR's document model)",
    "camelot": "ruled tables", "tabula": "tables (Java)", "img2table": "tables in scans",
}
# What each kind of engine is called after its name in the window's tick boxes.
KIND_WORDS = {"text": "text", "ocr": "OCR", "table": "tables"}
# The short names the engines page shows.
SHORT = {"pypdfium2": "PDFium", "pymupdf": "PyMuPDF", "poppler": "Poppler", "pdfcraft": "PdfCraft",
         "pdf2md": "pdf2md", "opendataloader": "OpenDataLoader", "tesseract": "Tesseract",
         "ocrmypdf": "OCRmyPDF", "pdfcraft-ocr": "PdfCraft OCR", "onnxtr": "docTR", "rapidocr": "RapidOCR",
         "rapidocr-medium": "RapidOCR medium", "paddleocr-vl": "PaddleOCR-VL", "camelot": "Camelot",
         "img2table": "img2table", "pdfminer": "pdfminer.six"}
SECTIONS = (("READ THE TEXT A PDF ALREADY HAS", "text"), ("READ THE PAGE AS A PICTURE (OCR)", "ocr"),
            ("FIND TABLES", "table"))
RULE = "-" * 92


def cmd_engines(args) -> int:
    """The engines page: this computer, a summary, then each kind of engine with what it does and whether it's here.
    Laid out to be read in the window's results box (monospace, about 92 characters)."""
    import json

    from . import install

    here = machine.this_machine()
    checked = check_all()
    listed = [name for name, e in ENGINES.items() if checked[name][0] and plan.fits(e, here)]
    if args.names:
        # The "Engines to use" tick boxes of Project Analyzer's page: every engine installed that this computer has
        # the memory for (one waiting for memory to be free is listed: it runs when there is), ticked as `read`
        # uses them when none are named, so the AI model starts unticked, and marked.
        print(json.dumps({"choices": [{"value": name, "label": _tick_label(name), "on": name in DEFAULT}
                                      for name in listed], "note": HEAVY_NOTE}))
        return 0
    if args.suggest:
        # "Check this computer": the ones it runs well now, and why the others are left out. Never the AI model: it
        # takes the video card or the whole computer while it reads, so it's the person's own choice, ticked by hand.
        from . import gpu

        card = gpu.best() if any(ENGINES[name].gpu_gb for name in listed) else None
        left = {name: plan.why_not_here(ENGINES[name], here, card) for name in listed}
        tick = [name for name in listed if not left[name] and not ENGINES[name].heavy]
        out = "; ".join(f"{SHORT.get(n, ENGINES[n].title)} ({why})" for n, why in left.items() if why)
        print(json.dumps({"tick": tick, "note": f"{here.describe()}: {len(tick)} of {len(listed)} ticked."
                          + (f" Left out: {out}." if out else "") + " The AI model (*) is ticked only by hand."}))
        return 0
    rows = []
    for engine in ENGINES.values():
        ok, said = checked[engine.name]
        too_big = ok and not plan.fits(engine, here)
        short = engine.heavy and here.free_gb and engine.min_free_gb > here.free_gb + 0.5
        state = ("missing" if not ok else "too big here" if too_big else "waits for memory" if short else "ready")
        rows.append((engine, state, _version(engine.name, said) if ok else ""))
    ready = sum(1 for _e, s, _v in rows if s == "ready")
    print(f"PDF CROSSCHECK {__version__}")
    print(RULE)
    print(f"  This computer   {here.total_gb} GB of memory ({here.free_gb} GB free now), {here.cores} cores")
    # One card a line: two cards side by side ran past the 100 characters the window's results box shows.
    cards = (here.gpu or "none found").split("; ")
    print(f"  Video card{'s' if len(cards) > 1 else ' '}     {cards[0]}")
    for card in cards[1:]:
        print(f"                  {card}")
    print(f"  AI model on     {_ai_models_on()}")
    print(f"  Ready           {ready} of {len(rows)} engines")
    waiting = [SHORT.get(e.name, e.title) for e, s, _v in rows if s in ("too big here", "waits for memory")]
    if waiting:
        print(f"  Left out now    {', '.join(waiting)}: not enough memory free, "
              + ("it runs" if len(waiting) == 1 else "they run") + " when there is")
    gone = install.missing()
    if gone:
        size = sum(p.size_mb for p in gone)
        import textwrap

        said = (f"{', '.join(p.title for p in gone)} (about {size / 1000:.1f} GB): "
                '"Install PDF engines" adds them')
        for number, line in enumerate(textwrap.wrap(said, 80)):
            print(f"  {'Missing' if number == 0 else '':16}{line}")
    else:
        print("  Missing         nothing")
    for heading, kind in SECTIONS:
        print()
        print(f"  {heading}")
        print(f"  {'':2}{'engine':18}{'version':18}what it does")
        for engine, state, version in rows:
            if engine.kind != kind:
                continue
            mark = {"ready": "+", "missing": "x"}.get(state, "~")
            shown = version if state == "ready" else state
            print(f"  {mark} {SHORT.get(engine.name, engine.title):17} {shown:17} {ABOUT.get(engine.name, '')}")
    print()
    print("  PARTS (\"Install PDF engines\" installs what's missing)")
    install.listing(lambda line: print("  " + line if line else ""))
    print()
    print(RULE)
    print("  +  ready    x  missing    ~  installed, but needs more memory free than there is now")
    print("  Readers built on the same engine count as one vote: pdfplumber and pdfminer.six; PDFium and")
    print("  LiteParse; Tesseract and OCRmyPDF. The others each vote on their own.")
    return 0


HEAVY_NOTE = ("* The AI model: it reads on the NVIDIA video card when it has room, else it needs every core for "
              "minutes a page. Off unless you tick it.")


def _tick_label(name: str) -> str:
    """An engine as its tick box names it: its short name and what kind of reading it gives, said once, and * for
    the AI model, which needs a lot of the computer (HEAVY_NOTE).

    >>> _tick_label("tesseract"), _tick_label("windows-ocr"), _tick_label("paddleocr-vl")
    ('Tesseract (OCR)', 'Windows OCR', 'PaddleOCR-VL *')
    """
    engine = ENGINES[name]
    short = SHORT.get(name, engine.title)
    kind = KIND_WORDS.get(engine.kind, engine.kind)
    return (short if kind.lower() in short.lower() else f"{short} ({kind})") + (" *" if engine.heavy else "")


def _ai_models_on() -> str:
    """Where the AI model reads here, for the engines page: the NVIDIA card (and its memory free now) or the
    processor, and why (gpu.py)."""
    from . import gpu
    from .engines import HOME
    from .places import TORCH

    card = gpu.best()
    if not gpu.allowed():
        return f"the processor ({gpu.SETTING}=cpu)"
    if not card:
        return "the processor (no NVIDIA video card with 4 GB or more)"
    if not gpu.torch_build(HOME / TORCH):
        return f"the processor, until Install PDF engines adds PyTorch's build for {card.name[:30]}"
    return f"{card.name[:30]} when it has room ({card.free_gb} of {card.total_gb} GB free now), else the processor"


def _version(name: str, said: str) -> str:
    """An engine's version as the engines page shows it: the number alone ("v5.4.0.20240606" -> "5.4.0")."""
    import re

    if name == "windows-ocr":
        return "built in"
    found = re.search(r"\d+(?:\.\d+){0,2}", said)
    return found.group(0) if found else said[:16]


def kept_digest(digest: str, cache: Path) -> str:
    """The key a PDF's readings are kept under in `cache`: its SHA-256, or, when some of its scanned pages were read
    turned upright, the key of the turned copy (runner.turned_digest), from the turns kept beside the readings. The
    bench looked under the PDF's own and found nothing for a PDF scanned sideways, so its best engine scored 0%."""
    import json

    try:
        said = json.loads((cache / runner.turns_file(digest).name).read_text(encoding="utf-8"))["pages"]
        turns = {int(page): int(degrees) for page, degrees in said.items() if int(degrees)}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        turns = {}
    return runner.turned_digest(digest, turns) if turns else digest


def kept_reading(cache: Path, digest: str, name: str) -> Path | None:
    """The newest kept reading of one engine in `cache`; "pdfcraft" doesn't take "pdfcraft-ocr"'s for its own."""
    longer = [f"{digest}-{other}-" for other in ENGINES if other.startswith(f"{name}-")]
    kept = [f for f in cache.glob(f"{digest}-{name}-*.json") if not f.name.startswith(tuple(longer))]
    return max(kept, key=lambda f: f.stat().st_mtime, default=None)


def cmd_bench(args) -> int:
    """Read every PDF in a folder that has its right answer beside it (NAME.truth.txt), and score each (bench.py)."""
    import contextlib
    import io
    import json

    from . import bench

    folder = Path(args.folder)
    out = Path(args.out) if args.out else default_out() / "Bench readings"
    pdfs = sorted(p for p in folder.glob("*.pdf") if p.with_suffix(".truth.txt").is_file())
    if not pdfs:
        print(f"No PDF in {folder} has its right answer beside it (NAME.truth.txt).")
        return 1
    print(f"{'PDF':14} {'right words':>12} {'best engine':>20} {'wrong, marked':>14} {'wrong, unmarked':>16} "
          f"{'of them important':>18} {'marks':>6}")
    worst = unread = 0
    for pdf in pdfs:
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            code = main(["read", str(pdf), "--out", str(out)] + (["--engines", args.engines] if args.engines else [])
                        + (["--ai"] if args.ai else []))
        if code:
            unread += 1
            print(f"{pdf.stem:14} couldn't be read: {(said.getvalue().strip().splitlines() or [''])[-1]}")
            continue
        md = (out / f"{pdf.stem}.md").read_text(encoding="utf-8")
        data = json.loads((out / f"{pdf.stem}.json").read_text(encoding="utf-8"))
        digest = kept_digest(runner.sha256(pdf), places.reading_cache(out))[:24]
        engine_words = {}
        for name in data.get("engines", {}):
            kept = kept_reading(places.reading_cache(out), digest, name)
            if kept:
                reading = json.loads(kept.read_text(encoding="utf-8"))
                engine_words[name] = [w["text"] for page in reading.get("pages", []) for w in page.get("words", [])]
        got = bench.score(pdf.with_suffix(".truth.txt").read_text(encoding="utf-8"), md, data, engine_words)
        worst = max(worst, got["important_unmarked"])
        print(f"{pdf.stem:14} {got['right']:>11.1%} {got['best']:>8.1%} {got['best_engine'][:11]:>11} "
              f"{got['marked']:>14} {got['unmarked']:>16} {got['important_unmarked']:>18} {got['flags']:>6}")
        if args.verbose and got["quiet"]:
            print(f"{'':14} not marked: {' '.join(got['quiet'])}")
    return 1 if worst or unread else 0


def cmd_pages(args) -> int:
    """Each PDF's page kinds, one JSON line per file (see the module's description). A file that can't be read gets
    an error line and the rest go on."""
    import json

    for name in args.pdfs:
        line: dict = {"file": name}
        try:
            line["pages"] = [{"page": i.page, "kind": i.kind, "ocr_layer": i.ocr_layer}
                             for i in pdfinfo.classify(Path(name))]
        except Exception as error:  # noqa: BLE001 - a damaged or locked PDF is reported, never stops the list
            line["error"] = f"{type(error).__name__}: {error}"[:300]
        print(json.dumps(line), flush=True)
    return 0


def cmd_install(args) -> int:
    """`install [--yes] [--to FOLDER]`. With --to, the engines folder is chosen and remembered first (places.py);
    the engines' folders were worked out when this process started, so a new folder is then listed and installed by
    a fresh process."""
    import os
    import subprocess

    from . import engines, install, places

    if getattr(args, "to", None):
        before = places.engines_home()
        try:
            home = places.choose_home(Path(args.to))
        except (ValueError, OSError) as error:
            print(f"The engines folder wasn't changed: {error}.", flush=True)
            return 1
        if home.resolve() == before.resolve():
            print(f"The engines folder stays {home}.\n", flush=True)
        else:
            left = [name for name in (places.LIGHT, places.TORCH, "tools", "models") if (before / name).exists()]
            print(f"The engines folder is now {home}."
                  + (f" What was installed in {before} ({', '.join(left)}) stays there and isn't used: delete "
                     "it to free its space." if left else "") + "\n", flush=True)
        if os.environ.get("PDF_CROSSCHECK_HOME"):
            print("(PDF_CROSSCHECK_HOME is set, and wins over the folder chosen while it is.)\n", flush=True)
        if engines.HOME.resolve() != places.engines_home().resolve():
            command = [sys.executable, "-m", "pdf_crosscheck", "install", *(["--yes"] if args.yes else []),
                       *(["--updates"] if getattr(args, "updates", False) else [])]
            env = {**os.environ, "PYTHONPATH": str(places.ROOT / "src"), "PYTHONIOENCODING": "utf-8"}
            # Its lines are passed on here: started without a window, a process left to write to its own output
            # writes to a hidden console instead, and the window (or a log) saw nothing after the first line.
            child = subprocess.Popen(command, env=env, creationflags=places.NO_WINDOW, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            for line in child.stdout:
                print(line.rstrip("\n"), flush=True)
            return child.wait()
    def say(line: str) -> None:
        print(line, flush=True)

    code = install.main(args.yes, say=say)
    if getattr(args, "updates", False):
        from . import updates

        updates.report(say)
    return code


def cmd_machine(args) -> int:
    print("This computer: " + machine.this_machine().describe())
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="pdf_crosscheck", description=__doc__.split("\n\n")[0])
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("read", help="read PDFs with every engine, cross-check, write Markdown (one .md per PDF)")
    p.add_argument("pdf", nargs="+", help="one or more PDFs, read one after another")
    p.add_argument("--out", help="the output folder (default Documents\\PDF Crosscheck)")
    p.add_argument("--pages", default="", help='pages, like "1-3,7" (default all)')
    p.add_argument("--engines", default="", help="only these engines, separated by commas")
    p.add_argument("--ai", action="store_true",
                   help="also the AI model (PaddleOCR-VL): on the NVIDIA card when it has room, else every core")
    p.add_argument("--fast", action="store_true", help="don't OCR pages with a clean text layer")
    p.add_argument("--no-marks", action="store_true", help="leave the [?n] marks out of the Markdown")
    p.add_argument("--again", action="store_true", help="read again, not from the cache")
    p.add_argument("--plan", action="store_true", help="only say which engines would run, how, and how long")
    p.set_defaults(run=cmd_read)
    p = sub.add_parser("engines", help="the engines on this computer")
    p.add_argument("--names", action="store_true", help="only the ones installed that fit this computer, as JSON")
    p.add_argument("--suggest", action="store_true", help="only the ones this computer runs well now, as JSON")
    p.set_defaults(run=cmd_engines)
    p = sub.add_parser("pages", help="each page's kind (text, mixed, scan), one JSON line per PDF")
    p.add_argument("pdfs", nargs="+")
    p.set_defaults(run=cmd_pages)
    p = sub.add_parser("bench", help="read and score every PDF in a folder that has its right answer (NAME.truth.txt)")
    p.add_argument("folder")
    p.add_argument("--out", help="where the readings go (default: Bench readings beside the default output)")
    p.add_argument("--verbose", action="store_true", help="also list the wrong words that weren't marked")
    # RapidOCR medium isn't in a reading unless it's named, so scoring it needs this (a list with it and the others).
    p.add_argument("--engines", default="", help="only these engines, separated by commas (default as `read`)")
    p.add_argument("--ai", action="store_true", help="also the AI model, as `read --ai`")
    p.set_defaults(run=cmd_bench)
    p = sub.add_parser("install", help="list the engine parts that are missing; --yes installs them")
    p.add_argument("--yes", action="store_true", help="download and install them (about 5 GB when all are missing)")
    p.add_argument("--updates", action="store_true",
                   help="also say which installed engines have a newer version (only asks; downloads nothing)")
    p.add_argument("--to", metavar="FOLDER",
                   help="put the engines in this folder from now on (remembered; default the plug-in's own folder)")
    p.set_defaults(run=cmd_install)
    sub.add_parser("install-missing", help="install the missing parts (the window asks first)").set_defaults(
        run=cmd_install, yes=True)
    sub.add_parser("machine", help="this computer's memory and cores").set_defaults(run=cmd_machine)
    args = parser.parse_args(argv)
    return args.run(args)
