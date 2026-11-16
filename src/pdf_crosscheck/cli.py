"""The commands.

    python -m pdf_crosscheck read FILE.pdf [--out FOLDER] [--pages 1-3,7] [--engines a,b] [--fast] [--no-marks]
    python -m pdf_crosscheck engines        which engines are on this computer, and which family each votes for
    python -m pdf_crosscheck machine        this computer's memory, cores and graphics card

`read` writes NAME.md, NAME.review.md and NAME.json into the output folder (default Documents\\PDF Crosscheck). The
output folder may not be the PDF's own folder or inside it: a PDF in a job folder leaves that folder untouched.
`--fast` doesn't OCR pages that have a clean text layer (OCR still reads scans and pictures). Before reading it says
the plan (plan.py): which engines, how many at once on this computer, about how long; `--plan` stops there.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__, compose, machine, markdown, pdfinfo, plan, runner
from .engines import ENGINES
from .model import EngineResult


def default_out() -> Path:
    return Path.home() / "Documents" / "PDF Crosscheck"


def _inside(path: Path, folder: Path) -> bool:
    try:
        path.resolve().relative_to(folder.resolve())
        return True
    except ValueError:
        return False


def cmd_read(args) -> int:
    pdf = Path(args.pdf)
    if not pdf.is_file():
        print(f"There's no file {pdf}.")
        return 1
    with open(pdf, "rb") as f:
        if not f.read(1024).lstrip().startswith(b"%PDF"):
            print(f"{pdf.name} isn't a PDF.")
            return 1
    out = Path(args.out) if args.out else default_out()
    if _inside(out, pdf.parent):
        print(f"The output folder {out} is the PDF's own folder or inside it. Choose another folder: nothing is ever "
              "written next to the PDF (it may be in a job folder).")
        return 1
    wanted = [e.strip() for e in args.engines.split(",")] if args.engines else list(ENGINES)
    unknown = [e for e in wanted if e not in ENGINES]
    if unknown:
        print(f"Unknown engine {', '.join(unknown)}. `engines` lists them.")
        return 1
    work, copy, digest = runner.prepare(pdf)
    try:
        pages = pdfinfo.parse_pages(args.pages, pdfinfo.page_count(copy))
        infos = pdfinfo.classify(copy, pages)
        pdfinfo.save(infos, work / "pages.json")
        kinds = {k: sum(1 for i in infos if i.kind == k) for k in ("text", "mixed", "scan")}
        print(f"{pdf.name}: {len(pages)} page{'s' if len(pages) != 1 else ''} "
              f"({', '.join(f'{n} {k}' for k, n in kinds.items() if n)}).", flush=True)
        reading = plan.make(wanted, infos, fast=args.fast)
        print(f"Plan: {reading.describe()}", flush=True)
        for step in reading.steps:
            how = (f"{step.processes} processes" if step.processes > 1 else
                   f"{step.threads} cores" if step.threads > 1 else "1 core")
            print(f"  {step.engine.title}: {len(step.pages)} pages, {how}, about {round(step.seconds)} s", flush=True)
        for name, why in reading.skipped:
            print(f"  not used: {ENGINES[name].title}: {why}", flush=True)
        if args.plan:
            return 0
        results = plan.execute(reading, work, copy, digest, use_cache=not args.again,
                               say=lambda line: print(line, flush=True))
        for name, why in reading.skipped:
            results.setdefault(name, EngineResult(name, "", problem=why))
        if not any(not r.problem and r.pages for r in results.values()):
            print("No engine could read it.")
            return 1
        own_title = pdfinfo.title(copy)
        if own_title.strip().lower() in (pdf.stem.lower(), pdf.name.lower()):
            own_title = ""   # a title that is only the file's name (Pillow writes one into every PDF it saves)
        document = compose.compose(results, infos, own_title, pdf.name, fallback=pdf.stem)
        written = markdown.write(document, out, pdf.stem, marks=not args.no_marks)
    finally:
        runner.remove_work(work)
    flags = len(document.flags)
    print(f"\n{flags} place{'s' if flags != 1 else ''} where the readers disagreed"
          + (" (each marked [?n] in the Markdown, and listed in the review)." if flags else "."))
    for path in written:
        print(f"  {path}")
    return 0


def cmd_engines(args) -> int:
    print(f"PDF Crosscheck Plugin {__version__} on {machine.this_machine().describe()}.")
    print("Engines (readers sharing an engine vote once, as one family):")
    for engine in ENGINES.values():
        ok, said = engine.available()
        state = f"ready, {said}" if ok else f"not available: {said}"
        needs = (f"needs {engine.min_free_gb} GB free" + (", runs alone" if engine.heavy else "")
                 + (", split across cores on long PDFs" if engine.split else ""))
        print(f"  {engine.name:15} {engine.kind:8} family {engine.family:12} {state}")
        print(f"  {'':15} {needs}; from: {engine.source}; license: {engine.license}")
    return 0


def cmd_machine(args) -> int:
    print("This computer: " + machine.this_machine().describe())
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="pdf_crosscheck", description=__doc__.split("\n\n")[0])
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("read", help="read a PDF with every engine, cross-check, write Markdown")
    p.add_argument("pdf")
    p.add_argument("--out", help="the output folder (default Documents\\PDF Crosscheck)")
    p.add_argument("--pages", default="", help='pages, like "1-3,7" (default all)')
    p.add_argument("--engines", default="", help="only these engines, separated by commas")
    p.add_argument("--fast", action="store_true", help="don't OCR pages with a clean text layer")
    p.add_argument("--no-marks", action="store_true", help="leave the [?n] marks out of the Markdown")
    p.add_argument("--again", action="store_true", help="read again, not from the cache")
    p.add_argument("--plan", action="store_true", help="only say which engines would run, how, and how long")
    p.set_defaults(run=cmd_read)
    sub.add_parser("engines", help="the engines on this computer").set_defaults(run=cmd_engines)
    sub.add_parser("machine", help="this computer's memory and cores").set_defaults(run=cmd_machine)
    args = parser.parse_args(argv)
    return args.run(args)
