"""One engine's reading, in a process of its own: `python -m pdf_crosscheck.worker ENGINE PDF OUT.json WORK
--pages 1,2,3`; `--check ENGINE` only says whether the engine is ready here, as one JSON line (engines.available asks
an engine's own Python that way); `--render PDF WORK 1,2,3` draws the pages' pictures for OCR (runner.py). runner.py starts it under a memory cap and reads OUT.json; a crash or a cap reached ends only this
process. OUT.json is written whole and then renamed into place, so a half-written reading is never taken."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import pdfinfo
from .engines import ENGINES
from .model import EngineResult


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    pdfinfo.quiet_pdfminer()     # an engine built on pdfminer (pdfplumber, pdfminer.six) warns the same way
    if argv[:1] == ["--check"] and len(argv) == 2:
        from .engines import check_here

        ok, said = check_here(ENGINES[argv[1]])
        print(json.dumps({"ok": ok, "said": said}))
        return 0
    if argv[:1] == ["--render"] and len(argv) == 4:
        from .engines import render

        for number in argv[3].split(","):
            render.page_image(Path(argv[1]), int(number), Path(argv[2]))
        return 0
    parser = argparse.ArgumentParser(prog="pdf_crosscheck.worker")
    parser.add_argument("engine", choices=sorted(ENGINES))
    parser.add_argument("pdf")
    parser.add_argument("out")
    parser.add_argument("work")
    parser.add_argument("--pages", required=True)
    args = parser.parse_args(argv)
    engine = ENGINES[args.engine]
    pdf, out, work = Path(args.pdf), Path(args.out), Path(args.work)
    pages = [int(p) for p in args.pages.split(",")]
    from .engines import check_here

    ok, version = check_here(engine)
    started = time.monotonic()
    if not ok:
        result = EngineResult(engine.name, "", problem=version)
    else:
        infos = pdfinfo.load(work / "pages.json")
        try:
            result = EngineResult(engine.name, version, engine.reader()(pdf, pages, work, infos))
        except MemoryError:
            result = EngineResult(engine.name, version, problem="it ran out of the memory it was given")
        except Exception as error:  # noqa: BLE001 - any failure is this engine's alone, said in its result
            result = EngineResult(engine.name, version, problem=f"{type(error).__name__}: {error}"[:500])
    result.seconds = round(time.monotonic() - started, 2)
    scratch = out.with_suffix(".part")
    scratch.write_text(json.dumps(result.to_dict()), encoding="utf-8")
    scratch.replace(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
