"""Sizing a reading to the computer (plan.py), on made-up computers: what's left out, what's split, the estimate."""

import contextlib
import doctest
import io
import json
import unittest
from pathlib import Path
from unittest import mock

import setup_path  # noqa: F401 - the package in src/, without installing
from pdf_crosscheck import cli, engines, machine, plan, progress
from pdf_crosscheck.engines import more_text
from pdf_crosscheck.machine import Machine
from pdf_crosscheck.pdfinfo import PageInfo


def load_tests(loader, tests, ignore):
    tests.addTests(doctest.DocTestSuite(more_text))
    tests.addTests(doctest.DocTestSuite(cli))
    tests.addTests(doctest.DocTestSuite(progress))
    from pdf_crosscheck.engines import docling_engines, tables
    tests.addTests(doctest.DocTestSuite(docling_engines))
    tests.addTests(doctest.DocTestSuite(tables))
    from pdf_crosscheck import wordlist
    tests.addTests(doctest.DocTestSuite(wordlist))
    return tests


class PatienceTest(unittest.TestCase):
    def test_a_queue_gives_engines_more_time(self):
        from pdf_crosscheck import runner

        easyocr = engines.ENGINES["easyocr"]
        with mock.patch.dict("os.environ", {"PDF_CROSSCHECK_PATIENCE": ""}):
            usual = runner.time_allowed(easyocr, 228)
        with mock.patch.dict("os.environ", {"PDF_CROSSCHECK_PATIENCE": "3"}):
            patient = runner.time_allowed(easyocr, 228)
        with mock.patch.dict("os.environ", {"PDF_CROSSCHECK_PATIENCE": "0.1"}):
            never_less = runner.time_allowed(easyocr, 228)
        self.assertEqual(usual, 120 + 600 + 15 * 228 * 4)
        self.assertEqual(patient, 120 + 600 + 15 * 228 * 4 * 3, "its pages get 3 times the time, not its start")
        self.assertEqual(never_less, usual)


class OwnPythonTest(unittest.TestCase):
    def test_the_reading_needs_only_the_plugins_own_packages(self):
        """The reading itself runs in the plug-in's own Python (Project Analyzer's window starts it there), which has
        only what pyproject.toml lists: pdfplumber (with pdfminer), pypdfium2 and Pillow. Each engine runs in its own
        Python. turn_pages imported pypdf, in the engines' Python only, so a PDF with a sideways scan stopped the
        window's reading with "No module named 'pypdf'". Every import is looked at, inside functions too."""
        import ast
        import sys

        src = Path(setup_path.__file__).resolve().parent.parent / "src" / "pdf_crosscheck"
        own = {"pdfplumber", "pdfminer", "pypdfium2", "PIL", "pdf_crosscheck"}
        files = [p for p in src.glob("*.py") if p.name != "worker.py"] + [src / "engines" / "__init__.py"]
        outside = {}
        for path in files:
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                names = ([a.name for a in node.names] if isinstance(node, ast.Import) else
                         [node.module] if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module else [])
                for name in names:
                    top = name.split(".")[0]
                    if top not in sys.stdlib_module_names and top not in own:
                        outside.setdefault(path.name, set()).add(top)
        self.assertEqual(outside, {}, "only the plug-in's own packages, outside the engines and the worker")


class PicturesFirstTest(unittest.TestCase):
    def setUp(self):
        self.saved = dict(engines._checked)
        engines._checked.update({name: (True, "test") for name in engines.ENGINES})

    def tearDown(self):
        engines._checked.clear()
        engines._checked.update(self.saved)

    def test_text_readers_start_while_the_pictures_are_drawn(self):
        """The first OCR engine drew the pictures itself, one at a time on one core, while it held every core:
        nothing else could start, and the computer sat idle for minutes. The pictures are drawn first, side by side,
        while the text readers read; an OCR engine starts once they're drawn."""
        import tempfile
        import threading
        import time

        from pdf_crosscheck.model import EngineResult

        made = plan.make(["pdfplumber", "onnxtr"], pages(6, "mixed"), here=BIG)
        events: list[tuple[str, float]] = []
        lock = threading.Lock()

        def note(what: str) -> None:
            with lock:
                events.append((what, time.monotonic()))

        def draw(copy, work, wanted, processes=None):
            note(f"drawing {len(wanted)} with {processes}")
            time.sleep(0.6)
            note("drawn")

        def read(engine, *_a, **_k):
            note(f"start {engine.name}")
            time.sleep(0.1)
            return EngineResult(engine.name, "1")

        with tempfile.TemporaryDirectory() as work, \
                mock.patch.object(plan.runner, "draw_pages", side_effect=draw), \
                mock.patch.object(plan.runner, "run_engine", side_effect=read), \
                mock.patch.object(plan.os, "cpu_count", return_value=16):
            plan.execute(made, Path(work), Path("x.pdf"), "d", use_cache=False, say=lambda _line: None)
        when = {what: at for what, at in events}
        drawing = next(what for what, _at in events if what.startswith("drawing"))
        self.assertEqual(drawing.split()[1], "6", "every page the OCR engine reads")
        self.assertGreater(int(drawing.split()[-1]), 1, "in several processes")
        self.assertLess(when["start pdfplumber"], when["drawn"], "the text reader didn't wait for the pictures")
        self.assertGreater(when["start onnxtr"], when["drawn"], "the OCR engine started once they were drawn")


class StatusTest(unittest.TestCase):
    def test_reading_says_what_is_reading_and_how_far(self):
        """The bar at the bottom of Project Analyzer's window only moved, with "Read PDFs thoroughly..." beside it, for
        hours: a line came only when an engine ended. Now every few seconds: how many are done, which are reading,
        how long so far and to go, in the reading's share of the bar."""
        import time

        from pdf_crosscheck.model import EngineResult

        made = plan.make(["pdfplumber", "pypdfium2"], pages(4, "text"), here=BIG)
        lines: list[str] = []

        def slow(engine, *_a, **_k):
            time.sleep(0.3)
            return EngineResult(engine.name, "1")

        with mock.patch.object(plan.runner, "run_engine", side_effect=slow), \
                mock.patch.object(progress, "EVERY", 0.05):
            plan.execute(made, Path("."), Path("x.pdf"), "d", say=lambda _line: None,
                         status=progress.Status(lines.append, every=0))
        self.assertTrue(lines, "status lines while it reads")
        shares = [int(line.split()[1].rstrip("%")) for line in lines]
        self.assertTrue(all(line.startswith("status: ") and "reading:" in line for line in lines), lines)
        self.assertTrue(all(5 <= s <= 92 for s in shares), shares)
        self.assertTrue(any("reading now: pdfplumber" in line or "reading now: PDFium" in line for line in lines), lines)


def pages(n: int, kind: str = "scan") -> list[PageInfo]:
    return [PageInfo(i, 612, 792, kind, 0 if kind == "scan" else 500, 0.0) for i in range(1, n + 1)]


LAPTOP = Machine(6.8, 2.5, 12, "")
BIG = Machine(96.0, 80.0, 16, "")


class PlanTest(unittest.TestCase):
    def setUp(self):
        # Every engine "installed", so the plan is about the computer alone.
        self.saved = dict(engines._checked)
        engines._checked.update({name: (True, "test") for name in engines.ENGINES})

    def tearDown(self):
        engines._checked.clear()
        engines._checked.update(self.saved)

    def test_heavy_engine_left_out_where_it_cant_fit(self):
        small = Machine(2.5, 1.5, 4, "")
        made = plan.make(["tesseract", "florence"], pages(2, "mixed"), here=small)
        self.assertIn("florence", [name for name, _why in made.skipped], "1.2 GB free can't be had on a 2.5 GB computer")
        self.assertIn("tesseract", [s.engine.name for s in made.steps])

    def test_heavy_engine_left_out_while_memory_is_short(self):
        made = plan.make(["tesseract", "granite-docling"], pages(2), here=LAPTOP)
        self.assertIn("granite-docling", [name for name, _why in made.skipped],
                      "it runs alone and needs 4 GB free: with 2.5 free it isn't counted in the estimate")
        self.assertIn("granite-docling", [s.engine.name for s in plan.make(["granite-docling"], pages(2), here=BIG).steps])

    def test_kept_reading_never_left_out_for_memory(self):
        made = plan.make(["granite-docling"], pages(2), here=LAPTOP,
                         kept=lambda engine, pages: engine.name == "granite-docling")
        self.assertEqual(made.skipped, [], "its reading is in the cache: no memory needed")
        self.assertEqual([(s.engine.name, s.memory_gb) for s in made.steps], [("granite-docling", 0.0)])

    def test_long_scan_split_across_cores(self):
        made = plan.make(["tesseract"], pages(200), here=BIG)
        step = made.steps[0]
        self.assertGreater(step.processes, 8, "a 200-page scan gets a Tesseract per core on a big PC")
        self.assertLess(step.seconds, 200 * 3 / 8, "and the estimate shrinks with it")
        laptop = plan.make(["tesseract"], pages(200), here=LAPTOP).steps[0]
        self.assertLess(laptop.processes, step.processes, "fewer on a laptop with little memory free")

    def test_threaded_and_heavy_engines_get_every_core(self):
        made = plan.make(["onnxtr", "easyocr"], pages(3), here=BIG)
        self.assertTrue(all(s.threads == 16 for s in made.steps))

    def test_pages_by_kind(self):
        mixed = pages(2, "text") + [PageInfo(3, 612, 792, "scan", 0, 0.0)]
        made = plan.make(["pypdf", "tesseract", "img2table"], mixed, fast=True, here=BIG)
        by = {s.engine.name: s.pages for s in made.steps}
        self.assertEqual(by["pypdf"], [1, 2, 3])
        self.assertEqual(by["tesseract"], [3], "--fast: no OCR on clean text pages")

    def test_estimate_lays_heavy_after_light(self):
        made = plan.make(["pdfplumber", "pypdfium2", "easyocr"], pages(10, "text"), here=LAPTOP)
        heavy = sum(s.seconds for s in made.steps if s.engine.heavy)
        self.assertGreaterEqual(made.seconds, heavy)
        self.assertIn("minute", made.describe())



class EngineTicksTest(unittest.TestCase):
    """The lists behind Project Analyzer's "Engines to use" tick boxes (`engines --names`) and its "Check this
    computer" button (`engines --suggest`)."""

    def answer(self, word: str, here: Machine, missing=()):
        saved = dict(engines._checked)
        engines._checked.update({name: (name not in missing, "test") for name in engines.ENGINES})
        out = io.StringIO()
        try:
            with mock.patch.object(machine, "this_machine", return_value=here), contextlib.redirect_stdout(out):
                self.assertEqual(cli.main(["engines", word]), 0)
        finally:
            engines._checked.clear()
            engines._checked.update(saved)
        return json.loads(out.getvalue().strip().splitlines()[-1])

    def test_only_installed_engines_that_fit_this_computer(self):
        answer = self.answer("--names", Machine(4.0, 2.0, 4, ""), missing=("pdfcraft", "pdfcraft-ocr"))
        listed = {c["value"]: c for c in answer["choices"]}
        self.assertEqual(listed["tesseract"]["label"], "Tesseract (OCR)")
        self.assertNotIn("pdfcraft", listed, "one not installed isn't offered")
        self.assertNotIn("granite-docling", listed, "nor one this computer hasn't the memory for at all")
        self.assertIn("florence", listed, "one waiting for memory to be free is offered: it runs when there is")
        self.assertEqual(list(listed), [n for n in engines.ENGINES if n in listed], "in the registry's order")
        self.assertTrue(listed["easyocr"]["label"].endswith(" *") and answer["note"].startswith("* An AI model"),
                        "the AI models are marked, and the note says what that means")

    def test_granite_docling_only_when_asked_for(self):
        answer = self.answer("--names", BIG)
        on = {c["value"]: c["on"] for c in answer["choices"]}
        self.assertFalse(on["granite-docling"], "minutes a page: not ticked at first")
        self.assertNotIn("granite-docling", engines.DEFAULT, "nor used by `read` when no engines are named")
        self.assertNotIn("granite-docling", engines.AI_MODELS, "nor by `read --ai`: only when it's named")

    def test_ai_models_only_when_ticked(self):
        """The AI models take the whole computer while they read: never by default, only with --ai or when named, and
        never ticked for the person."""
        heavy = {name for name, e in engines.ENGINES.items() if e.heavy}
        self.assertEqual(set(engines.AI_MODELS), {"easyocr", "docling", "florence"})
        self.assertFalse(heavy & set(engines.DEFAULT), "no AI model in the default list")
        on = {c["value"]: c["on"] for c in self.answer("--names", BIG)["choices"]}
        self.assertTrue(all(not v for k, v in on.items() if k in heavy), "the AI models start unticked")
        asked_for = {name for name, e in engines.ENGINES.items() if not e.on_by_default}
        self.assertTrue(all(v for k, v in on.items() if k not in heavy | asked_for), "every other engine starts ticked")
        self.assertFalse(on["rapidocr-medium"], "PaddleOCR's medium models: only when ticked")
        big = self.answer("--suggest", BIG)
        self.assertFalse(heavy & set(big["tick"]), "Check this computer never ticks one, even with memory to spare")
        self.assertIn("ticked only by hand", big["note"])

    def test_read_takes_the_ai_models_only_when_asked(self):
        from pdf_crosscheck import cli

        import tempfile

        import makepdf

        def planned(*words):
            """The plan `read --plan` says, on a big made-up computer with every engine installed."""
            said = io.StringIO()
            saved = dict(engines._checked)
            engines._checked.update({name: (True, "test") for name in engines.ENGINES})
            try:
                with tempfile.TemporaryDirectory() as home, contextlib.redirect_stdout(said), \
                        mock.patch.object(machine, "this_machine", return_value=BIG):
                    pdf = Path(home) / "in" / "elm.pdf"
                    pdf.parent.mkdir()
                    makepdf.elm_street(pdf)
                    cli.main(["read", str(pdf), "--out", str(Path(home) / "out"), "--plan", *words])
            finally:
                engines._checked.clear()
                engines._checked.update(saved)
            return said.getvalue()

        plain, ai = planned(), planned("--ai")
        self.assertNotIn("EasyOCR", plain, "no AI model without --ai")
        self.assertIn("EasyOCR", ai)
        self.assertIn("Docling", planned("--engines", "tesseract,docling"), "named, it's used")
        named_ai = planned("--engines", "tesseract", "--ai")
        self.assertIn("Tesseract", named_ai)
        self.assertIn("EasyOCR", named_ai, "--ai adds the AI models to the engines named")

    def test_check_this_computer(self):
        laptop = self.answer("--suggest", Machine(6.8, 1.8, 12, ""))
        self.assertIn("tesseract", laptop["tick"])
        self.assertNotIn("docling", laptop["tick"], "an AI model needing more memory free than there is now")
        self.assertNotIn("granite-docling", laptop["tick"])
        self.assertIn("Docling (needs 2.5 GB free, 1.8 GB is free now)", laptop["note"])
        big = self.answer("--suggest", BIG)
        self.assertIn("tesseract", big["tick"])
        self.assertNotIn("docling", big["tick"], "an AI model is ticked only by hand, even with memory to spare")
        self.assertNotIn("granite-docling", big["tick"], "too slow for every page even with memory to spare")
        self.assertIn("granite-docling (about 4 minutes a page here)", big["note"])

    def test_the_page_asks_for_it(self):
        manifest = json.loads((Path(__file__).parents[1] / "plugin.json").read_text(encoding="utf-8"))
        read = next(p for p in manifest["pages"] if p["command"] == "read")
        field = next(f for f in read["fields"] if f.get("option") == "--engines")
        self.assertEqual((field["kind"], field["choices_from"], field["suggest_from"]),
                         ("ticks", "engines --names", "engines --suggest"))
        ai = next(f for f in read["fields"] if f.get("option") == "--ai")
        self.assertEqual(ai["kind"], "tick", "the AI models have a tick of their own on the page")
        self.assertFalse(ai.get("more"), "shown, not hidden under more options")
        pdfs = next(f for f in read["fields"] if f.get("name") == "pdf")
        self.assertEqual(pdfs["kind"], "files", "the person picks one or several PDFs")
        self.assertNotIn("pdf_reader", manifest, "Project Analyzer never reads a job through the plug-in")


if __name__ == "__main__":
    unittest.main()
