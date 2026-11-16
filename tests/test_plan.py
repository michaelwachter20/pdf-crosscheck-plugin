"""Sizing a reading to the computer (plan.py), on made-up computers: what's left out, what's split, the estimate."""

import contextlib
import doctest
import io
import json
import unittest
from pathlib import Path
from unittest import mock

import setup_path  # noqa: F401 - the package in src/, without installing
from pdf_crosscheck import cli, engines, machine, plan
from pdf_crosscheck.engines import more_text
from pdf_crosscheck.machine import Machine
from pdf_crosscheck.pdfinfo import PageInfo


def load_tests(loader, tests, ignore):
    tests.addTests(doctest.DocTestSuite(more_text))
    tests.addTests(doctest.DocTestSuite(cli))
    return tests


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
        self.assertTrue(all(v for k, v in on.items() if k != "granite-docling"))
        self.assertNotIn("granite-docling", engines.DEFAULT, "nor used by `read` when no engines are named")

    def test_check_this_computer(self):
        laptop = self.answer("--suggest", Machine(6.8, 1.8, 12, ""))
        self.assertIn("tesseract", laptop["tick"])
        self.assertNotIn("docling", laptop["tick"], "an AI model needing more memory free than there is now")
        self.assertNotIn("granite-docling", laptop["tick"])
        self.assertIn("Docling (needs 2.5 GB free, 1.8 GB is free now)", laptop["note"])
        big = self.answer("--suggest", BIG)
        self.assertIn("docling", big["tick"])
        self.assertNotIn("granite-docling", big["tick"], "too slow for every page even with memory to spare")
        self.assertIn("granite-docling (about 4 minutes a page here)", big["note"])

    def test_the_page_asks_for_it(self):
        manifest = json.loads((Path(__file__).parents[1] / "plugin.json").read_text(encoding="utf-8"))
        read = next(p for p in manifest["pages"] if p["command"] == "read")
        field = next(f for f in read["fields"] if f.get("option") == "--engines")
        self.assertEqual((field["kind"], field["choices_from"], field["suggest_from"]),
                         ("ticks", "engines --names", "engines --suggest"))


if __name__ == "__main__":
    unittest.main()
