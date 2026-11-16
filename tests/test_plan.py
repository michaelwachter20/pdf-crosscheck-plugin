"""Sizing a reading to the computer (plan.py), on made-up computers: what's left out, what's split, the estimate."""

import doctest
import unittest

import setup_path  # noqa: F401 - the package in src/, without installing
from pdf_crosscheck import engines, plan
from pdf_crosscheck.engines import more_text
from pdf_crosscheck.machine import Machine
from pdf_crosscheck.pdfinfo import PageInfo


def load_tests(loader, tests, ignore):
    tests.addTests(doctest.DocTestSuite(more_text))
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


if __name__ == "__main__":
    unittest.main()
