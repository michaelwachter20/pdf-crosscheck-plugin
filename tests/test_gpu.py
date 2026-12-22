"""The video card (gpu.py), the AI models' choice of it, the planner's estimate with it, the installer's PyTorch build
for it, and PaddleOCR-VL's registry entry. Nothing here runs on a card or downloads anything: the card is made up."""

import doctest
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import setup_path  # noqa: F401 - the package in src/, without installing
from pdf_crosscheck import engines, gpu, install, machine, plan, runner
from pdf_crosscheck.engines import vl_engines
from pdf_crosscheck.pdfinfo import PageInfo

CARD = gpu.Card("NVIDIA RTX A1000", 8.0, 6.0, "13.4")


def load_tests(loader, tests, ignore):
    tests.addTests(doctest.DocTestSuite(gpu))
    tests.addTests(doctest.DocTestSuite(vl_engines))
    return tests


def fake_torch(folder: Path, cuda: str | None) -> Path:
    """A Python folder whose PyTorch says it was built for `cuda` (None: the processor build)."""
    version = folder / "Lib" / "site-packages" / "torch" / "version.py"
    version.parent.mkdir(parents=True)
    said = repr(cuda) if cuda else "None"
    version.write_text(f"from typing import Optional\n__version__ = '2.16.0'\ncuda: Optional[str] = {said}\n",
                       encoding="utf-8")
    return folder


class CardTest(unittest.TestCase):
    def test_which_pytorch_build(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(gpu.torch_build(fake_torch(Path(root) / "a", "13.2")), "13.2")
            self.assertEqual(gpu.torch_build(fake_torch(Path(root) / "b", None)), "")
            self.assertEqual(gpu.torch_build(Path(root) / "none"), "")

    def test_an_ai_model_goes_on_the_card_only_when_it_fits(self):
        """On the card only with the card's PyTorch, the memory it needs free there with room to spare, and the
        person not having kept them on the processor; otherwise the processor, with why."""
        with tempfile.TemporaryDirectory() as root:
            card_build, cpu_build = fake_torch(Path(root) / "a", "13.2"), fake_torch(Path(root) / "b", None)
            with mock.patch.dict(os.environ, {gpu.SETTING: ""}):
                self.assertEqual(gpu.choose_device(3.0, card_build, CARD), ("cuda", "on NVIDIA RTX A1000"))
                full = gpu.Card(CARD.name, 8.0, 2.1, "13.4")      # Civil 3D holding most of it
                where, why = gpu.choose_device(3.0, card_build, full)
                self.assertEqual(where, "cpu")
                self.assertIn("2.1 GB free", why)
                self.assertEqual(gpu.choose_device(3.0, cpu_build, CARD)[0], "cpu")
                self.assertEqual(gpu.choose_device(0.0, card_build, CARD)[0], "cpu", "not an AI model")
                with mock.patch.object(gpu, "best", return_value=None):
                    self.assertEqual(gpu.choose_device(3.0, card_build)[0], "cpu", "no card")
            with mock.patch.dict(os.environ, {gpu.SETTING: "cpu"}):
                where, why = gpu.choose_device(3.0, card_build, CARD)
                self.assertEqual(where, "cpu")
                self.assertIn(gpu.SETTING, why)

    def test_the_worker_reads_on_the_card_only_when_told(self):
        """where.device(): the processor unless runner.py said "cuda" (and then only if PyTorch sees the card), so
        a library's own "auto" never takes a card that's full."""
        from pdf_crosscheck.engines import where

        with mock.patch.dict(os.environ, {"PDF_CROSSCHECK_DEVICE": "cpu"}):
            self.assertEqual(where.device(), "cpu")
        with mock.patch.dict(os.environ, {"PDF_CROSSCHECK_DEVICE": ""}):
            self.assertEqual(where.device(), "cpu")

    def test_small_cards_are_left_alone(self):
        with mock.patch.object(gpu, "cards", return_value=[gpu.Card("NVIDIA GeForce MX150", 2.0, 1.8, "12.4")]):
            self.assertIsNone(gpu.best())
        with mock.patch.object(gpu, "cards", return_value=[gpu.Card("NVIDIA T400", 2.0, 2.0, ""), CARD]):
            self.assertEqual(gpu.best(), CARD)

    def test_the_plan_counts_the_card_speed(self):
        """An AI model expected on the card is estimated at its card speed; on the processor as before."""
        here = machine.Machine(95.0, 60.0, 24, "NVIDIA RTX A1000, 8.0 GB of video memory")
        vl = engines.ENGINES["paddleocr-vl"]
        with mock.patch.object(gpu, "torch_build", return_value="13.2"), mock.patch.dict(os.environ, {gpu.SETTING: ""}):
            self.assertEqual(plan.per_page_here(vl, here, CARD), vl.gpu_seconds_per_page)
            self.assertTrue(plan.on_card(vl, CARD))
            self.assertFalse(plan.on_card(engines.ENGINES["tesseract"], CARD), "only the AI models use a card")
        self.assertEqual(plan.per_page_here(vl, here, None), vl.seconds_per_page * plan.REFERENCE_CORES / 24)
        info = PageInfo(1, 612, 792, "scan", 0, 0.0)
        with mock.patch.object(gpu, "best", return_value=CARD), mock.patch.object(gpu, "torch_build", return_value="13.2"), \
                mock.patch.dict(engines._checked, {"paddleocr-vl": (True, "1")}), \
                mock.patch.dict(os.environ, {gpu.SETTING: ""}):
            made = plan.make(["paddleocr-vl"], [info], here=here)
        self.assertTrue(made.steps[0].on_card)
        self.assertLess(made.steps[0].seconds, vl.seconds_per_page)


class TwoCardsTest(unittest.TestCase):
    def test_the_worker_sees_only_the_card_that_was_measured(self):
        """With two cards PyTorch's first can be the small one: the worker is shown only the one with room."""
        big = gpu.Card("NVIDIA RTX A4000", 16.0, 14.0, "13.4", "GPU-big")
        small = gpu.Card("NVIDIA RTX A1000", 8.0, 1.0, "13.4", "GPU-small")
        vl = engines.ENGINES["paddleocr-vl"]
        seen = {}

        def started(command, **options):
            seen.update(options["env"])
            raise OSError("not started in a test")

        with tempfile.TemporaryDirectory() as work, mock.patch.object(gpu, "cards", return_value=[small, big]), \
                mock.patch.object(gpu, "torch_build", return_value="13.2"), \
                mock.patch.dict(engines._checked, {vl.name: (True, "1")}), \
                mock.patch.object(runner, "_render_first"), mock.patch.object(runner.subprocess, "Popen", started), \
                mock.patch.dict(os.environ, {gpu.SETTING: ""}):
            result = runner.run_engine(vl, Path(work), Path("x.pdf"), "d", [1], use_cache=False)
        self.assertEqual(seen.get("CUDA_VISIBLE_DEVICES"), "GPU-big")
        self.assertIn("not started in a test", result.problem, "and a process that can't start is a problem, said")


class RegistryTest(unittest.TestCase):
    def test_every_ai_model_can_use_a_card_and_nothing_else_does(self):
        for engine in engines.ENGINES.values():
            if engine.heavy:
                self.assertGreater(engine.gpu_gb, 0, engine.name)
                self.assertGreater(engine.gpu_seconds_per_page, 0, engine.name)
            else:
                self.assertEqual(engine.gpu_gb, 0, engine.name)

    def test_paddleocr_vl_is_the_ai_model(self):
        """PaddleOCR-VL is the AI model: never in a plain reading, in one with --ai (the four other AI models were
        removed)."""
        vl = engines.ENGINES["paddleocr-vl"]
        self.assertEqual((vl.kind, vl.family, vl.heavy, vl.python), ("ocr", "paddleocr-vl", True, ".venv-torch"))
        self.assertNotIn("paddleocr-vl", engines.DEFAULT)
        self.assertEqual(engines.AI_MODELS, ("paddleocr-vl",))

    def test_paddleocr_vl_weighs_more_on_a_scan(self):
        """Its vote on a scan outweighs any two other OCR families agreeing, not four (measured on the made-up bench:
        3 read the most right words); on a text page it counts as lightly as any OCR engine."""
        vl = engines.ENGINES["paddleocr-vl"]
        others = {}
        for engine in engines.ENGINES.values():
            if engine.kind == "ocr" and engine.family != vl.family and "scan" in engine.weight:
                others[engine.family] = max(others.get(engine.family, 0), engine.weight["scan"])
        strongest = sorted(others.values(), reverse=True)
        self.assertEqual(vl.weight["scan"], 3.0)
        self.assertGreater(vl.weight["scan"], sum(strongest[:2]), "more than any two families agreeing")
        self.assertLess(vl.weight["scan"], sum(strongest[-4:]), "less than any four")
        self.assertEqual(vl.weight["text"], engines.OCR["text"], "a text page's text layer still carries the vote")
        self.assertEqual(vl_engines.VL_MODELS.parent, engines.HOME / "models")
        self.assertIn(("vl_engines", ".venv-torch", "PaddleOCR-VL"), install.MODEL_MODULES)


class InstallerTest(unittest.TestCase):
    def test_cuda_index_for_the_driver(self):
        self.assertEqual(install.cuda_indexes("13.4")[0], "https://download.pytorch.org/whl/cu134")
        self.assertEqual(install.cuda_indexes("12.8"), ["https://download.pytorch.org/whl/cu128",
                                                        "https://download.pytorch.org/whl/cu126"])
        self.assertEqual(install.cuda_indexes("11.8"), [])

    def test_pytorch_part_wants_the_card_build_only_with_a_card(self):
        with tempfile.TemporaryDirectory() as root, mock.patch.object(install.places, "engines_home",
                                                                     return_value=Path(root)):
            venv = fake_torch(Path(root) / ".venv-torch", None)
            (venv / "Lib" / "site-packages" / "transformers-5.25.0.dist-info").mkdir()
            part = next(p for p in install.PARTS if p.key == "torch")
            with mock.patch.object(install, "_right_version", return_value=True), \
                    mock.patch.object(install, "_imports", return_value=True):
                with mock.patch.object(install, "wants_card", return_value=None):
                    self.assertTrue(install.is_here(part), "no card: the processor build is right")
                with mock.patch.object(install, "wants_card", return_value=CARD):
                    self.assertFalse(install.is_here(part), "a card: the processor build is missing its build")
                (venv / "Lib" / "site-packages" / "torch" / "version.py").write_text("cuda = '13.2'\n", encoding="utf-8")
                with mock.patch.object(install, "wants_card", return_value=CARD):
                    self.assertTrue(install.is_here(part))
            self.assertEqual(install.dist_version(venv, "transformers"), "5.25.0")

    def test_the_card_build_comes_from_pytorchs_index_alone(self):
        """torch and torchvision from a CUDA index on its own (pypi.org's processor build mustn't win on a newer
        number), trying older ones when the newest hasn't them; nothing past that is changed."""
        commands = []

        def run(command, say, **_kwargs):
            commands.append(command)
            if command[-1].endswith("cu134"):
                raise RuntimeError("no torchvision for this Python")

        with tempfile.TemporaryDirectory() as root, mock.patch.object(install, "_run", run), \
                mock.patch.object(install.places, "engines_home", return_value=Path(root)), \
                mock.patch.object(gpu, "torch_build", side_effect=lambda venv: "13.2" if len(commands) > 1 else ""):
            install._card_torch(Path("python.exe"), CARD, lambda line: None)
        self.assertEqual([c[-1].rsplit("/", 1)[-1] for c in commands], ["cu134", "cu132"])
        for command in commands:
            self.assertIn("torch", command)
            self.assertIn("torchvision", command)
            self.assertNotIn("--extra-index-url", command)


if __name__ == "__main__":
    unittest.main()
