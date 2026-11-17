"""The engines page and the installer's list (nothing is downloaded here)."""

import contextlib
import io
import unittest
from pathlib import Path

import setup_path  # noqa: F401 - the package in src/, without installing
from pdf_crosscheck import cli, install


class InstallTest(unittest.TestCase):
    def test_parts_cover_every_kind_of_download(self):
        keys = {p.key for p in install.PARTS}
        self.assertEqual(keys, {"python", "torch", "poppler", "java", "node", "tesseract", "models"})
        self.assertTrue(all(p.size_mb > 0 and p.source for p in install.PARTS))
        self.assertEqual(install.PARTS[-1].key, "models", "the models come last: they need both Pythons")

    def test_every_model_module_fetches_and_checks_its_own(self):
        import importlib

        for module, folder, _what in install.MODEL_MODULES:
            found = importlib.import_module(f"pdf_crosscheck.engines.{module}")
            self.assertTrue(callable(found.fetch_models) and callable(found.models_here), module)
            self.assertIn(folder, (".venv", ".venv-torch"))

    def test_models_stay_in_the_plugins_folder(self):
        from pdf_crosscheck.engines import ROOT, docling_engines, more_ocr, torch_engines

        for folder in (docling_engines.MODELS, more_ocr.ONNXTR_MODELS, torch_engines.EASYOCR_MODELS,
                       torch_engines.FLORENCE_MODELS):
            self.assertEqual(folder.parent, ROOT / "models", folder)

    def test_listing_downloads_nothing(self):
        said: list[str] = []
        self.assertEqual(install.main(False, say=said.append), 0)
        text = "\n".join(said)
        self.assertIn("INSTALLED", text, "what's already here is listed too")
        self.assertIn("MISSING", text)
        self.assertNotIn("Installing", text, "without --yes nothing is installed")

    def test_unzip_refuses_a_file_outside_its_folder(self):
        import tempfile
        import zipfile

        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as z:
            z.writestr("../outside.txt", "no")
        with tempfile.TemporaryDirectory() as home:
            with self.assertRaises(RuntimeError):
                install._unzip(data.getvalue(), Path(home) / "tools")
            self.assertFalse((Path(home) / "outside.txt").exists())

    def test_engines_page_reads_as_a_report(self):
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            cli.main(["engines"])
        text = said.getvalue()
        for heading in ("This computer", "Ready", "READ THE TEXT A PDF ALREADY HAS", "READ THE PAGE AS A PICTURE (OCR)",
                        "FIND TABLES", "PICTURES AND LAYOUT"):
            self.assertIn(heading, text)
        self.assertTrue(all(len(line) <= 100 for line in text.splitlines()), "it fits the window's results box")


if __name__ == "__main__":
    unittest.main()
