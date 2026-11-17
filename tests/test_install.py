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

    def test_an_engine_without_its_model_is_not_ready(self):
        """A reading never downloads a model by itself: an AI engine whose model isn't in the plug-in's folder says so
        and is left out (the installer's AI models part is where downloads are asked for)."""
        import sys
        import tempfile
        import types
        from unittest import mock

        from pdf_crosscheck.engines import docling_engines, more_ocr, torch_engines

        fakes = {"easyocr": types.SimpleNamespace(__version__="1"), "transformers": types.SimpleNamespace(__version__="1"),
                 "docling": types.ModuleType("docling"), "onnxtr": types.SimpleNamespace(__version__="1")}
        with tempfile.TemporaryDirectory() as empty, mock.patch.dict(sys.modules, fakes), \
                mock.patch.object(torch_engines, "EASYOCR_MODELS", Path(empty) / "easyocr"), \
                mock.patch.object(torch_engines, "FLORENCE_MODELS", Path(empty) / "florence"), \
                mock.patch.object(docling_engines, "MODELS", Path(empty) / "docling"), \
                mock.patch.object(more_ocr, "ONNXTR_MODELS", Path(empty) / "onnxtr"):
            for check in (torch_engines.available_easyocr, torch_engines.available_florence,
                          docling_engines.available_docling, more_ocr.available_onnxtr):
                ok, said = check()
                self.assertFalse(ok, check.__name__)
                self.assertIn("Install PDF engines", said, check.__name__)
            self.assertFalse(torch_engines.models_here() or docling_engines.models_here() or more_ocr.models_here())

    def test_a_scan_without_an_ocr_engine_is_refused(self):
        """Plug-in set up, its engines not installed: a scanned page can't be read, so the reading stops with an error
        saying so, instead of a page that only says no engine could read it (which a program might take for text)."""
        import tempfile

        import makepdf
        from pdf_crosscheck import engines

        basic = {"pdfplumber", "pdfminer", "pypdfium2"}     # what setting the plug-in up installs
        saved = dict(engines._checked)
        engines._checked.update({n: (n in basic, "test" if n in basic else "missing") for n in engines.ENGINES})
        try:
            with tempfile.TemporaryDirectory() as home:
                (Path(home) / "in").mkdir()
                born, _truth, _picture = makepdf.elm_street(Path(home) / "in" / "elm.pdf")
                scan = makepdf.scanned(born, Path(home) / "in" / "elm-scan.pdf")
                said = io.StringIO()
                with contextlib.redirect_stdout(said):
                    code = cli.main(["read", str(scan), "--out", str(Path(home) / "out"), "--again"])
                self.assertEqual(code, 1)
                self.assertIn("No OCR engine is installed", said.getvalue().strip().splitlines()[-1])
                self.assertFalse((Path(home) / "out" / "elm-scan.md").exists(), "nothing is written")
                said = io.StringIO()
                with contextlib.redirect_stdout(said):
                    code = cli.main(["read", str(born), "--out", str(Path(home) / "out"), "--again"])
                self.assertEqual(code, 0, "a PDF with a text layer still reads with the text engines alone")
        finally:
            engines._checked.clear()
            engines._checked.update(saved)

    def test_read_several_pdfs(self):
        """`read A.pdf B.pdf ...`: each PDF its own Markdown, in order; a second PDF of the same name (from another
        folder) doesn't write over the first; one that isn't there is said, the others are still read, and the run
        ends with an error naming it."""
        import tempfile

        import makepdf
        from pdf_crosscheck import engines

        basic = {"pdfplumber", "pdfminer", "pypdfium2"}      # quick: the text-layer readers only
        saved = dict(engines._checked)
        engines._checked.update({n: (n in basic, "test" if n in basic else "missing") for n in engines.ENGINES})
        try:
            with tempfile.TemporaryDirectory() as home:
                one, two = Path(home) / "a", Path(home) / "b"
                one.mkdir(), two.mkdir()
                first, _t, _p = makepdf.elm_street(one / "Elm St spec.pdf")
                second, _t, _p = makepdf.elm_street(two / "Elm St spec.pdf")
                out = Path(home) / "out"
                said = io.StringIO()
                with contextlib.redirect_stdout(said):
                    code = cli.main(["read", str(first), str(second), "--out", str(out)])
                self.assertEqual(code, 0, said.getvalue()[-500:])
                self.assertTrue((out / "Elm St spec.md").is_file() and (out / "Elm St spec (2).md").is_file())
                self.assertIn("Read 2 of 2 PDFs.", said.getvalue())
                said = io.StringIO()
                with contextlib.redirect_stdout(said):
                    code = cli.main(["read", str(one / "gone.pdf"), str(first), "--out", str(Path(home) / "out2")])
                self.assertEqual(code, 1)
                self.assertTrue((Path(home) / "out2" / "Elm St spec.md").is_file(), "the others are still read")
                self.assertIn("Not read: gone.pdf.", said.getvalue().strip().splitlines()[-1])
        finally:
            engines._checked.clear()
            engines._checked.update(saved)

    def test_models_stay_in_the_plugins_folder(self):
        from pdf_crosscheck.engines import ROOT, docling_engines, more_ocr, torch_engines

        for folder in (docling_engines.MODELS, more_ocr.ONNXTR_MODELS, torch_engines.EASYOCR_MODELS,
                       torch_engines.FLORENCE_MODELS):
            self.assertEqual(folder.parent, ROOT / "models", folder)

    def test_hugging_face_kept_in_the_plugin_and_quiet(self):
        """Hugging Face's own notes go to the plug-in's models folder (not ~\\.cache\\huggingface), with no progress
        bars or downloader advice in a log; a reading is offline, so it can never download a model."""
        from pdf_crosscheck.engines import HF_HOME, ROOT, model_env

        self.assertEqual(HF_HOME.parent, ROOT / "models")
        fetching, reading = model_env(offline=False), model_env(offline=True)
        self.assertEqual(fetching["HF_HOME"], str(HF_HOME))
        self.assertEqual((fetching["HF_HUB_DISABLE_PROGRESS_BARS"], fetching["HF_HUB_DISABLE_XET"]), ("1", "1"))
        self.assertNotIn("HF_HUB_OFFLINE", fetching, "the installer may download")
        self.assertEqual(reading["HF_HUB_OFFLINE"], "1", "a reading may not")
        self.assertTrue(install._noise("Fetching 11 files:  73%|#######3  | 8/11 [00:00<00:00, 10.33it/s]"))
        self.assertFalse(install._noise("Successfully installed easyocr-1.7.2"))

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
