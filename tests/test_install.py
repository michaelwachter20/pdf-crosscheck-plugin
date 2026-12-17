"""The engines page and the installer's list (nothing is downloaded here)."""

import contextlib
import doctest
import io
import unittest
from pathlib import Path

import setup_path  # noqa: F401 - the package in src/, without installing
from pdf_crosscheck import cli, install, updates


def load_tests(loader, tests, ignore):
    tests.addTests(doctest.DocTestSuite(updates))
    tests.addTests(doctest.DocTestSuite(install))
    return tests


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
            self.assertIn(folder, (".venv-engines", ".venv-torch"))

    def test_an_engine_without_its_model_is_not_ready(self):
        """A reading never downloads a model by itself: an AI engine whose model isn't in the plug-in's folder says so
        and is left out (the installer's AI models part is where downloads are asked for)."""
        import sys
        import tempfile
        import types
        from unittest import mock

        from pdf_crosscheck.engines import more_ocr, vl_engines

        fakes = {"transformers": types.SimpleNamespace(__version__="5.27.1"),
                 "onnxtr": types.SimpleNamespace(__version__="1")}
        with tempfile.TemporaryDirectory() as empty, mock.patch.dict(sys.modules, fakes), \
                mock.patch.object(vl_engines, "VL_MODELS", Path(empty) / "paddleocr-vl"), \
                mock.patch.object(more_ocr, "ONNXTR_MODELS", Path(empty) / "onnxtr"), \
                mock.patch.object(more_ocr, "RAPIDOCR_MODELS", Path(empty) / "rapidocr"):
            for check in (vl_engines.available_paddleocr_vl, more_ocr.available_onnxtr,
                          more_ocr.available_rapidocr_medium):
                ok, said = check()
                self.assertFalse(ok, check.__name__)
                self.assertIn("Install PDF engines", said, check.__name__)
            self.assertFalse(vl_engines.models_here() or more_ocr.models_here())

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

    def test_a_reading_works_in_the_output_folder_not_on_c(self):
        """The work folder (the PDF's copy, the page pictures), the kept readings and the engines' temporary files are
        in the output folder's .pdf-crosscheck, not %TEMP% and %LOCALAPPDATA% on C:. After the reading the temporary
        files and the work folder are gone, the kept readings stay, and TEMP is as it was."""
        import os
        import tempfile
        from unittest import mock

        import makepdf
        from pdf_crosscheck import engines, places, runner

        basic = {"pdfplumber", "pdfminer", "pypdfium2"}
        saved = dict(engines._checked)
        engines._checked.update({n: (n in basic, "test" if n in basic else "missing") for n in engines.ENGINES})
        made: list[Path] = []
        real_prepare = runner.prepare

        def prepare(pdf):
            work, copy, digest = real_prepare(pdf)
            made.append(work)
            return work, copy, digest

        try:
            with tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ), \
                    mock.patch.object(runner, "prepare", prepare):
                os.environ.pop("PDF_CROSSCHECK_CACHE", None)
                temp_before, tempdir_before = os.environ.get("TEMP"), tempfile.tempdir
                (Path(home) / "in").mkdir()
                pdf, _t, _p = makepdf.elm_street(Path(home) / "in" / "elm.pdf")
                out = Path(home) / "out"
                with contextlib.redirect_stdout(io.StringIO()):
                    code = cli.main(["read", str(pdf), "--out", str(out)])
                self.assertEqual(code, 0)
                self.assertTrue((out / "elm.md").is_file())
                self.assertTrue(made and (out / places.READING) in made[0].parents, made)
                self.assertFalse(made[0].exists(), "the work folder is removed")
                self.assertTrue(list((out / places.READING / "cache").glob("*.json")), "the readings are kept there")
                self.assertFalse((out / places.READING / "temp").exists(), "the temporary files are removed")
                self.assertEqual((os.environ.get("TEMP"), tempfile.tempdir), (temp_before, tempdir_before))
                self.assertNotIn("PDF_CROSSCHECK_CACHE", os.environ)
        finally:
            engines._checked.clear()
            engines._checked.update(saved)

    def test_models_stay_in_the_engines_folder(self):
        from pdf_crosscheck.engines import HOME, more_ocr, vl_engines

        for folder in (more_ocr.ONNXTR_MODELS, more_ocr.RAPIDOCR_MODELS, vl_engines.VL_MODELS):
            self.assertEqual(folder.parent, HOME / "models", folder)

    def test_paddles_medium_models_are_an_engine_asked_for(self):
        """rapidocr-medium: PaddleOCR's medium models, in RapidOCR's family (one vote with the small ones), off unless
        named, its two files named as RapidOCR names them in the models folder (checked without RapidOCR, which the
        plug-in's own Python hasn't got), and fetched with the AI models."""
        from pdf_crosscheck import engines
        from pdf_crosscheck.engines import more_ocr

        medium = engines.ENGINES["rapidocr-medium"]
        self.assertEqual((medium.family, medium.kind, medium.on_by_default), ("paddle", "ocr", False))
        self.assertNotIn("rapidocr-medium", engines.DEFAULT + engines.AI_MODELS)
        self.assertEqual(sorted(p.name for p in more_ocr.medium_paths().values()),
                         ["PP-OCRv6_det_medium.onnx", "PP-OCRv6_rec_medium.onnx"])
        self.assertIn("PaddleOCR medium", next(p for p in install.PARTS if p.key == "models").engines)
        self.assertIn("rapidocr-medium", cli.ABOUT)
        self.assertIn("rapidocr-medium", cli.SHORT)

    def test_hugging_face_kept_in_the_engines_folder_and_quiet(self):
        """Hugging Face's own notes go to the engines' models folder (not ~\\.cache\\huggingface), with no progress
        bars or downloader advice in a log; a reading is offline, so it can never download a model."""
        from pdf_crosscheck.engines import HF_HOME, HOME, model_env

        self.assertEqual(HF_HOME.parent, HOME / "models")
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
        import os
        from unittest import mock

        # The engines folder a temporary one too: _unzip unpacks in the engines folder's .install\temp.
        with tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {"PDF_CROSSCHECK_HOME": home}):
            with self.assertRaises(RuntimeError):
                install._unzip(data.getvalue(), Path(home) / "tools")
            self.assertFalse((Path(home) / "outside.txt").exists())

    def test_engines_built_with_a_python_their_packages_have(self):
        """On a computer whose newest Python is 3.15 (onnxruntime and scikit-image had no packages for it, so the light
        and PyTorch engines couldn't install), the engines' Pythons are made from 3.12, found with the py launcher;
        with no such Python the installer says what to install instead of failing half way through pip."""
        from unittest import mock

        from pdf_crosscheck import places

        listed = " -V:3.15 *        C:\\Python315\\python.exe\n -V:3.12          F:\\Tools\\Python312\\python.exe\n"
        found = places.parse_launcher(listed)
        self.assertEqual(found[(3, 12)], Path(r"F:\Tools\Python312\python.exe"))
        import os

        with mock.patch.dict(os.environ, {}):
            os.environ.pop("PDF_CROSSCHECK_PYTHON", None)
            with mock.patch.object(places, "_running", return_value=((3, 15), Path(r"C:\Python315\python.exe"))), \
                    mock.patch.object(places, "_launcher_pythons", return_value=found), \
                    mock.patch.object(Path, "is_file", return_value=True):
                self.assertEqual(places.engine_python(), Path(r"F:\Tools\Python312\python.exe"))
            with mock.patch.object(places, "_running", return_value=((3, 12), Path(r"F:\Tools\Python312\python.exe"))):
                self.assertEqual(places.engine_python(), Path(r"F:\Tools\Python312\python.exe"), "3.12 runs: it's used")
            with mock.patch.object(places, "_running", return_value=((3, 15), Path(r"C:\Python315\python.exe"))), \
                    mock.patch.object(places, "_launcher_pythons", return_value={(3, 15): Path(r"C:\Python315\python.exe")}):
                with self.assertRaises(RuntimeError) as said:
                    places.engine_python()
                self.assertIn("Python 3.12", str(said.exception))
                self.assertIn("3.15", str(said.exception))

    def test_a_python_of_the_wrong_version_is_made_again(self):
        """An engines' Python left from before, made with 3.15, counts as missing (so Install makes it again), and its
        version is read from its pyvenv.cfg."""
        import os
        import tempfile
        from unittest import mock

        from pdf_crosscheck import places

        with tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {"PDF_CROSSCHECK_HOME": home}):
            venv = Path(home) / places.LIGHT
            venv.mkdir()
            (venv / "pyvenv.cfg").write_text("home = C:\\Python315\nversion = 3.15.0\n", encoding="utf-8")
            self.assertEqual(places.venv_version(venv), (3, 15))
            self.assertFalse(install._right_version(places.LIGHT))
            light = next(p for p in install.PARTS if p.key == "python")
            self.assertFalse(install.is_here(light))
            (venv / "pyvenv.cfg").write_text("home = F:\\Tools\\Python312\nversion = 3.12.10\n", encoding="utf-8")
            self.assertTrue(install._right_version(places.LIGHT))

    def test_the_engines_folder_can_be_chosen_and_is_remembered(self):
        """`install --to FOLDER`: the engines go there from now on, remembered outside the plug-in's folder (an update
        replaces that). A new or empty folder is used as it is; one with other files in it gets a folder of its own
        inside; the plug-in's own folder's insides and network folders are refused."""
        import os
        import tempfile
        from unittest import mock

        from pdf_crosscheck import places

        with tempfile.TemporaryDirectory() as profile, tempfile.TemporaryDirectory() as drive, \
                mock.patch.dict(os.environ, {"LOCALAPPDATA": profile}):
            os.environ.pop("PDF_CROSSCHECK_HOME", None)
            self.assertEqual(places.engines_home(), places.ROOT, "nothing chosen: the plug-in's own folder")
            new = Path(drive) / "PDF engines"
            self.assertEqual(places.choose_home(new), new)
            self.assertEqual(places.engines_home(), new, "remembered")
            self.assertTrue((new / places.MARKER).is_file())
            self.assertEqual(places.choose_home(new), new, "chosen again: used as it is")
            (Path(drive) / "my notes.txt").write_text("mine", encoding="utf-8")
            self.assertEqual(places.choose_home(Path(drive)), Path(drive) / places.SUBFOLDER,
                             "a folder with the person's files gets one of its own inside")
            self.assertEqual(places.python_in(places.TORCH),
                             Path(drive) / places.SUBFOLDER / ".venv-torch" / "Scripts" / "python.exe")
            for refused in (places.ROOT / "src", Path(r"\\server\share\engines"), Path("relative\\engines")):
                with self.assertRaises(ValueError, msg=str(refused)):
                    places.choose_home(refused)
            self.assertEqual(places.engines_home(), Path(drive) / places.SUBFOLDER, "a refusal changes nothing")
            self.assertEqual(places.choose_home(places.ROOT), places.ROOT, "back to the plug-in's own folder")
            self.assertFalse((places.ROOT / places.MARKER).exists())

    def test_downloads_wait_in_the_engines_folder_not_on_c(self):
        """pip's cache, npm's cache and the temporary folder a download unpacks in are in the engines folder: with the
        engines on D:, a full install had still put gigabytes on C: (%LOCALAPPDATA%\\pip\\cache and %TEMP%)."""
        import os
        import tempfile
        from unittest import mock

        with tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {"PDF_CROSSCHECK_HOME": home}):
            env = install.install_env({"PATH": "x"})
            for key in ("PIP_CACHE_DIR", "npm_config_cache", "TEMP", "TMP"):
                self.assertTrue(Path(env[key]).is_relative_to(Path(home)), key)
                self.assertTrue(Path(env[key]).is_dir(), key)
            self.assertEqual(env["PATH"], "x", "the rest of the environment is kept")

    def test_xpdfs_pdftotext_is_not_taken_for_poppler(self):
        """Git for Windows puts xpdf's pdftotext on PATH; it has no -bbox-layout, so the Poppler engine failed on
        every PDF and the installer, finding "Poppler", never fetched it. Only Poppler's counts."""
        import tempfile
        from unittest import mock

        from pdf_crosscheck import programs

        with tempfile.TemporaryDirectory() as folder:
            xpdf = Path(folder) / "pdftotext.exe"
            xpdf.write_bytes(b"")
            said = mock.Mock(stdout="", stderr="pdftotext version 4.06 [www.xpdfreader.com]\n")
            with mock.patch.dict("os.environ", {"PDF_CROSSCHECK_TOOLS": str(Path(folder) / "none")}), \
                    mock.patch.object(programs.shutil, "which", return_value=str(xpdf)), \
                    mock.patch.object(programs, "_roots", return_value=[]), \
                    mock.patch.object(programs.subprocess, "run", return_value=said), \
                    mock.patch.dict(programs._checked, {}, clear=True):
                self.assertIsNone(programs.find("pdftotext"))
                said.stderr = "pdftotext version 26.09.0\nCopyright 2005-2026 The Poppler Developers\n"
                programs._checked.clear()
                self.assertEqual(programs.find("pdftotext"), xpdf)

    def test_pdfcraft_in_a_folder_of_its_own_is_found(self):
        """The ArtCraft Launcher let the person install PdfCraft in F:\\pdfcraft\\PdfCraft. Apps & features records no
        folder for it, PATH and Program Files don't have it: it's found through Windows' App Paths, where the
        installer recorded pdfcraft.exe, or through the folder given Project Analyzer's What's installed."""
        import json
        import tempfile
        from unittest import mock

        from pdf_crosscheck import programs

        with tempfile.TemporaryDirectory() as folder:
            own = Path(folder) / "pdfcraft" / "PdfCraft"
            own.mkdir(parents=True)
            (own / "pdfcraft-cli.exe").write_bytes(b"")
            settings = Path(folder) / "local"
            nowhere = {"PDF_CROSSCHECK_TOOLS": str(Path(folder) / "none"), "LOCALAPPDATA": str(settings)}
            with mock.patch.dict("os.environ", nowhere), \
                    mock.patch.object(programs.shutil, "which", return_value=None), \
                    mock.patch.object(programs, "_roots", return_value=[]):
                with mock.patch.object(programs, "app_path_folders", return_value=[]):
                    self.assertIsNone(programs.find("pdfcraft"), "nowhere it's looked for")
                    (settings / "Project Analyzer").mkdir(parents=True)
                    (settings / "Project Analyzer" / "programs.json").write_text(
                        json.dumps({"pdfcraft": str(own / "pdfcraft-cli.exe")}), encoding="utf-8")
                    self.assertEqual(programs.find("pdfcraft"), own / "pdfcraft-cli.exe",
                                     "the folder given Project Analyzer's What's installed")
                    (settings / "Project Analyzer" / "programs.json").unlink()
                with mock.patch.object(programs, "app_path_folders", return_value=[own]) as asked:
                    self.assertEqual(programs.find("pdfcraft"), own / "pdfcraft-cli.exe", "Windows' App Paths")
                    self.assertIn("pdfcraft.exe", asked.call_args.args[0], "asked by its window program's name")

    def test_pdfcraft_is_listed_under_what_is_true_of_it(self):
        """It was listed under INSTALLED with a + and the word "missing", while MISSING said nothing was."""
        from unittest import mock

        from pdf_crosscheck import programs

        for found, heading in ((None, "MISSING"), (Path("F:/pdfcraft/PdfCraft/pdfcraft-cli.exe"), "INSTALLED")):
            lines: list[str] = []
            with mock.patch.object(programs, "find", return_value=found), \
                    mock.patch.object(install, "is_here", return_value=True):
                install.listing(lines.append)
            under = lines[:lines.index("MISSING")] if heading == "INSTALLED" else lines[lines.index("MISSING"):]
            text = "\n".join(lines)
            self.assertTrue(any("PdfCraft" in line for line in under), (heading, text))
            self.assertNotIn("missing: it comes", text)
            if found is None:
                self.assertNotIn("nothing: every part is installed", text)
                self.assertIn("ArtCraft", text)
            else:
                self.assertIn(str(found), text)
            self.assertTrue(all(len(line) <= 100 for line in lines), text)

    def test_pdfminers_warnings_stay_out_of_a_reading(self):
        """311 lines of "Cannot set non-stroke color" for one textbook looked like errors; its errors still show."""
        import logging

        from pdf_crosscheck import pdfinfo

        pdfinfo.quiet_pdfminer()
        self.assertFalse(logging.getLogger("pdfminer.pdfinterp").isEnabledFor(logging.WARNING))
        self.assertTrue(logging.getLogger("pdfminer.pdfinterp").isEnabledFor(logging.ERROR))

    def test_install_page_has_the_folder_box(self):
        import json

        manifest = json.loads((places_root() / "plugin.json").read_text(encoding="utf-8"))
        page = next(p for p in manifest["pages"] if p["command"] == "install")
        box = next(f for f in page["fields"] if f.get("option") == "--to")
        self.assertEqual(box["kind"], "folder")

    def test_bench_finds_the_readings_of_turned_pages(self):
        """A PDF scanned sideways is read from a copy with its pages turned upright, kept under that copy's key; the
        bench looked under the PDF's own, found no engine's reading, and scored its best engine 0%."""
        import json
        import tempfile

        from pdf_crosscheck import runner

        digest = "ab" * 32
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder)
            self.assertEqual(cli.kept_digest(digest, cache), digest, "no turns kept: the PDF's own key")
            (cache / runner.turns_file(digest).name).write_text(json.dumps({"pages": {"1": 90, "2": 90, "3": 0}}),
                                                                encoding="utf-8")
            self.assertEqual(cli.kept_digest(digest, cache), runner.turned_digest(digest, {1: 90, 2: 90}))
            (cache / runner.turns_file(digest).name).write_text(json.dumps({"pages": {"1": 0}}), encoding="utf-8")
            self.assertEqual(cli.kept_digest(digest, cache), digest, "upright pages: nothing was turned")

    def test_engines_page_reads_as_a_report(self):
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            cli.main(["engines"])
        text = said.getvalue()
        for heading in ("This computer", "Ready", "READ THE TEXT A PDF ALREADY HAS", "READ THE PAGE AS A PICTURE (OCR)",
                        "FIND TABLES", "AI model on"):
            self.assertIn(heading, text)
        self.assertNotIn("PICTURES AND LAYOUT", text, "no engine describes pictures any more: no empty section")
        self.assertTrue(all(len(line) <= 100 for line in text.splitlines()), "it fits the window's results box")


def places_root() -> Path:
    from pdf_crosscheck import places

    return places.ROOT


class UpdatesTest(unittest.TestCase):
    """`install --updates` says which installed engines have a newer version; here the places it asks are stood in
    for, so nothing goes out."""

    def setUp(self):
        import json
        from unittest import mock

        from pdf_crosscheck import updates

        self.updates = updates
        pypi = {"ocrmypdf": ["16.0.0", "17.14.2", "17.15.0", "17.16.0rc1", "18.0.0"],
                "pymupdf": ["1.28.2", "2.0.0"], "pdfplumber": ["0.11.10"]}

        def answer(url):
            name = url.split("/pypi/")[1].split("/")[0]
            if name == "pdfplumber":
                raise OSError("no network")
            return json.dumps({"releases": {v: [{"yanked": False}] for v in pypi[name]}}).encode()

        self.patches = [mock.patch.object(install, "_get", answer),
                        mock.patch.object(updates, "requirements",
                                          lambda path: [("ocrmypdf", ">=16,<18"), ("pymupdf", ">=1.24,<2"),
                                                        ("pdfplumber", ">=0.11,<0.12"), ("camelot-py", ">=1,<2")]),
                        mock.patch.object(updates, "installed_versions",
                                          lambda python, names: {"ocrmypdf": "17.14.2", "pymupdf": "1.28.2",
                                                                 "pdfplumber": "0.11.10"}),
                        mock.patch.object(updates.places, "python_in", lambda folder: Path(__file__))]
        for patch in self.patches:
            patch.start()

    def tearDown(self):
        for patch in self.patches:
            patch.stop()

    def test_newest_allowed_and_newer_past_it(self):
        found = {u.name: u for u in self.updates.python_updates(".venv-engines", "engines.txt")}
        self.assertEqual((found["ocrmypdf"].newest, found["ocrmypdf"].beyond, found["ocrmypdf"].due),
                         ("17.15.0", "18.0.0", True), "no release candidate, nothing past <18 offered")
        self.assertEqual((found["pymupdf"].due, found["pymupdf"].beyond), (False, "2.0.0"))
        self.assertIn("couldn't be asked", found["pdfplumber"].problem)
        self.assertFalse(found["camelot-py"].due)

    def test_report_says_nothing_was_installed(self):
        from unittest import mock

        lines = []
        with mock.patch.object(self.updates, "program_updates", list):
            due = self.updates.report(lines.append)
        text = "\n".join(lines)
        self.assertEqual(due, 2, "ocrmypdf, once in each of the engines' two Pythons (stood in for here)")
        self.assertIn("^ ocrmypdf 17.14.2 -> 17.15.0", text)
        self.assertIn("(18.0.0 is out, past what the plug-in allows yet)", text)
        self.assertIn("x camelot-py: not installed", text)
        self.assertIn("Nothing was installed", text)
        self.assertTrue(all(len(line) <= 100 for line in lines), "fits the window's results box")


if __name__ == "__main__":
    unittest.main()
