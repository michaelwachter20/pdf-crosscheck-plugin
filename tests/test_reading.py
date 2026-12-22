"""Whole readings of the made-up PDFs (makepdf.py), through the command line, with every engine on this computer.

What must always hold:
- a born-digital PDF comes out word for word, with its headings, table and picture, and no disagreement;
- on a scan, every important word in the output that isn't the right answer is marked (never a wrong number quietly);
- the PDF and its folder are left exactly as they were, and the output can't go into that folder;
- an engine's memory cap holds.
Engines that aren't installed are skipped by the reading itself; a test that needs OCR is skipped without one.
"""

import setup_path  # noqa: F401 - the package in src/, without installing
import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import makepdf
from pdf_crosscheck import cli, tokens
from pdf_crosscheck.engines import ENGINES
from pdf_crosscheck.limits import MemoryCap


def _digest(folder: Path) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}


class ReadingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.home = Path(tempfile.mkdtemp(prefix="pdf-crosscheck-test-"))
        os.environ["PDF_CROSSCHECK_CACHE"] = str(cls.home / "cache")
        cls.source = cls.home / "job"
        cls.source.mkdir()
        cls.pdf, cls.truth, cls.picture_truth = makepdf.elm_street(cls.source / "elm-street.pdf")
        cls.scan = makepdf.scanned(cls.pdf, cls.source / "elm-street-scan.pdf")
        cls.before = _digest(cls.source)
        cls.out = cls.home / "out"
        cls.ocr = ENGINES["tesseract"].available()[0] or ENGINES["pdfcraft-ocr"].available()[0]

    @classmethod
    def tearDownClass(cls):
        import shutil

        shutil.rmtree(cls.home, ignore_errors=True)

    def read(self, pdf: Path, *extra: str) -> tuple[int, str]:
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            code = cli.main(["read", str(pdf), "--out", str(self.out), *extra])
        return code, said.getvalue()

    def test_a_sideways_scan_read_again_uses_what_was_kept(self):
        """A PDF with a page turned upright was kept under its turned copy's SHA-256, which changes every time (PDFium
        writes a new random file ID): read again, or after a stop, it read everything anew. The key is the original
        and the turns now."""
        if not ENGINES["tesseract"].available()[0]:
            self.skipTest("no Tesseract on this computer")
        import pypdfium2 as pdfium

        side = self.home / "sideways-again"
        side.mkdir(exist_ok=True)
        doc = pdfium.PdfDocument(str(self.scan))
        try:
            pages = [p.render(scale=200 / 72, grayscale=True).to_pil().rotate(90, expand=True) for p in doc]
        finally:
            doc.close()
        pdf = side / "sideways.pdf"
        pages[0].save(pdf, save_all=True, append_images=pages[1:], resolution=200)
        from pdf_crosscheck import places

        cache = places.reading_cache(self.out)      # the test's own (PDF_CROSSCHECK_CACHE)
        code, said = self.read(pdf, "--engines", "tesseract")
        self.assertEqual(code, 0, said)
        self.assertIn("Turned upright", said)
        kept = sorted(p.name for p in cache.iterdir())
        from unittest import mock

        from pdf_crosscheck import pdfinfo

        asked = []
        looked = pdfinfo.orientation
        with mock.patch.object(pdfinfo, "orientation", lambda pdf, number: asked.append(number) or looked(pdf, number)):
            code, said = self.read(pdf, "--engines", "tesseract")
        self.assertEqual(code, 0, said)
        self.assertEqual(sorted(p.name for p in cache.iterdir()), kept, "nothing new kept: the first reading was used")
        self.assertEqual(asked, [], "which way up each page is was kept too: Tesseract isn't asked again")
        self.assertIn("Turned upright", said, "and the kept answer still turns it")

    def test_pictures_drawn_side_by_side(self):
        """The pages' pictures for OCR are drawn by several processes at once, each a share of the pages."""
        import shutil

        from pdf_crosscheck import pdfinfo, runner

        work = self.home / "drawing"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        copy = work / "source.pdf"
        shutil.copyfile(self.scan, copy)
        wanted = list(range(1, pdfinfo.page_count(copy) + 1))
        pdfinfo.save(pdfinfo.classify(copy, wanted), work / "pages.json")
        runner.draw_pages(copy, work, wanted, processes=len(wanted))
        self.assertEqual(runner.drawn(work, wanted), len(wanted))
        for number in wanted:
            self.assertTrue(runner.picture_path(work, number).read_bytes().startswith(b"\x89PNG"))

    def test_the_window_is_told_each_step(self):
        """Project Analyzer's bar shows the `status:` lines (progress.py): every step of a reading says itself."""
        from unittest import mock

        with mock.patch.object(cli.STATUS, "every", 0):
            code, said = self.read(self.pdf, "--engines", "pdfplumber,pypdfium2", "--again")
        self.assertEqual(code, 0, said)
        status = [line for line in said.splitlines() if line.startswith("status: ")]
        for step in ("copying elm-street.pdf", "sorting the pages", "reading:", "comparing the readings",
                     "writing the Markdown"):
            self.assertTrue(any(step in line for line in status), (step, status))
        shares = [int(line.split()[1].rstrip("%")) for line in status if line.split()[1].endswith("%")]
        self.assertEqual(shares, sorted(shares), "the bar only goes forward")

    def test_born_digital_word_for_word(self):
        code, said = self.read(self.pdf)
        self.assertEqual(code, 0, said)
        data = json.loads((self.out / "elm-street.json").read_text(encoding="utf-8"))
        markdown = (self.out / "elm-street.md").read_text(encoding="utf-8")
        self.assertEqual(data["flags"], [], "a clean text layer read by several readers has nothing to disagree on")
        self.assertTrue(markdown.startswith("# Elm Street Drainage Improvements"))
        self.assertIn("## 1. Storm Sewer", markdown)
        self.assertIn("| MH-4 | 13+75 | 107.95 | 100.62 |", markdown, "the ruled table, cell by cell")
        self.assertIn("Figure 1: Manhole MH-3 detail", markdown)
        words = markdown.replace("|", " ").split()
        for page in self.truth:
            for word in page:
                self.assertIn(word, words, f"{word!r} is in the Markdown")
        if self.ocr:
            self.assertIn("Text in it: MH-3 DETAIL", markdown, "the picture's own text, read by OCR")

    def test_page_on_a_larger_sheet(self):
        """A printed book's PDF: the page is the crop box of a larger sheet, a printer's note in the margin. Every
        engine is put in the crop box's frame, so the table still comes out cell by cell and the note is gone."""
        sheet = self.home / "sheet"
        sheet.mkdir(exist_ok=True)
        pdf, truth, _picture = makepdf.elm_street(sheet / "elm-street-sheet.pdf", margin=40)
        code, said = self.read(pdf)
        self.assertEqual(code, 0, said)
        markdown = (self.out / "elm-street-sheet.md").read_text(encoding="utf-8")
        self.assertNotIn("ELM_STREET_SPEC", markdown, "the printer's note outside the page isn't read")
        self.assertIn("| MH-4 | 13+75 | 107.95 | 100.62 |", markdown)
        data = json.loads((self.out / "elm-street-sheet.json").read_text(encoding="utf-8"))
        self.assertEqual(data["flags"], [], "every engine agrees once they share one frame")

    def test_scan_never_a_wrong_important_word_quietly(self):
        if not self.ocr:
            self.skipTest("no OCR engine on this computer")
        code, said = self.read(self.scan)
        self.assertEqual(code, 0, said)
        data = json.loads((self.out / "elm-street-scan.json").read_text(encoding="utf-8"))
        right = {tokens.normalize(w).strip(".,") for page in self.truth for w in page}
        right |= {tokens.normalize(w) for w in self.picture_truth}
        quiet = []
        for page in data["pages"]:
            for element in page["elements"]:
                found = element["tokens"] + element["caption"] + [t for row in element["rows"] for c in row for t in c]
                for token in found:
                    plain = tokens.normalize(token["text"]).strip(".,")
                    if plain and tokens.important(plain) and plain not in right and not token["flag"]:
                        quiet.append(token["text"])
        self.assertEqual(quiet, [], "every important word that isn't the right answer carries a mark")
        review = (self.out / "elm-street-scan.review.md").read_text(encoding="utf-8")
        self.assertIn("## Disagreements", review)
        if ENGINES["img2table"].available()[0]:
            tables = [e for e in data["pages"][0]["elements"] if e["kind"] == "table"]
            self.assertTrue(tables and len(tables[0]["rows"]) == 4, "the scanned table comes out as a table")
            row = [" ".join(t["text"] for t in cell) for cell in tables[0]["rows"][2]]
            self.assertEqual(row, ["MH-4", "13+75", "107.95", "100.62"], "its cells, word by word")

    def test_source_untouched_and_output_kept_out_of_its_folder(self):
        self.read(self.pdf)
        code, said = self.read(self.pdf, "--pages", "1")
        self.assertEqual(code, 0, said)
        said = io.StringIO()
        elsewhere = self.home / "another job"
        elsewhere.mkdir(exist_ok=True)
        other = elsewhere / "Spec.pdf"
        other.write_bytes(self.pdf.read_bytes())
        with contextlib.redirect_stdout(said), \
                mock.patch.object(cli, "_read_one", side_effect=AssertionError("nothing may be read")):
            self.assertEqual(cli.main(["read", str(other), str(self.pdf), "--out", str(self.source / "md")]), 1,
                             "a later PDF's own folder is refused before the first is read")
            self.assertEqual(cli.main(["read", str(self.pdf), "--out", str(self.source / "md")]), 1)
        self.assertIn("Choose another folder", said.getvalue())
        self.assertEqual(_digest(self.source), self.before, "the PDFs' folder holds exactly what it held")

    def test_pages_says_each_pages_kind(self):
        """`pages`, for a program choosing what to read: one JSON line per PDF, an error line for one it can't open,
        the files left as they were."""
        said = io.StringIO()
        missing = self.home / "no-such.pdf"
        with contextlib.redirect_stdout(said):
            code = cli.main(["pages", str(self.pdf), str(self.scan), str(missing)])
        self.assertEqual(code, 0)
        lines = [json.loads(line) for line in said.getvalue().splitlines()]
        self.assertEqual([line["file"] for line in lines], [str(self.pdf), str(self.scan), str(missing)])
        self.assertTrue(all(p["kind"] in ("text", "mixed") for p in lines[0]["pages"]), lines[0])
        self.assertTrue(lines[1]["pages"] and all(p["kind"] == "scan" and not p["ocr_layer"]
                                                  for p in lines[1]["pages"]), lines[1])
        self.assertIn("error", lines[2])
        self.assertEqual(_digest(self.source), self.before)

    def test_sideways_scan_turned_upright(self):
        """A page scanned turned a quarter: Tesseract's orientation detection says how far, and the working copy's page
        is turned so it reads upright (portrait again)."""
        if not ENGINES["tesseract"].available()[0]:
            self.skipTest("no Tesseract on this computer")
        import shutil

        import pypdfium2 as pdfium
        from pdf_crosscheck import pdfinfo

        side = self.home / "sideways"
        side.mkdir(exist_ok=True)
        doc = pdfium.PdfDocument(str(self.scan))
        try:
            pages = [p.render(scale=200 / 72, grayscale=True).to_pil().rotate(90, expand=True) for p in doc]
        finally:
            doc.close()
        pdf = side / "sideways.pdf"
        pages[0].save(pdf, save_all=True, append_images=pages[1:], resolution=200)
        copy = side / "copy.pdf"
        shutil.copyfile(pdf, copy)
        info = pdfinfo.classify(copy, [1])[0]
        self.assertGreater(info.width, info.height, "scanned sideways, the page is landscape")
        turn = pdfinfo.orientation(copy, 1)
        self.assertEqual(turn, 90, "Tesseract says it must turn a quarter clockwise")
        # Without pypdf, as in the plug-in's own Python, which runs the reading in Project Analyzer's window (only the
        # engines' Python has it): the window's reading of a PDF with a sideways scan stopped on it.
        from unittest import mock

        with mock.patch.dict(sys.modules, {"pypdf": None}):
            pdfinfo.turn_pages(copy, {1: turn})
        info = pdfinfo.classify(copy, [1])[0]
        self.assertLess(info.width, info.height, "turned, it's a portrait page again")
        self.assertEqual(pdfinfo.orientation(copy, 1), 0, "and upright")

    def test_unsure_orientation_read_both_ways(self):
        """Page 71 of a scanned book, a sideways table of small serif print: Tesseract's orientation detection said
        turn it, but only 0.66 sure (2 is needed), so it stayed sideways and every engine read gibberish. Read both
        ways, Tesseract is sure of 42 words turned and none upright: it's turned. A blank page it says turn about
        reads as nothing both ways, and stays."""
        from types import SimpleNamespace
        from unittest import mock

        from pdf_crosscheck import pdfinfo, programs

        unsure = SimpleNamespace(stdout="Rotate: 90\nOrientation confidence: 0.66\n", stderr="")
        for clear, expected in (({0: 0, 90: 42}, 90), ({0: 0, 90: 0}, 0), ({0: 300, 90: 40}, 0)):
            with mock.patch.object(programs, "find", lambda name: Path("tesseract.exe")), \
                    mock.patch("subprocess.run", return_value=unsure), \
                    mock.patch.object(pdfinfo, "clear_words", lambda exe, picture, degrees: clear[degrees]):
                self.assertEqual(pdfinfo.orientation(self.scan, 1), expected, clear)

    def test_faded_scan_cleaned_before_reading(self):
        """A faded photocopy (its ink a light grey) is made black on white before any engine sees it, and marked so
        (OCRmyPDF, which reads the PDF itself, then sits it out); a scan whose ink is black is left as scanned."""
        import shutil

        import pypdfium2 as pdfium
        from PIL import Image
        from pdf_crosscheck import pdfinfo
        from pdf_crosscheck.engines import render

        home = self.home / "faded"
        home.mkdir(exist_ok=True)
        doc = pdfium.PdfDocument(str(self.scan))
        try:
            pages = [p.render(scale=200 / 72, grayscale=True).to_pil().convert("L") for p in doc]
        finally:
            doc.close()
        faded = [page.point(lambda v: 255 - int((255 - v) * 0.28)) for page in pages]   # black ink -> grey 184
        pdf = home / "faded.pdf"
        faded[0].save(pdf, save_all=True, append_images=faded[1:], resolution=200)
        for source, expect in ((pdf, True), (self.scan, False)):
            work = home / f"work-{source.stem}"
            work.mkdir()
            copy = work / "copy.pdf"
            shutil.copyfile(source, copy)
            pdfinfo.save(pdfinfo.classify(copy, [1]), work / "pages.json")
            with Image.open(render.page_image(copy, 1, work)) as picture:
                ink = render.darkest(picture)
            self.assertEqual(render.cleaned(work, 1), expect, source.name)
            self.assertLess(ink, 100, f"{source.name}: its ink is dark for the engines")

    def test_bench_with_chosen_engines(self):
        """`bench --engines` reads with those engines only: how RapidOCR medium, never in a reading unless named, is
        scored."""
        folder = self.home / "bench"
        folder.mkdir(exist_ok=True)
        (folder / "elm.pdf").write_bytes(self.pdf.read_bytes())
        (folder / "elm.truth.txt").write_text("\n".join(" ".join(page) for page in self.truth), encoding="utf-8")
        out = self.home / "bench-out"
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            code = cli.main(["bench", str(folder), "--out", str(out), "--engines", "pdfplumber,pypdfium2"])
        self.assertEqual(code, 0, said.getvalue())
        data = json.loads((out / "elm.json").read_text(encoding="utf-8"))
        self.assertEqual(set(data["engines"]), {"pdfplumber", "pypdfium2"})

    def test_cache_reads_once(self):
        self.read(self.pdf, "--engines", "pdfplumber,pypdfium2")
        cached = sorted(Path(os.environ["PDF_CROSSCHECK_CACHE"]).glob("*pdfplumber*"))
        self.assertTrue(cached, "a complete reading is kept")
        stamp = cached[0].stat().st_mtime_ns
        self.read(self.pdf, "--engines", "pdfplumber,pypdfium2")
        self.assertEqual(cached[0].stat().st_mtime_ns, stamp, "read again from the cache, not by the engine")


class TabulaTextTest(unittest.TestCase):
    """Tabula's cells come back from Java whole, whatever is in them: a soft hyphen or a degree sign once came back
    in the Windows code page and lost the page's tables to a UnicodeDecodeError."""

    @unittest.skipUnless(ENGINES["tabula"].available()[0], "Tabula isn't installed")
    def test_signs_outside_ascii(self):
        from pdf_crosscheck.engines import tables
        from pdf_crosscheck.pdfinfo import PageInfo

        with tempfile.TemporaryDirectory(prefix="pdf-crosscheck-test-") as folder:
            page = makepdf.Page()
            page.table(72, 100, [120, 120], [["Structure", "Bend"], ["MH­3", "90°"], ["CB-21", "45°"]])
            pdf = makepdf.write([page], Path(folder) / "bends.pdf")
            info = PageInfo(1, makepdf.WIDTH, makepdf.HEIGHT, "text", 40, 0.0)
            reading = tables.read_tabula(pdf, [1], Path(folder), [info])[0]
        self.assertEqual([t.texts for t in reading.tables],
                         [[["Structure", "Bend"], ["MH­3", "90°"], ["CB-21", "45°"]]])


class OcrmypdfPagesTest(unittest.TestCase):
    """OCRmyPDF is given a PDF of just the pages it reads: told to OCR a few pages of the whole PDF, it copied every
    other page into its output too, and each process of a long PDF's reading wrote the whole book (one 228-page scan's
    OCRmyPDF reading was stopped for taking too long). Its OCR is stood in for by a copy, so the words that come back
    are the pages' own, each on the page it came from, where it was."""

    def test_reads_a_pdf_of_just_its_pages(self):
        try:
            import ocrmypdf  # noqa: F401
        except ImportError:
            self.skipTest("OCRmyPDF isn't installed")
        import shutil
        from unittest import mock

        import pdfplumber
        from pdf_crosscheck.engines import more_ocr
        from pdf_crosscheck.pdfinfo import PageInfo

        given = []

        def copy(source, out, **options):
            with pdfplumber.open(source) as doc:
                given.append((len(doc.pages), options.get("pages")))
            shutil.copy(source, out)

        with tempfile.TemporaryDirectory(prefix="pdf-crosscheck-test-") as folder:
            pages = []
            for n, word in enumerate(["Culvert", "Headwall", "Riprap", "Swale"], start=1):
                page = makepdf.Page(margin=36.0 if n == 4 else 0.0)
                page.text(72, 100 + 20 * n, f"{word} {n}")
                pages.append(page)
            pdf = makepdf.write(pages, Path(folder) / "four.pdf")
            infos = [PageInfo(n, makepdf.WIDTH, makepdf.HEIGHT, "scan", 0, 0.0) for n in range(1, 5)]
            with mock.patch("ocrmypdf.ocr", copy):
                readings = more_ocr.read_ocrmypdf(pdf, [2, 4], Path(folder), infos)
            from pdf_crosscheck.engines import textlayer
            where = {r.page: [(w.text, w.box[1]) for w in r.words]
                     for r in textlayer.read_pypdfium2(pdf, [2, 4], Path(folder), infos)}
        self.assertEqual(given, [(2, None)], "a PDF of the 2 pages, all of it OCR'd")
        self.assertEqual([r.page for r in readings], [2, 4])
        self.assertEqual({r.page: [(w.text, w.box[1]) for w in r.words] for r in readings}, where)
        self.assertEqual([text for text, _top in where[4]], ["Swale", "4"], "on a larger sheet too")

    def test_letters_spaced_wide_stay_words(self):
        """OCRmyPDF sets a word's letters further apart than pdfplumber joins (its words were read back with it): on a
        two-page book scan, "a point is set at the exact" came out "p o i n t i s s e t a t t h e e x a c t". Here a
        line is written with 4 points between its letters, as OCRmyPDF's text layer is, and its OCR is a copy."""
        try:
            import ocrmypdf  # noqa: F401
        except ImportError:
            self.skipTest("OCRmyPDF isn't installed")
        import shutil
        from unittest import mock

        import pdfplumber
        from pdf_crosscheck.engines import more_ocr
        from pdf_crosscheck.pdfinfo import PageInfo

        line = "a point is set at the exact mid-point"
        with tempfile.TemporaryDirectory(prefix="pdf-crosscheck-test-") as folder:
            page = makepdf.Page()
            page.ops.append(b"BT /F1 11.00 Tf 4.00 Tc 72.00 600.00 Td (" + line.encode() + b") Tj ET")
            pdf = makepdf.write([page], Path(folder) / "spaced.pdf")
            with pdfplumber.open(str(pdf)) as doc:
                apart = [w["text"] for w in doc.pages[0].extract_words()]
            infos = [PageInfo(1, makepdf.WIDTH, makepdf.HEIGHT, "scan", 0, 0.0)]
            with mock.patch("ocrmypdf.ocr", lambda source, out, **options: shutil.copy(source, out)):
                readings = more_ocr.read_ocrmypdf(pdf, [1], Path(folder), infos)
        self.assertGreater(len(apart), len(line.split()), "pdfplumber splits this line's words into letters")
        self.assertEqual([w.text for w in readings[0].words], line.split())


class TabulaFailedPageTest(unittest.TestCase):
    """A page Tabula's Java fails on is noted as one it can't read, and the other pages are still read: on a handbook
    with a rotated table, one page lost Tabula's reading of all 23. Tabula is stood in for, so no Java is needed."""

    def test_the_other_pages_are_still_read(self):
        try:
            import tabula  # noqa: F401
        except ImportError:
            self.skipTest("tabula-py isn't installed")
        import subprocess
        from unittest import mock

        from pdf_crosscheck.engines import tables
        from pdf_crosscheck.model import LASTING
        from pdf_crosscheck.pdfinfo import PageInfo

        def stand_in(path, pages, **options):
            if pages == 2:
                raise subprocess.CalledProcessError(1, ["java"], stderr=b'Exception in thread "main" '
                                                    b"java.lang.IllegalArgumentException: lines must be orthogonal\n")
            return [{"left": 72, "top": 100, "width": 200, "height": 40,
                     "data": [[{"left": 72, "top": 100, "width": 100, "height": 40, "text": f"MH-{pages}"},
                               {"left": 172, "top": 100, "width": 100, "height": 40, "text": "107.95"}]]}]

        infos = [PageInfo(n, 612, 792, "text", 0, 0.0) for n in (1, 2, 3)]
        with mock.patch("tabula.read_pdf", stand_in), mock.patch.object(tables, "_java_on_path", lambda: True):
            readings = tables.read_tabula(Path("any.pdf"), [1, 2, 3], Path("."), infos)
        self.assertEqual([len(r.tables) for r in readings], [1, 0, 1])
        self.assertEqual(readings[0].tables[0].texts, [["MH-1", "107.95"]])
        self.assertEqual(readings[1].note, LASTING + "java.lang.IllegalArgumentException: lines must be orthogonal")
        self.assertEqual([r.note for r in (readings[0], readings[2])], ["", ""])


class LiteparseLongPdfTest(unittest.TestCase):
    """LiteParse reads past the 1000th page: it stops there unless told how many, and a 5,425-page book came back with
    four fifths of its pages empty."""

    def test_reads_the_pages_past_the_thousandth(self):
        from pdf_crosscheck.engines import node_engines
        from pdf_crosscheck.pdfinfo import PageInfo

        if not node_engines.available_liteparse()[0]:
            self.skipTest("LiteParse isn't installed")
        count = 1003
        with tempfile.TemporaryDirectory(prefix="pdf-crosscheck-test-") as folder:
            pages = []
            for n in range(1, count + 1):
                page = makepdf.Page()
                page.text(72, 100, f"Easement {n}")
                pages.append(page)
            pdf = makepdf.write(pages, Path(folder) / "long.pdf")
            infos = [PageInfo(n, makepdf.WIDTH, makepdf.HEIGHT, "text", 0, 0.0) for n in range(1, count + 1)]
            readings = node_engines.read_liteparse(pdf, list(range(1, count + 1)), Path(folder), infos)
        self.assertEqual(len(readings), count)
        self.assertEqual([w.text for w in readings[-1].words], ["Easement", str(count)])
        self.assertEqual(sum(1 for r in readings if not r.words), 0, "no page left empty")


class LimitsTest(unittest.TestCase):
    def test_memory_cap_holds(self):
        grab = "x = bytearray(600 * 1024 * 1024); print('got it')"
        with MemoryCap(0.25) as cap:
            process = subprocess.Popen([sys.executable, "-c", grab], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            cap.add(process)
            out, _err = process.communicate(timeout=60)
        self.assertNotEqual(process.returncode, 0)
        self.assertNotIn(b"got it", out, "600 MB in a 0.25 GB cap is refused")


if __name__ == "__main__":
    unittest.main()
