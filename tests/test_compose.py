"""Putting a page together, on made-up readings: the crop box's frame, words split at line ends, signs set apart,
the OCR check on a text page, and the scoring's own reading of a Markdown file."""

import tempfile
import unittest
from pathlib import Path

import setup_path  # noqa: F401 - the package in src/, without installing
from pdf_crosscheck import bench, compose
from pdf_crosscheck.align import Voter, vote
from pdf_crosscheck.compose import Element, Token
from pdf_crosscheck.model import LASTING, EngineResult, PageReading, TableGrid, Word
from pdf_crosscheck.pdfinfo import PageInfo


class FrameTest(unittest.TestCase):
    def test_sheet_engines_move_into_the_crop_box(self):
        info = PageInfo(1, 531, 657, "text", 500, 0.0, crop=(39.0, 39.0))
        reading = PageReading(1, 609, 735, [Word("spikes", (90, 99, 116, 109)),
                                            Word("Elm-St.indd", (49, 726, 141, 732))],
                              [TableGrid((139, 139, 239, 239), [[(139, 139, 239, 239)]])])
        moved = compose.to_crop_frame(EngineResult("pdfplumber", "1", [reading]), [info])
        page = moved.pages[0]
        self.assertEqual([w.text for w in page.words], ["spikes"], "a printer's note outside the crop box goes")
        self.assertEqual(page.words[0].box, (51, 60, 77, 70))
        self.assertEqual(page.tables[0].box, (100, 100, 200, 200))
        self.assertEqual((page.width, page.height), (531, 657))

    def test_crop_engines_stay_where_they_are(self):
        info = PageInfo(1, 531, 657, "text", 500, 0.0, crop=(39.0, 39.0))
        reading = PageReading(1, 531, 657, [Word("spikes", (51, 60, 77, 70))])
        moved = compose.to_crop_frame(EngineResult("pymupdf", "1", [reading]), [info])
        self.assertEqual(moved.pages[0].words[0].box, (51, 60, 77, 70))


def sheet(path, media, crop, turn):
    """A PDF of one page saying MH-3, its MediaBox, crop box and /Rotate as given, drawn at (300, 500)."""
    stream = b"BT /F1 20 Tf 300 500 Td (MH-3) Tj ET"
    boxes = "/MediaBox[%g %g %g %g]" % media + ("/CropBox[%g %g %g %g]" % crop if crop else "")
    objects = [b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
               (f"<</Type/Page/Parent 2 0 R{boxes}/Rotate {turn}/Contents 4 0 R"
                "/Resources<</Font<</F1 5 0 R>>>>>>").encode(),
               b"<</Length %d>> stream\n%s\nendstream" % (len(stream), stream),
               b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica/Encoding/WinAnsiEncoding>>"]
    out, starts = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        starts.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    table = b"".join(b"%010d 00000 n \n" % at for at in starts)
    path.write_bytes(out + b"xref\n0 6\n0000000000 65535 f \n" + table
                     + b"trailer <</Size 6/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF\n" % len(out))


class TurnedSheetTest(unittest.TestCase):
    def test_words_lie_where_they_are_seen(self):
        """On a page turned by /Rotate, on a sheet that doesn't start at 0, 0, with an off-centre crop box: every
        reader's word is where its ink is in the page's picture (PDFium's and MuPDF's weren't, nor anyone's under an
        off-centre crop box)."""
        import pypdfium2 as pdfium

        from pdf_crosscheck import pdfinfo
        from pdf_crosscheck.engines import more_text, textlayer

        readers = {"pdfplumber": textlayer.read_pdfplumber, "pypdfium2": textlayer.read_pypdfium2}
        try:
            import pymupdf  # noqa: F401 - only in the engines' own Python
            readers["pymupdf"] = more_text.read_pymupdf
        except ImportError:
            pass
        plain, moved = (0, 0, 612, 792), (100, 50, 712, 842)
        with tempfile.TemporaryDirectory() as folder:
            for media, crop in ((plain, None), (moved, None), (plain, (50, 100, 560, 700)), (moved, (150, 120, 650, 800))):
                for turn in (0, 90, 180, 270):
                    pdf = Path(folder) / f"{media[0]}-{bool(crop)}-{turn}.pdf"
                    sheet(pdf, media, crop, turn)
                    infos = pdfinfo.classify(pdf)
                    doc = pdfium.PdfDocument(str(pdf))
                    page = doc[0]
                    self.assertEqual((infos[0].width, infos[0].height), page.get_size())
                    ink = page.render(scale=2, grayscale=True).to_pil().point(lambda grey: 255 * (grey < 128)).getbbox()
                    page.close()
                    doc.close()
                    for name, read in readers.items():
                        result = EngineResult(name, "1", read(pdf, [1], Path(folder), infos))
                        words = compose.to_crop_frame(result, infos).pages[0].words
                        box = [f(w.box[i] for w in words) for i, f in enumerate((min, min, max, max))]
                        for side in (0, 1):
                            self.assertAlmostEqual((box[side] + box[side + 2]) / 2, (ink[side] + ink[side + 2]) / 4,
                                                   delta=8, msg=f"{name} {media} {crop} {turn}")


class CutReadingTest(unittest.TestCase):
    def test_a_reading_that_stops_part_way_is_said(self):
        """The AI model's answer reached its limit: its words vote, and the page says the rest is missing from it."""
        info = PageInfo(1, 612, 792, "scan", 0, 0.0)
        note = LASTING + "its answer reached its limit"
        document = compose.compose({"paddleocr-vl": EngineResult("paddleocr-vl", "1", [
            PageReading(1, 612, 792, [Word("Slope")], note=note)])}, [info], "", "Spec.pdf")
        self.assertTrue(any("reached its limit" in n and LASTING not in n for n in document.pages[0].notes),
                        document.pages[0].notes)


class LineEndTest(unittest.TestCase):
    def text(self, tokens):
        return [t.text for t in tokens]

    def test_paragraphs_broken_mid_word_are_joined(self):
        first = Element("paragraph", 10, [Token("putting"), Token("and"), Token("hold-")])
        second = Element("paragraph", 30, [Token("ing"), Token("goods")])
        joined = compose.join_broken_paragraphs([first, second])
        self.assertEqual(len(joined), 1)
        self.assertEqual(self.text(joined[0].tokens), ["putting", "and", "holding", "goods"])

    def test_a_new_sentence_is_not_joined(self):
        first = Element("paragraph", 10, [Token("Section"), Token("4.2")])
        second = Element("paragraph", 30, [Token("the"), Token("next")])
        self.assertEqual(len(compose.join_broken_paragraphs([first, second])), 2)

    def test_compounds_keep_their_hyphen(self):
        tokens = [Token("research-")]
        compose.join_hyphen(tokens, [Token("and-development")])
        self.assertEqual(self.text(tokens), ["research-and-development"])

    def test_signs_go_back_on_their_word(self):
        self.assertEqual(self.text(compose.attach_signs([Token("90"), Token("°,"), Token("and")])), ["90°,", "and"])


class OcrCheckTest(unittest.TestCase):
    def test_every_ocr_engine_against_the_text_layer_marks_it(self):
        layer = "T = n1n - 12"
        picture = "T = n(n - 1)"
        segs = vote(Voter("pdfplumber", "pdfminer", 1.0, layer.split()),
                    [Voter("pymupdf", "mupdf", 1.0, layer.split()), Voter("poppler", "xpdf", 1.0, layer.split()),
                     Voter("tesseract", "tesseract", 0.3, picture.split(), ocr=True),
                     Voter("windows-ocr", "windows", 0.3, picture.split(), ocr=True),
                     Voter("onnxtr", "doctr", 0.3, picture.split(), ocr=True)])
        self.assertTrue(any(s.flagged for s in segs), "a font that maps ( to 1 is marked, not trusted")
        self.assertEqual(" ".join(w for s in segs for w in s.chosen), layer, "the text layer still wins the vote")

    def test_ocr_that_disagrees_among_itself_marks_nothing(self):
        layer = "Class III pipe"
        segs = vote(Voter("pdfplumber", "pdfminer", 1.0, layer.split()),
                    [Voter("pymupdf", "mupdf", 1.0, layer.split()),
                     Voter("tesseract", "tesseract", 0.3, "Class Ill pipe".split(), ocr=True),
                     Voter("windows-ocr", "windows", 0.3, "Class 111 pipe".split(), ocr=True),
                     Voter("onnxtr", "doctr", 0.3, "Class II pipe".split(), ocr=True)])
        self.assertFalse(any(s.flagged for s in segs))


class BrokenFontTest(unittest.TestCase):
    """A textbook's math font stores "(" as "1": across its pages the picture keeps contradicting that font, so it's
    distrusted and the OCR readings decide its words, while the body font's stand."""

    def setUp(self):
        info = PageInfo(1, 600, 800, "text", 500, 0.0)
        body = [("azimuth", (100 + 60 * (i % 5), 100 + 12 * (i // 5), 150 + 60 * (i % 5), 110 + 12 * (i // 5)),
                 ("Times",)) for i in range(40)]
        broken = [("1317°17'00\"2", (100, 300 + 20 * i, 180, 310 + 20 * i), ("Times", "MathPi")) for i in range(4)]
        layer = [Word(t, box, fonts=fonts) for t, box, fonts in body + broken]
        seen = [Word(t if (t, b, f) in body else "(317°17'00\")", b) for t, b, f in body + broken]
        self.infos = [info]
        self.results = {"pdfplumber": EngineResult("pdfplumber", "1", [PageReading(1, 600, 800, layer)]),
                        "pymupdf": EngineResult("pymupdf", "1", [PageReading(1, 600, 800,
                                                [Word(w.text, w.box) for w in layer])])}
        for engine in ("tesseract", "windows-ocr", "onnxtr"):
            self.results[engine] = EngineResult(engine, "1", [PageReading(1, 600, 800,
                                                [Word(w.text, w.box) for w in seen])])

    def test_the_broken_font_is_distrusted_and_marked(self):
        checks = compose.font_checks(self.results, self.infos)
        self.assertEqual(compose.distrusted_fonts(checks), ["MathPi"])
        self.assertEqual(checks["Times"][:2], (44, 4), "the body font's own words all agreed")
        compose.mark_distrusted(self.results, self.infos, ["MathPi"])
        marked = [w.text for r in ("pdfplumber", "pymupdf") for w in self.results[r].pages[0].words
                  if w.text.startswith(compose.align.DISTRUSTED)]
        self.assertEqual(len(marked), 8, "both text readers' words in that font")

    def test_ocr_decides_a_distrusted_word(self):
        compose.mark_distrusted(self.results, self.infos, ["MathPi"])
        layer = [w.text for w in self.results["pdfplumber"].pages[0].words][40:41]
        picture = ["(317°17'00\")"]
        segs = vote(Voter("pdfplumber", "pdfminer", 1.0, layer),
                    [Voter("pymupdf", "mupdf", 1.0, [w.text for w in self.results["pymupdf"].pages[0].words][40:41]),
                     Voter("tesseract", "tesseract", 0.3, picture, ocr=True),
                     Voter("windows-ocr", "windows", 0.3, picture, ocr=True),
                     Voter("onnxtr", "doctr", 0.3, picture, ocr=True)])
        self.assertEqual([w for s in segs for w in s.chosen], picture)


class PlaceholderTest(unittest.TestCase):
    """Page 177 of a surveying book: an absolute value whose bars have no character in the text layer."""

    def readers(self, picture=("| -0.223 | /827.329",) * 3):
        return (Voter("pdfplumber", "pdfminer", 1.0, "only (cid:29)-0.223(cid:29) 827.329 or".split()),
                [Voter("pypdf", "pypdf", 1.0, "only /H20841 -0.223 /H20841 >827.329 or".split()),
                 Voter("opendataloader", "opendataloader", 1.0, "only -0.223 >827.329 or".split()),
                 *[Voter(e, e, 0.3, f"only {text} or".split(), ocr=True)
                   for e, text in zip(("tesseract", "windows-ocr", "rapidocr"), picture)]])

    def test_ocr_decides_where_the_text_layer_has_no_character(self):
        pivot, others = self.readers()
        segs = vote(pivot, others)
        written = " ".join(w for s in segs for w in s.chosen)
        self.assertNotIn("(cid:", written)
        self.assertNotIn("/H20841", written)
        self.assertEqual(written, "only | -0.223 | /827.329 or", "the OCR readings, which saw the bars, decide")
        place = next(s for s in segs if "-0.223" in s.chosen)
        self.assertEqual(place.readings["pdfplumber"], "(cid:29)-0.223(cid:29) 827.329", "the review shows them all")

    def test_ocr_that_disagrees_there_is_still_marked(self):
        pivot, others = self.readers(("| -0.223 | /827.329", "-0.2231/827.329", "| -0.223 /827.329"))
        segs = vote(pivot, others)
        self.assertNotIn("(cid:", " ".join(w for s in segs for w in s.chosen))
        self.assertTrue(any(s.flagged for s in segs))

    def test_a_long_stretch_voted_again_still_knows_its_ocr(self):
        """Page 328: a stacked equation every reader read differently, so the stretch is voted on again inside."""
        tail = "area = 272,588 ft2 say"
        segs = vote(Voter("pdfplumber", "pdfminer", 1.0, f"is (cid:29)1,044,861 - 499,684(cid:29) {tail} 272,600".split()),
                    [Voter("pypdf", "pypdf", 1.0, f"is /H20841 1,044,861 - 499,684 /H20841 2 {tail} 272,600".split()),
                     Voter("pypdfium2", "pdfium", 1.0, f"is 1,044,861 - 499,684 = {tail} 272,600".split()),
                     Voter("pymupdf", "mupdf", 1.0, f"is 1,044,861 2 - 499,684 {tail} 272,600".split()),
                     *[Voter(e, e, 0.3, f"is |1,044,861 - 499,684| {text} 272,600".split(), ocr=True)
                       for e, text in (("tesseract", "5 5 area = 5 = 272,588 ft~ (say"),
                                       ("windows-ocr", "area = 272,588 ft2 (say"),
                                       ("rapidocr", "area = = 272,588 ft2 (say"))]])
        written = " ".join(w for s in segs for w in s.chosen)
        self.assertIn("|1,044,861 - 499,684|", written, "the bars the OCR engines saw")
        self.assertNotIn("(cid:", written)

    def test_without_ocr_only_the_placeholder_steps_back(self):
        segs = vote(Voter("pdfplumber", "pdfminer", 1.0, "only (cid:29)-0.223(cid:29) or".split()),
                    [Voter("pypdf", "pypdf", 1.0, "only /H20841 -0.223 /H20841 or".split()),
                     Voter("opendataloader", "opendataloader", 1.0, "only -0.223 or".split())])
        self.assertEqual(" ".join(w for s in segs for w in s.chosen), "only -0.223 or")


class TurnedTextTest(unittest.TestCase):
    def test_turned_words_read_apart_and_never_a_caption(self):
        """A note up the margin of a page with a picture: its words leave the lines, read bottom to top, and the
        paragraph they make (which has no box) is never taken for the picture's caption."""
        from pdf_crosscheck.model import Word
        from pdf_crosscheck.pdfinfo import PageInfo

        words = [Word("Figure", (72, 300, 110, 312)), Word("2", (112, 300, 118, 312)),
                 Word("REVIEW", (30, 200, 39, 240)), Word("FOR", (30, 242, 39, 260)), Word("DRAFT", (30, 262, 39, 295))]
        turned = compose.turned_words(words)
        self.assertEqual(sorted(turned), [2, 3, 4])
        self.assertEqual([w.text for w in compose.turned_order([words[i] for i in turned])],
                         ["DRAFT", "FOR", "REVIEW"])
        info = PageInfo(1, 612, 792, "mixed", 100, 0.0, pictures=[(72, 100, 300, 290)])
        aside = compose.Element("paragraph", 793, [compose.Token("DRAFT")], block=10 ** 6)
        caption = compose.Element("paragraph", 300, [compose.Token("Figure"), compose.Token("2")],
                                  box=(72, 300, 118, 312))
        figures = compose._figures(info, [aside, caption], [[]])
        self.assertEqual([t.text for t in figures[0].caption], ["Figure", "2"])


class ShowThroughTest(unittest.TestCase):
    """A blank leaf of a scanned book: the print on its other side shows through, faintly. The book's old hidden OCR
    layer read it as gibberish; every OCR engine read the page and found nothing."""

    def compose(self, **readers):
        info = PageInfo(216, 612, 792, "scan", 0, 0.0, ocr_layer=True)

        def placed(words):
            return [Word(w, (72 + 60 * n, 100, 120 + 60 * n, 110)) for n, w in enumerate(words.split())]

        results = {e: EngineResult(e, "1", [PageReading(216, 612, 792, placed(said))]) for e, said in readers.items()}
        return compose.compose(results, [info], "", "made-up.pdf").pages[0]

    def test_words_only_the_hidden_layer_saw_are_left_out(self):
        page = self.compose(pdfplumber="SA wdiFirwen- oe ons", pymupdf="SA wdiFirwen- oe ons", tesseract="",
                            onnxtr="", rapidocr="")
        self.assertEqual(page.elements, [])
        self.assertEqual(page.notes, [compose.show_through(compose.OWN_TEXT, 4)])
        self.assertNotIn(compose.NO_READING, page.notes, "read, and blank: the reading is complete")

    def test_a_speck_one_ocr_engine_read_doesnt_save_them(self):
        page = self.compose(pdfplumber="SA wdiFirwen- oe ons", **{"pdfcraft-ocr": "F"}, tesseract="", onnxtr="",
                            rapidocr="")
        self.assertEqual(page.elements, [])
        self.assertEqual(page.notes, [compose.show_through(compose.OWN_TEXT, 4)])

    def test_one_ocr_engine_alone_is_left_out_too(self):
        page = self.compose(tesseract="", onnxtr="", rapidocr="ve T OG S W MA")
        self.assertEqual(page.elements, [])
        self.assertIn("rapidocr's reading", page.notes[0])

    def test_faint_print_two_sources_saw_stays(self):
        page = self.compose(pdfplumber="silt fence", tesseract="", onnxtr="", rapidocr="silt fence")
        self.assertEqual([t.text for e in page.elements for t in e.tokens], ["silt", "fence"])
        self.assertEqual(page.notes, [])


def _placed(words: str, top: float, left: float = 72) -> list[Word]:
    return [Word(w, (left + 60 * n, top, left + 50 + 60 * n, top + 10)) for n, w in enumerate(words.split())]


class TableOnScanTest(unittest.TestCase):
    def test_a_reader_without_positions_doesnt_write_the_table_twice(self):
        """Page 88 of a scanned book: PdfCraft OCR says what it read but not where, so its words can't be split into
        the table's and the rest. They came out as a paragraph of the table's words, unmarked, above the table: next
        to its whole page, the other readers' one word outside the table was too thin a reading to count."""
        info = PageInfo(88, 612, 792, "scan", 0, 0.0)
        rows = ["Regular Excavation CY min. 750 CY per day", "Borrow Excavation CY min. 500 CY per day",
                "Undercut Excavation CY 500 CY per day", "Aggregate Base TN min. 500 TN per day"] * 2
        grid = TableGrid((60, 300, 560, 300 + 20 * len(rows)),
                         [[(60, 300 + 20 * r, 310, 320 + 20 * r), (310, 300 + 20 * r, 560, 320 + 20 * r)]
                          for r in range(len(rows))])
        readers = {e: _placed("(Continued)", 700) + [w for r, row in enumerate(rows) for w in _placed(row, 305 + 20 * r)]
                   for e in ("tesseract", "onnxtr", "rapidocr")}
        readers["pdfcraft-ocr"] = [Word(w) for w in " ".join(rows + ["(Continued)"]).split()]
        results = {e: EngineResult(e, "1", [PageReading(88, 612, 792, words)]) for e, words in readers.items()}
        results["img2table"] = EngineResult("img2table", "1", [PageReading(88, 612, 792, [], [grid])])
        page = compose.compose(results, [info], "", "made-up.pdf").pages[0]
        text = [" ".join(t.text for t in e.tokens) for e in page.elements if e.kind != "table"]
        self.assertEqual(text, ["(Continued)"], "the table's words only in the table")
        self.assertEqual(sum(1 for e in page.elements if e.kind == "table"), 1)


class BorrowedPositionsTest(unittest.TestCase):
    """PaddleOCR-VL says what it read but not where. It sat out of a scanned page with a table (its table words
    couldn't be told from the rest), a third of the made-up bench. Its words are now given the positions the OCR
    readers found for them, so it votes there too, and its weight wins a number the others misread."""

    def setUp(self):
        self.info = PageInfo(2, 612, 792, "scan", 0, 0.0)
        self.rows = ["MH-3 10+00.00 108.42", "MH-4 11+15.50 107.95", "CB-5 12+02.75 107.31"]
        self.grid = TableGrid((60, 300, 560, 360), [[(60, 300 + 20 * r, 220, 320 + 20 * r), (220, 300 + 20 * r, 380,
                                                     320 + 20 * r), (380, 300 + 20 * r, 560, 320 + 20 * r)]
                                                    for r in range(3)])
        # Three readers misread the second row's elevation the same way; PaddleOCR-VL reads it right.
        wrong = [row.replace("107.95", "107.96") for row in self.rows]
        self.readers = {e: _placed("Structure Schedule", 250) + [w for r, row in enumerate(wrong)
                                                                for w in _placed(row, 305 + 20 * r)]
                        for e in ("tesseract", "onnxtr", "rapidocr")}
        self.readers["paddleocr-vl"] = [Word(w, line=1) for w in ("Structure Schedule " + " ".join(self.rows)).split()]

    def test_its_words_get_the_ocr_readers_positions(self):
        readings = {e: PageReading(2, 612, 792, words) for e, words in self.readers.items()}
        lent = compose.borrow_positions(readings, "scan")["paddleocr-vl"].words
        self.assertTrue(all(w.box for w in lent), "every word has a position")
        self.assertEqual(lent[7].text, "107.95")
        self.assertEqual(lent[7].box, self.readers["rapidocr"][7].box, "the misread word's place: the same box")
        self.assertIs(compose.borrow_positions(readings, "text"), readings, "only on a scan")

    def test_a_paragraph_only_it_read_stays_on_the_page(self):
        """Words no other reader saw (a paragraph at the bottom of a phone photo) wrap onto lines within the others'
        text, as a paragraph: laid out in one line they ran off the page and were lost."""
        giver = _placed("Erosion control goes in first", 400)
        mine = "Erosion control goes in first and stays until the grass has taken over every disturbed slope " * 3
        lent = compose.lent_boxes([Word(w) for w in mine.split()], giver)
        left, right = min(w.box[0] for w in giver), max(w.box[2] for w in giver)
        self.assertTrue(all(left - 0.01 <= b[0] and b[2] <= right + 0.01 for b in lent), "inside the text's width")
        self.assertGreater(len({b[1] for b in lent}), 3, "on several lines")

    def test_it_votes_on_the_table_and_its_weight_wins(self):
        results = {e: EngineResult(e, "1", [PageReading(2, 612, 792, words)]) for e, words in self.readers.items()}
        results["img2table"] = EngineResult("img2table", "1", [PageReading(2, 612, 792, [], [self.grid])])
        page = compose.compose(results, [self.info], "", "made-up.pdf").pages[0]
        self.assertTrue(any("paddleocr-vl" in names for region, names in page.voters.items() if region.startswith("table")),
                        page.voters)
        table = next(e for e in page.elements if e.kind == "table")
        cells = " | ".join(" ".join(t.text for t in cell) for row in table.rows for cell in row)
        self.assertIn("107.95", cells, "its weight (3) outvotes two families agreeing on a misread number")
        self.assertNotIn("107.96", cells)


class RunningHeadTest(unittest.TestCase):
    """A scanned book's running heads: the chapter's name and the printed page number, 20 pages less than the PDF's."""

    def book(self, heads: dict[int, str], body: str = "of its original volume.") -> list:
        infos = [PageInfo(n, 612, 792, "scan", 0, 0.0) for n in heads]

        def reading(engine: str) -> EngineResult:
            return EngineResult(engine, "1", [PageReading(n, 612, 792, _placed(head, 20, 300) + _placed(body, 120))
                                              for n, head in heads.items()])

        results = {e: reading(e) for e in ("tesseract", "onnxtr", "rapidocr")}
        return compose.compose(results, infos, "", "made-up.pdf").pages

    def written(self, page) -> str:
        return " ".join(t.text for e in page.elements for t in e.tokens)

    def test_heads_and_page_numbers_leave_the_text(self):
        pages = self.book({127: "CONSTRUCTION TECHNIQUES 107", 128: "108", 129: "CONSTRUCTION TECHNIQUES 109"})
        self.assertEqual([self.written(p) for p in pages], ["of its original volume."] * 3,
                         "not \"up to 50% 108 of its original volume\"")

    def test_a_number_that_doesnt_follow_the_pages_stays(self):
        pages = self.book({127: "CONSTRUCTION TECHNIQUES 107", 128: "108", 129: "CONSTRUCTION TECHNIQUES 109",
                           130: "Table 4"})
        self.assertEqual(self.written(pages[-1]), "Table 4 of its original volume.")

    def test_too_few_pages_to_tell_change_nothing(self):
        pages = self.book({127: "CONSTRUCTION TECHNIQUES 107", 128: "108"})
        self.assertEqual(self.written(pages[1]), "108 of its original volume.")


class SameEveryTimeTest(unittest.TestCase):
    def test_reading_doesnt_depend_on_which_engine_finished_first(self):
        """Two readers spell a word two ways that tie on everything (the lead reader read it a third way): the same
        spelling is written whatever order the engines finished in."""
        info = PageInfo(1, 612, 792, "scan", 0, 0.0)

        def reading(engine: str, words: str) -> EngineResult:
            placed = [Word(w, (72 + 60 * n, 100, 120 + 60 * n, 110)) for n, w in enumerate(words.split())]
            return EngineResult(engine, "1", [PageReading(1, 612, 792, placed)])

        results = [reading("tesseract", "compaction 95% (AASHT0 T-180)."),
                   reading("windows-ocr", "compaction 95% (AASHTO T-180)."),
                   reading("onnxtr", "compaction 95% (AASHTOT-180).")]

        def written(order) -> list[str]:
            document = compose.compose({r.engine: r for r in order}, [info], "", "made-up.pdf")
            return [t.text for page in document.pages for e in page.elements for t in e.tokens]

        self.assertEqual(written(results), written(results[::-1]))


class ColumnsTest(unittest.TestCase):
    def test_specks_in_the_gutter_dont_join_columns(self):
        """A faded copy's specks read as a dot and a quote between two columns of text: the columns are still read
        one after the other."""
        words = [Word(w, (x, y, x + 30, y + 10)) for y in range(0, 70, 14) for w, x in (("left", 0), ("side", 34),
                                                                                       ("text", 68), ("more", 102))]
        words += [Word(w, (x, y, x + 30, y + 10)) for y in range(0, 70, 14) for w, x in (("right", 150), ("col", 184),
                                                                                        ("text", 218), ("here", 252))]
        specks = [Word("“", (134, 20, 142, 23)), Word(".", (140, 44, 141, 45))]
        blocks = compose.xy_blocks(words + specks)
        self.assertEqual(len(blocks), 2, blocks)
        self.assertLess(blocks[0][2], 150, "the left column first, by itself")


class BenchTest(unittest.TestCase):
    def test_markdown_words_keep_title_captions_and_picture_text(self):
        md = ("# Title\n\n<!-- read by -->\n\n> 2 places where the readers disagreed are marked\n\n"
              "> **Picture** (2.0\" x 1.0\"): Figure 3 Manhole MH-3\n> Description (written by a model): a drawing\n"
              "> Text in it: MH-3 DETAIL\n\n*The table finders didn't agree on this table's rows and columns [?1].*\n")
        self.assertEqual(bench.markdown_words(md), ["Title", "Figure", "3", "Manhole", "MH-3", "MH-3", "DETAIL"])

    def test_score_counts_unmarked_wrong_important_words(self):
        data = {"pages": [{"elements": [{"kind": "paragraph", "tokens": [
            {"text": "STA", "flag": None}, {"text": "13475", "flag": None}, {"text": "to", "flag": 2}]}]}]}
        got = bench.score("STA 13+75 to", "STA 13475 to", data, {})
        self.assertEqual(got["important_unmarked"], 1)
        self.assertAlmostEqual(got["right"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
