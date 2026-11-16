"""Putting a page together, on made-up readings: the crop box's frame, words split at line ends, signs set apart,
the OCR check on a text page, and the scoring's own reading of a Markdown file."""

import unittest

import setup_path  # noqa: F401 - the package in src/, without installing
from pdf_crosscheck import bench, compose
from pdf_crosscheck.align import Voter, vote
from pdf_crosscheck.compose import Element, Token
from pdf_crosscheck.model import EngineResult, PageReading, TableGrid, Word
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
        figures = compose._figures(info, [aside, caption], [[]], {})
        self.assertEqual([t.text for t in figures[0].caption], ["Figure", "2"])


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
