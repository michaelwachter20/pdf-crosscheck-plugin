"""The vote, on made-up readings: agreement, important words, families, abstaining, spacing, order, insertions."""

import setup_path  # noqa: F401 - the package in src/, without installing
import doctest
import unittest

from pdf_crosscheck import align, compose, frames, machine, model, pdfinfo, runner, tokens
from pdf_crosscheck.align import Voter, vote
from pdf_crosscheck.engines import render, tesseract


def load_tests(loader, tests, ignore):
    for module in (align, compose, frames, machine, model, pdfinfo, runner, tokens, tesseract, render):
        tests.addTests(doctest.DocTestSuite(module))
    return tests


def v(engine, text, family=None, weight=1.0, placed=True):
    return Voter(engine, family or engine, weight, text.split(), placed=placed)


def chosen(segments):
    return " ".join(w for s in segments for w in s.chosen)


class VoteTest(unittest.TestCase):
    def test_unanimous(self):
        segs = vote(v("a", "MH-3 at STA 12+50"), [v("b", "MH-3 at STA 12+50"), v("c", "MH-3 at STA 12+50")])
        self.assertEqual(chosen(segs), "MH-3 at STA 12+50")
        self.assertTrue(all(s.agreement == 1.0 and not s.flagged for s in segs))

    def test_pivot_garbage_outvoted_by_others_who_agree(self):
        # The pivot made garbage of a shaded table row, too long to line up (more than LOST_SPAN words); three other
        # families read it alike, so they vote there instead of sitting it out.
        before, after = "Structure MH-3 MH-4 Station 12+50 13+75", "101.25 100.62 Pipe size"
        right = "Rim elevation (ft) 108.40 107.95 Invert elevation (ft)"
        segs = vote(v("a", f"{before} rlm elevaton nn 40 an hen vie o elevatn {after}"),
                    [v("b", f"{before} {right} {after}"), v("c", f"{before} {right} {after}"),
                     v("d", f"{before} Rim elevaton (ft) 108.40 107.95 Invert elevation (ft) {after}")])
        self.assertEqual(chosen(segs), f"{before} {right} {after}")

    def test_the_documents_own_words_pick_the_spelling(self):
        # Four OCR engines glued "of the"; three read it apart. The document says "of" and "the" everywhere and
        # "ofthe" only here, so the spelling with the space is written (the vote itself is the same either way).
        readings = ["set the invert ofthe pipe"] * 4 + ["set the invert of the pipe"] * 3
        align.VOCABULARY.update({"of": 300, "the": 400, "ofthe": 4, "invert": 30, "pipe": 60, "set": 20})
        try:
            segs = vote(v("a", readings[0]), [v(str(n), r) for n, r in enumerate(readings[1:])])
        finally:
            align.VOCABULARY.clear()
        self.assertEqual(chosen(segs), "set the invert of the pipe")
        self.assertEqual(chosen(vote(v("a", readings[0]), [v(str(n), r) for n, r in enumerate(readings[1:])])),
                         "set the invert ofthe pipe", "without a vocabulary, the most shared spelling")

    def test_a_paragraph_the_pivot_missed_is_never_dropped_unmarked(self):
        """More words than LOST_SPAN that the pivot hasn't got: kept when two of three families read them, marked when
        only one of two or three did (they vanished without a mark), outvoted by three without them."""
        base, tail = "The pipe class is III for all runs shown", "See detail 4 for the trench section"
        more = "Contractor shall verify inverts at MH-3 and MH-4 before ordering 12 inch RCP pipe"
        full, short = f"{base} {more} {tail}", f"{base} {tail}"
        both = vote(v("a", short), [v("b", full), v("c", full)])
        self.assertEqual(chosen(both), full)
        for others in ([v("b", full)], [v("b", full), v("c", short)]):
            segs = vote(v("a", short), others)
            self.assertEqual(chosen(segs), short)
            self.assertTrue(any(s.flagged and s.readings["b"] == more for s in segs), "the review shows what b read")
        outvoted = vote(v("a", short), [v("b", full), v("c", short), v("d", short)])
        self.assertFalse(any(s.flagged for s in outvoted))

    def test_the_same_text_in_another_order_still_sits_out(self):
        """A reader that went across two pages joins no long mismatch: its words are elsewhere in the pivot."""
        left = "The pipe class is III for all runs shown on this sheet"
        right = "Backfill is placed in lifts of eight inches and compacted before the next"
        segs = vote(v("a", f"{left} {right}"), [v("b", f"{right} {left}"), v("c", f"{left} {right}")])
        self.assertEqual(chosen(segs), f"{left} {right}")
        self.assertFalse(any(s.flagged for s in segs))

    def test_a_heavy_reader_alone_on_a_number_is_marked(self):
        """The AI model weighs 3 on a scan: against one other reader that alone is 75% of the vote, yet a number needs
        two families behind it, or a mark. An ordinary word it may decide."""
        def scan(engine, text, weight=1.0):
            return Voter(engine, engine, weight, text.split(), ocr=True)
        segs = vote(scan("tesseract", "STA 13+75 is shovvn"), [scan("paddleocr-vl", "STA 13+15 is shown", 3.0)])
        self.assertEqual([(s.chosen, s.flagged) for s in segs], [(["STA"], False), (["13+15"], True), (["is"], False),
                                                             (["shown"], False)])

    def test_two_families_must_agree_on_an_important_word(self):
        segs = vote(v("a", "STA 13+75 to"), [v("b", "STA 13475 to")])
        number = next(s for s in segs if s.readings["b"] == "13475")
        self.assertTrue(number.flagged and number.important, "a 50/50 split on a station is never accepted quietly")
        self.assertFalse(next(s for s in segs if s.chosen == ["STA"]).flagged)

    def test_one_odd_reader_of_four_is_outvoted(self):
        segs = vote(v("a", "shall not backfill"), [v("b", "shall not backfill"), v("c", "shall not backfill"),
                                                   v("d", "shall backfill")])
        self.assertEqual(chosen(segs), "shall not backfill")
        self.assertFalse(any(s.flagged for s in segs), "3 of 4 families agree: accepted")

    def test_one_dissent_of_three_on_an_important_word_is_flagged(self):
        segs = vote(v("a", "shall not backfill"), [v("b", "shall not backfill"), v("c", "shall backfill")])
        self.assertTrue(any(s.flagged and "not" in s.readings["a"] for s in segs))

    def test_a_family_votes_once(self):
        # pdfplumber and pdfminer are one family: their agreement is one vote against PDFium's.
        segs = vote(v("pdfplumber", "EL 101.25", "pdfminer"),
                    [v("pdfminer", "EL 101.25", "pdfminer"), v("pypdfium2", "EL 101.26", "pdfium")])
        number = next(s for s in segs if "101.25" in s.readings["pdfplumber"])
        self.assertEqual(number.families, 2)
        self.assertTrue(number.flagged)

    def test_light_ocr_cant_outvote_a_clean_text_layer(self):
        segs = vote(v("pdfplumber", "Class III pipe", "pdfminer"),
                    [v("pypdfium2", "Class III pipe", "pdfium"), v("pdfcraft", "Class III pipe"),
                     v("tesseract", "Class Ill pipe", weight=0.3), v("pdfcraft-ocr", "Class 111 pipe", weight=0.3)])
        self.assertEqual(chosen(segs), "Class III pipe")
        self.assertFalse(any(s.flagged for s in segs), "3.0 against two 0.3 votes: agreement 0.83")

    def test_spacing_alone_is_no_disagreement(self):
        segs = vote(v("a", "STA 12+50 back fill"), [v("b", "STA 12 + 50 backfill"), v("c", "STA 12+50 backfill")])
        self.assertFalse(any(s.flagged for s in segs))

    def test_thin_reading_abstains(self):
        long = "the contractor shall not backfill until the inspector approves the bedding " * 3
        segs = vote(v("a", long), [v("b", long), v("c", "x")])
        self.assertTrue(all("c" not in s.readings for s in segs), "a reader with almost nothing has no say")

    def test_reader_without_positions_agrees_in_its_own_order(self):
        rows = "Structure Station Rim MH-3 12+50 108.40 MH-4 13+75 107.95"
        by_column = "Structure MH-3 MH-4 Station 12+50 13+75 Rim 108.40 107.95"
        segs = vote(v("pdfplumber", rows, "pdfminer"),
                    [v("pypdfium2", rows, "pdfium"), v("pdfcraft", by_column, placed=False)])
        self.assertEqual(chosen(segs), rows)
        self.assertFalse(any(s.flagged for s in segs), "the same words in column order are the same reading")

    def test_order_never_makes_a_winner(self):
        # Without positions a reader may join the winner, but its own reading can't win by being nearby elsewhere.
        segs = vote(v("a", "EL 101.25 and 101.52"), [v("b", "EL 101.52 and 101.52"),
                                                    v("c", "EL 101.52 and 101.25", placed=False)])
        first = next(s for s in segs if (s.start, s.end) == (1, 2))
        self.assertTrue(first.flagged or first.chosen == ["101.25"])

    def test_insertions(self):
        segs = vote(v("a", "Elm Street Improvements"), [v("b", "Elm Street Drainage Improvements"),
                                                        v("c", "Elm Street Drainage Improvements")])
        self.assertEqual(chosen(segs), "Elm Street Drainage Improvements", "a word the pivot missed is kept")
        segs = vote(v("a", "Elm Street Improvements"), [v("b", "Elm Street Improvements"),
                                                        v("c", "Elm Street Drainage Improvements")])
        self.assertEqual(chosen(segs), "Elm Street Improvements", "one reader's extra word is outvoted")


class LayoutTest(unittest.TestCase):
    """Columns and book spreads (compose.xy_blocks, compose.spine), on made-up word boxes."""

    @staticmethod
    def column(x0: float, lines: int, top: float = 50, width: float = 300) -> list:
        from pdf_crosscheck.model import Word

        return [Word(f"w{n}", (x, top + 14 * n, x + 40, top + 14 * n + 10))
                for n in range(lines) for x in range(int(x0), int(x0 + width), 50)]

    def test_spread_found_on_two_pages_side_by_side(self):
        words = self.column(40, 30) + self.column(450, 30)     # landscape 792 wide, a spine near 395
        self.assertAlmostEqual(compose.spine(words, 792, 612), 395, delta=30)

    def test_single_pages_are_not_spreads(self):
        portrait = self.column(72, 40, width=460)
        self.assertIsNone(compose.spine(portrait, 612, 792), "a portrait page is never two pages")
        landscape = self.column(40, 30, width=700)
        self.assertIsNone(compose.spine(landscape, 792, 612), "a landscape page with no gutter is one page")
        two_columns = self.column(72, 40, width=200) + self.column(330, 40, width=200)   # an 18-point gutter
        self.assertIsNone(compose.spine(two_columns, 612, 792), "two columns on a portrait page aren't a spread")
        blocks = compose.xy_blocks(two_columns)
        self.assertEqual(len(blocks), 2, "but they are read one column after the other")
        self.assertLess(blocks[0][0], blocks[1][0])

    def test_title_across_columns_read_first(self):
        from pdf_crosscheck.model import Word

        title = [Word("Title", (72, 10, 400, 30))]
        blocks = compose.xy_blocks(title + self.column(72, 20, width=200) + self.column(330, 20, width=200))
        self.assertEqual(len(blocks), 3)
        self.assertLess(blocks[0][3], blocks[1][1], "the full-width title, then the left column, then the right")


class TokenTest(unittest.TestCase):
    def test_important(self):
        for word in ("12+50", "101.25", '24"', "not", "RFI-12", "95%", "C-101"):
            self.assertTrue(tokens.important(word), word)
        for word in ("pipe", "Street", "the", "concrete"):
            self.assertFalse(tokens.important(word), word)


if __name__ == "__main__":
    unittest.main()
