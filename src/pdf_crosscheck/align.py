"""Lining several readings of the same text up word by word, and voting.

**Lining up.** One reading is the *pivot* (the one that gives the page its structure, compose.py). Every other
reading is matched against it with difflib (longest matching runs of words). Between two words of the pivot there is
a *cut* where every reading agrees on where the pivot's word starts; cuts inside a stretch some reading replaced
are dropped, so the text between two cuts is a *segment* every reading has one contiguous piece of. Where readings
agree, every word is its own segment; where one reading split or merged words ("12+50" / "12 + 50") or misread a
run, the segment covers the whole run in every reading. Words a reading has that the pivot lacks get a segment of
their own between two pivot words.

**Voting.** In each segment every family (engines/__init__.py) votes once for what its best-weighted member read,
with that member's weight for the page's kind. An engine that read (nearly) nothing in a region abstains instead of
voting "nothing": a text-layer reader on a scan has no opinion, it isn't saying the page is blank. The winner is the
reading with the most weight; its *agreement* is its share of all the weight. Readings that differ only in spacing
("12 + 50" and "12+50", "back fill" and "backfill") are the same reading. A segment is *flagged* when agreement is
below 0.6, or below 0.7 when any reading of it holds an important word (tokens.important): a number, a station,
"not"; and an important word only one OCR family read so, whatever its weight, when another read it differently. So with two families an important word needs both, with three one dissent is flagged, with four or more one
odd reading is outvoted; and three or more families agreeing stand when each other reading is one family's alone
(BROAD), whatever their share of the weight. A segment read by one family only is *single*: not flagged (nothing disagreed), but counted
in the review.

**Readers without positions** (PdfCraft gives text, not where each word is) keep their own order, which differs from
the others' in tables and columns: PdfCraft reads a table column by column. Where such a reader differs, but every
word of the winning reading is in its reading close by (ORDER_WINDOW words either side, as many times), or every
word it has here is in the pivot's reading close by, it read the same words in another order, and counts as
agreeing. It can only join a winner that way, never make one.

**Fractions.** OCR reads "½" a dozen ways: "22%°", "224°", "221/20" (the degree sign as a zero), "2212*". When at
least one family read a fraction there ("22½°"), a reading that is the same number with one of those known misreads
in the fraction's place (FRACTION_MISREADS, and the degree sign read as 0, ", ' or *) counts as agreeing with it.
A misread can only join a fraction someone saw; it never makes one up.

**A long disagreement is voted again inside.** A curved line near a book's spine can make one stretch of a dozen
words where every reader differs somewhere; decided whole, the heaviest reader's version wins, junk and all. So a
flagged stretch of REVOTE_WORDS or more is voted on again among the readings of that stretch alone, word by word, and
kept that way when that leaves fewer words marked.

**When the picture says otherwise.** On a text page the text layer carries the vote, but a font can map its glyphs
to the wrong characters ("(" stored as "1", so "n(n - 1)" reads "n1n - 1" in every text reader alike). When three
or more OCR families read the page's picture and all agree on something the text layer's winner isn't, the place
is marked (not changed): the review shows both.

**Where the text layer has no character.** A font can have glyphs with nothing behind them in the text layer: pdfminer
writes "(cid:29)" for one, pypdf the glyph's name ("/H20841"), others a control character or nothing at all. Such a
placeholder never wins a vote. Where a text reader has one, the text layer is broken in that spot, so the readers
that silently left the glyph out are no better: the OCR readings decide there, as on a scan, when two or more OCR
families read words there ("|-0.223|" for an absolute value whose bars had no character). With fewer, only the
readers showing a placeholder step back. The place is still marked when the OCR readings differ, and the review
shows every reading.

**Punctuation on words.** For a word without digits, a full stop, comma or quote around it doesn't split the vote
("expression," and "expression." are one reading; the most shared spelling is written). A number keeps its marks:
45' and 45" are different numbers.

**A reader that can't be lined up** over a long stretch (more than LOST_SPAN words that match nothing, as when it
read two pages of a book straight across while the others read one page then the other) sits that stretch out
instead of voting on it: otherwise its one long mismatch would join every word there into one segment, and nothing
the others agree on could be accepted. Unless the pivot is the odd one: when readers of two or more other families
can't line up with the pivot over the same stretch but read it alike among themselves (a shaded table row the pivot
made garbage of), they vote on it after all, and outvote the pivot there. And unless the words are nowhere in the
pivot's reading (`_elsewhere`): then it isn't the same text in another order but text the pivot missed, a paragraph or
a note, and it is voted on like any words one reader has and another lacks, so it's kept or marked, never dropped
without a word.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from difflib import SequenceMatcher

from . import tokens

AGREE = 0.6
AGREE_IMPORTANT = 0.7
ABSTAIN_SHARE = 0.05     # a reading with fewer words than this share of the fullest reading abstains
ORDER_WINDOW = 40        # words either side where a reader without positions may have put a word in another order
LOST_SPAN = 8            # a mismatch longer than this many words: the reader sits that stretch out
MISSED = 0.3             # ... unless less than this share of it is in the pivot's reading: text the pivot missed
REVOTE_WORDS = 4         # a flagged stretch this long or longer is voted on again inside
BROAD = 3                # families agreeing that make a majority stand when every other reading has one family
# A number with a half in it, as compared (NFKC writes "½" as "1/2"): "22" + "1/2" + "°".
_FRACTION = re.compile(r"^(.*?\d)(1/2)([°\"'*?]?)$")
# How often each word (normalized, bare, lowercase) occurs in all the readings of the document being voted on: set by
# compose.compose for its document, empty otherwise. Between spellings of one reading that differ only in spacing,
# the one whose words the document uses most is written ("of the" over "ofthe", "Continuously" over "C ontinuously").
VOCABULARY: dict[str, int] = {}
FAMILIAR_TIMES = 4       # ... used at least this many times as often as the majority's spelling's words
FAMILIAR_LEAST = 10      # ... and at least this many times in all
# English words (wordlist.words(): Tesseract's dictionary), set by compose.compose; empty otherwise, and then no word
# is unknown. Where readings disagree and the winner has a word of small letters that's neither in it nor used
# FAMILIAR_LEAST times in the document ("sometines", "nla"), a reading of only known words that has WORD_SHARE of
# the winner's weight or more is written instead (the place is still marked: it was a disagreement).
WORDS: frozenset[str] = frozenset()
WORD_SHARE = 1 / 3
# What OCR makes of "½" (and of the degree sign after it), in the same place.
FRACTION_MISREADS = re.compile(r"^(?:1/2|%|4|y2|v2|12|72)[°\"'0*?]?$", re.IGNORECASE)


@dataclass
class Voter:
    engine: str
    family: str
    weight: float
    words: list[str]                       # the engine's own spelling, in its order
    norm: list[str] = field(default_factory=list)
    placed: bool = True                    # False: the engine doesn't say where its words are (its order is its own)
    ocr: bool = False                      # it read the page's picture (on a text page its vote is light)

    def __post_init__(self):
        if not self.norm:
            self.norm = [tokens.normalize(w) for w in self.words]


@dataclass
class Segment:
    start: int                             # pivot words [start, end) this segment replaces; start == end: an insertion
    end: int
    chosen: list[str]                      # the winning reading, in its best voter's own spelling
    agreement: float
    readings: dict[str, str]               # engine -> what it read here ("" = nothing), for the review
    families: int                          # families that voted
    important: bool
    flagged: bool
    speaker: str = ""                      # the engine whose spelling was chosen
    span: tuple[int, int] = (0, 0)         # where the chosen words are in that engine's reading


def abstaining(voters: list[Voter]) -> set[str]:
    """Engines whose reading is too thin to count (see ABSTAIN_SHARE)."""
    most = max((len(v.words) for v in voters), default=0)
    return {v.engine for v in voters if most and len(v.words) < max(1, ABSTAIN_SHARE * most)}


def _maps(pivot: list[str], other: list[str], n: int):
    """For one other reading: where each pivot cut point falls in it, before and after any words it inserts there,
    which cut points lie inside a stretch it replaced, and where it inserts words."""
    before: list[int | None] = [None] * (n + 1)
    after: list[int | None] = [None] * (n + 1)
    inside: set[int] = set()
    inserts: set[int] = set()
    lost: list[tuple[int, int]] = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, pivot, other, autojunk=False).get_opcodes():
        if tag != "equal" and max(i2 - i1, j2 - j1) > LOST_SPAN:
            lost.append((i1, i2))       # no opinion here: its cut points don't bind the others
            if before[i1] is None:
                before[i1] = j1
            after[i1] = j1
            if before[i2] is None:
                before[i2] = j2
            after[i2] = j2
            continue
        if tag == "insert":
            if before[i1] is None:
                before[i1] = j1
            after[i1] = j2
            inserts.add(i1)
        elif tag == "equal":
            for p in range(i1, i2 + 1):
                j = j1 + p - i1
                if before[p] is None:
                    before[p] = j
                after[p] = j
        else:
            if before[i1] is None:
                before[i1] = j1
            after[i1] = j1
            inside.update(range(i1 + 1, i2))
            if before[i2] is None:
                before[i2] = j2
            after[i2] = j2
    if n == 0:          # an empty pivot: everything the other read is one insertion
        before[0], after[0] = 0, len(other)
        if other:
            inserts.add(0)
    return before, after, inside, inserts, lost


def _elsewhere(words: list[str], pivot: list[str]) -> float:
    """The share of a stretch's neighbouring word pairs that are in the pivot's reading too: most of them for the same
    text read in another order, next to none for text the pivot hasn't got.

    >>> _elsewhere("c d e a b".split(), "a b c d e".split()), _elsewhere("see note 4".split(), "a b c d e".split())
    (0.75, 0.0)
    """
    there = set(zip(pivot, pivot[1:]))
    pairs = list(zip(words, words[1:]))
    return sum(pair in there for pair in pairs) / len(pairs) if pairs else 0.0


def _rejoin_agreeing(maps: dict, others: list[Voter], pivot: list[str], alike: float = 0.6) -> None:
    """Take back into the vote each lost stretch that readers of two or more families read alike, and each one the
    pivot (`pivot`: its words) hasn't got anywhere (see the module's description): it then counts as an ordinary
    replaced or inserted stretch. Changes `maps` in place."""
    stretches = []          # (engine, family, i1, i2, its words there)
    for v in others:
        before, after, _inside, _inserts, lost = maps[v.engine]
        for i1, i2 in lost:
            # Words put in between two of the pivot's: both ends are the same cut, whose `before` is where they start.
            j1, j2 = (before[i1], after[i1]) if i1 == i2 else (after[i1], before[i2])
            if j1 is not None and j2 is not None and j2 > j1:
                stretches.append((v.engine, v.family, i1, i2, v.norm[j1:j2]))
    rejoin = set()
    for engine, family, i1, i2, words in stretches:
        families = {family}
        for other, other_family, k1, k2, other_words in stretches:
            if other_family in families or min(i2, k2) - max(i1, k1) <= 0 and not (i1 == i2 == k1 == k2):
                continue
            if SequenceMatcher(None, words, other_words, autojunk=False).ratio() >= alike:
                families.add(other_family)
        missed = i2 - i1 <= LOST_SPAN and _elsewhere(words, pivot) < MISSED
        if len(families) >= 2 or missed:
            rejoin.add((engine, i1, i2))
    for engine, i1, i2 in rejoin:
        _before, _after, inside, inserts, lost = maps[engine]
        lost.remove((i1, i2))
        inside.update(range(i1 + 1, i2))
        if i1 == i2:
            inserts.add(i1)


def _sits_out(lost: list[tuple[int, int]], a: int, b: int) -> bool:
    """True when the segment [a, b) (or the insertion at a, when a == b) lies in one of the reader's lost stretches."""
    return any(i1 <= a and b <= i2 and (b > a or i1 < a < i2) for i1, i2 in lost)


def vote(pivot: Voter, others: list[Voter], depth: int = 0) -> list[Segment]:
    """The segments of one region, in pivot order (see the module's description). `pivot` must not abstain."""
    others = [v for v in others if v.engine not in abstaining([pivot, *others])]
    region_families = len({v.family for v in [pivot, *others]})
    n = len(pivot.norm)
    maps = {v.engine: _maps(pivot.norm, v.norm, n) for v in others}
    _rejoin_agreeing(maps, others, pivot.norm)
    cuts = [p for p in range(n + 1) if p in (0, n) or not any(p in m[2] for m in maps.values())]
    pieces: list[tuple[int, int, dict[str, tuple[list[str], list[str]]]]] = []
    def span(v: Voter, a: int, b: int, start: list, end: list):
        m = maps[v.engine]
        if _sits_out(m[4], a, b) or start[a] is None or end[b] is None:
            return None
        return _span(v, start[a], end[b])

    for k, a in enumerate(cuts):
        if any(a in m[3] for m in maps.values()):
            spans = {v.engine: span(v, a, a, maps[v.engine][0], maps[v.engine][1]) for v in others}
            spans[pivot.engine] = ([], [], 0, 0)
            pieces.append((a, a, spans))
        if k + 1 < len(cuts):
            b = cuts[k + 1]
            spans = {v.engine: span(v, a, b, maps[v.engine][1], maps[v.engine][0]) for v in others}
            spans[pivot.engine] = _span(pivot, a, b)
            pieces.append((a, b, spans))
    voters = {v.engine: v for v in [pivot, *others]}
    segments = []
    for a, b, spans in pieces:
        present = {e: sp for e, sp in spans.items() if sp is not None}
        segment = _decide(a, b, present, {e: v for e, v in voters.items() if e in present}, pivot.engine)
        segments += (_revote(segment, present, voters, pivot.engine) if segment.flagged and not depth
                     else [segment])
    # Words only one family saw, where three or more read the region (the rest sat it out, unable to line up): a
    # lone reading, marked rather than taken on trust (rotated labels in a drawing, specks read as letters).
    if region_families >= BROAD:
        for seg in segments:
            if seg.families == 1 and seg.chosen:
                seg.flagged = True
    return segments


def _revote(segment: Segment, spans: dict, voters: dict[str, Voter], pivot: str) -> list[Segment]:
    """A flagged stretch voted on again inside, word by word, among its readings (see the module's description).
    Returns the finer segments, placed in the whole reading, or the stretch as it was when that's no better."""
    longest = max((len(sp[1]) for sp in spans.values()), default=0)
    if longest < REVOTE_WORDS or segment.end - segment.start < 1 or len(spans) < 3:
        return [segment]
    # Each keeps whether it read the picture: the OCR check and a broken text layer's place depend on it.
    inner_pivot = Voter(pivot, voters[pivot].family, voters[pivot].weight, list(spans[pivot][0]),
                        list(spans[pivot][1]), voters[pivot].placed, voters[pivot].ocr)
    inner = [Voter(e, voters[e].family, voters[e].weight, list(sp[0]), list(sp[1]), voters[e].placed, voters[e].ocr)
             for e, sp in spans.items() if e != pivot]
    finer = vote(inner_pivot, inner, depth=1)
    marked = lambda segs: sum(len(s.chosen) or 1 for s in segs if s.flagged)  # noqa: E731
    if marked(finer) >= marked([segment]):
        return [segment]
    for seg in finer:
        seg.start += segment.start
        seg.end += segment.start
        offset = spans[seg.speaker][2] if seg.speaker in spans else 0
        seg.span = (seg.span[0] + offset, seg.span[1] + offset)
    return finer


def _span(voter: Voter, j1: int, j2: int) -> tuple[list[str], list[str], int, int]:
    """A reader's piece of a segment: its own words, normalized words, and where they are in its reading."""
    return voter.words[j1:j2], voter.norm[j1:j2], j1, j2


def _same_words_nearby(voter: Voter, j1: int, j2: int, wanted: list[str]) -> bool:
    """True when every word of `wanted` (as many times) is in the reader's words around [j1, j2)."""
    window = voter.norm[max(0, j1 - ORDER_WINDOW):j2 + ORDER_WINDOW]
    for word in set(wanted):
        if window.count(word) < wanted.count(word):
            return False
    return bool(wanted)


_GLUE = re.compile(r"(?<=[A-Za-z0-9])[.,](?=[a-z])|(?<=\d)-(?=[a-z])")


def fraction_alike(word: str, reference: str) -> bool:
    """True when `word` is `reference` (a number with a half in it) with the half, or the sign after it, misread.

    >>> [fraction_alike(w, "221/2°") for w in ("22%°", "224°", "221/20", "2212*", '221/2"', "23%°", "22°")]
    [True, True, True, True, True, False, False]
    """
    match = _FRACTION.match(reference)
    if not match or word == reference:
        return word == reference
    head = match.group(1)
    return word.startswith(head) and bool(FRACTION_MISREADS.match(word[len(head):]))


def _fraction_backers(spans: dict, keys: dict[str, str]) -> tuple[str, list[str]] | None:
    """The fraction reading the most weight can stand behind, and the engines whose reading is it or a misread of it:
    (its key, [engines]); None when nobody read a fraction here."""
    best = None
    for reference_engine, reference_key in keys.items():
        reference = spans[reference_engine][1]
        if not any(_FRACTION.match(w) for w in reference):
            continue
        backers = [e for e in keys if len(spans[e][1]) == len(reference)
                   and all(fraction_alike(w, r) for w, r in zip(spans[e][1], reference))]
        if best is None or len(backers) > len(best[1]):
            best = (reference_key, backers)
    return best


_PUNCT = ".,;:!?'\"\u201c\u201d\u2018\u2019`"


def _bare(word: str) -> str:
    """A word as voted on: without the punctuation around it when it has no digits (see the module's description).

    >>> _bare("expression,"), _bare("\u201cthe"), _bare("45'"), _bare("12+50.")
    ('expression', 'the', "45'", '12+50.')
    """
    return word if any(c.isdigit() for c in word) else (word.strip(_PUNCT) or word)


def familiar(words: list[str]) -> int:
    """How familiar a spelling's words are in the document (VOCABULARY): the count of its least used word that has a
    letter in it; -1 without a vocabulary or with no such word (nothing to go on). A word glued by OCR ("ofthe") or
    split by a text layer ("C ontinuously") is rare beside the real ones. A lone letter isn't counted.

    >>> VOCABULARY.update({"of": 40, "the": 12, "ofthe": 3}); r = familiar(["of", "the"]), familiar(["ofthe"])
    >>> VOCABULARY.clear(); r
    (12, 3)
    """
    if not VOCABULARY:
        return -1
    counts = []
    for word in words:
        bare = _bare(word).lower()
        # A lone letter says nothing either way: it may be a scrap ("pave m e n t", a layer stored letter by
        # letter), a word ("W" for west, "a") or a variable ("c a" in an equation), and it's common anywhere.
        if len(bare) > 1 and any(c.isalpha() for c in bare):
            counts.append(VOCABULARY.get(bare, 0))
    return min(counts) if counts else -1


def _key(words: list[str]) -> str:
    """A reading as voted on: its normalized words with the spaces between them left out, and the specks OCR reads
    where a space was: a full stop or comma glued to a lowercase word ("shall.be", "4.for"), or a hyphen between a
    digit and one ("4-for"). Numbers and names keep theirs ("101.25", "MH-3", "C-101" must match exactly).

    >>> _key(["shall.be"]) == _key(["shall", "be"]), _key(["101.25"]) == _key(["10125"]), _key(["MH-3"])
    (True, False, 'MH-3')
    """
    return _GLUE.sub("", "".join(_bare(w) for w in words))


# Signs OCR drops far more often than it adds (as compared, tokens.normalize: ′ is ', ″ is ", − is -), and Greek
# letters with the Latin letter OCR or a font map reads them as.
SIGNS = "°'\"±-"
_GREEK_AS_LATIN = str.maketrans({"δ": "d", "α": "a", "μ": "u", "ε": "e", "ν": "v", "ρ": "p", "τ": "t", "ω": "w",
                                 "ι": "i", "κ": "k", "χ": "x", "ο": "o", "β": "B", "γ": "y", "η": "n"})
SIGN_FAMILIES = 2            # families that must have seen a sign for it to beat the reading without it


def _plain(key: str) -> str:
    return "".join(c for c in key.translate(_GREEK_AS_LATIN) if c not in SIGNS)


def _greek(key: str) -> int:
    return sum(1 for c in key if c in "δαμενρτωικχοβγη")


def unknown_words(words: list[str]) -> int:
    """How many of the words are of small letters and neither in WORDS nor used FAMILIAR_LEAST times in the document.

    >>> import pdf_crosscheck.align as a; a.WORDS = frozenset({"sometimes", "the"}); a.VOCABULARY.update({"geoid": 30})
    >>> r = [unknown_words(w) for w in (["sometines"], ["Sometimes", "the"], ["geoid"], ["n/a", "Waldo"])]
    >>> a.WORDS = frozenset(); a.VOCABULARY.clear(); r
    [1, 0, 0, 0]
    """
    from .wordlist import unknown

    return sum(1 for w in words if unknown(w, WORDS) and VOCABULARY.get(_bare(w).lower(), 0) < FAMILIAR_LEAST)


def known_reading(readings: dict[str, list[str]], score: dict[str, float], winner: str) -> str | None:
    """The reading to write instead of `winner` when the winner has an unknown word and another reading, of known
    words only and with WORD_SHARE of the winner's weight or more, is there; None otherwise.

    >>> import pdf_crosscheck.align as a; a.WORDS = frozenset({"sometimes", "n"})
    >>> r = (known_reading({"sometines": ["sometines"], "sometimes": ["sometimes"]}, {"sometines": 0.6, "sometimes": 0.3},
    ...                    "sometines"), known_reading({"nla": ["nla"], "n/a": ["n/a"]}, {"nla": 0.9, "n/a": 0.1}, "nla"))
    >>> a.WORDS = frozenset(); r
    ('sometimes', None)
    """
    if not WORDS or not unknown_words(readings[winner]):
        return None
    fits = [k for k, words in readings.items() if k != winner and words and not unknown_words(words)
            and any(c.isalpha() for w in words for c in w) and score.get(k, 0) >= WORD_SHARE * score[winner]]
    return max(fits, key=lambda k: score[k], default=None)


def richer(keys: dict[str, str], winner: str) -> str | None:
    """The reading to choose over `winner` when it's the winner with a sign added or a Latin letter its Greek one,
    or None. OCR engines drop a degree or prime sign, a minus, a plus-minus far more often than they add one, and
    never make up a Greek letter in English text; a font map that stores "δ" as "d" makes every text reader say "d".
    So the reading with the sign wins when SIGN_FAMILIES or more families saw it, and a Greek letter wins when one did.

    >>> richer({"t": "8", "o": '8°', "w": '8°', "r": "8"}, "8"), richer({"t": "8", "o": '8°'}, "8")
    ('8°', None)
    >>> richer({"t": "dW", "w": "dW", "r": "δW"}, "dW"), richer({"t": "dW", "r": "dX"}, "dW")
    ('δW', None)
    """
    behind: dict[str, int] = {}
    for key in keys.values():
        behind[key] = behind.get(key, 0) + 1
    plain, best = _plain(winner), None
    if not any(c.isalnum() for c in plain):
        return None             # a sign alone (a speck read as a prime) never beats nothing
    for key, families in behind.items():
        if key == winner or _plain(key) != plain:
            continue
        more_signs = sum(c in SIGNS for c in key) > sum(c in SIGNS for c in winner)
        more_greek = _greek(key) > _greek(winner)
        if (more_greek or (more_signs and families >= SIGN_FAMILIES)) and (
                best is None or (_greek(key), sum(c in SIGNS for c in key), families)
                > (_greek(best), sum(c in SIGNS for c in best), behind[best])):
            best = key
    return best


# Put before a text reader's word set in a font whose text the page's picture keeps contradicting (compose.
# distrusted_fonts): a private-use character, so the word counts as a placeholder (the text layer is broken there and
# the OCR readings decide), and taken off again before anything is written.
DISTRUSTED = ""
_PLACEHOLDER = re.compile(r"\(cid:\d+\)|^/[A-Za-z]{1,4}\d{2,}$|[-�\x00-\x08\x0b\x0e-\x1f\x7f]")


def placeholder(words: list[str]) -> bool:
    """True when a text reader's words here hold a placeholder for a glyph with no character behind it: pdfminer's
    "(cid:29)", pypdf's glyph name ("/H20841"), a private-use, replacement or control character.

    >>> placeholder(["(cid:29)-0.223(cid:29)"]), placeholder(["/H20841"]), placeholder(["\\x03X"])
    (True, True, True)
    >>> placeholder(["/827.329", "1/2", "-0.223", "/km"])
    False
    """
    return any(_PLACEHOLDER.search(w) for w in words)


def _without_broken_layer(spans: dict, voters: dict[str, Voter]) -> dict[str, Voter]:
    """The voters left where the text layer is broken (see the module's description): where a text reader has a
    placeholder, the text layer has no character for a glyph there, and the readers that left it out are as wrong
    as the ones that show it. So the OCR readings decide, when two or more OCR families read words here; otherwise
    only the readers showing a placeholder step back, when someone else read words here."""
    junk = {e for e, v in voters.items() if not v.ocr and placeholder(spans[e][0])}
    if not junk:
        return voters
    ocr = {e: v for e, v in voters.items() if v.ocr}
    if len({v.family for e, v in ocr.items() if spans[e][1]}) >= 2:
        return ocr
    rest = {e: v for e, v in voters.items() if e not in junk}
    return rest if any(spans[e][1] for e in rest) else voters


def _decide(a: int, b: int, spans: dict, voters: dict[str, Voter], pivot: str) -> Segment:
    """The vote in one segment: each family's best-weighted member, then the reading with the most weight."""
    everyone = voters
    voters = _without_broken_layer(spans, voters)
    best_of_family: dict[str, str] = {}
    for engine, voter in voters.items():
        held = best_of_family.get(voter.family)
        if held is None or (voter.weight, engine == pivot) > (voters[held].weight, held == pivot):
            best_of_family[voter.family] = engine
    keys = {e: _key(spans[e][1]) for e in best_of_family.values()}

    def tally():
        score: dict[str, float] = {}
        for engine, key in keys.items():
            score[key] = score.get(key, 0.0) + voters[engine].weight

        def rank(key: str):
            weight_for = max((voters[e].weight for e, k in keys.items() if k == key), default=0.0)
            return score[key], weight_for, keys.get(pivot) == key

        return score, max(score, key=rank)

    score, winner = tally()
    # A reader without positions that has the winning words close by read them, in its own order.
    winning_words = next(spans[e][1] for e, k in keys.items() if k == winner)
    moved = [e for e, k in keys.items() if k != winner and not voters[e].placed
             and (_same_words_nearby(voters[e], spans[e][2], spans[e][3], winning_words)
                  or _same_words_nearby(everyone[pivot], a, b, spans[e][1]))]
    if moved:
        keys.update({e: winner for e in moved})
        score, winner = tally()
    # Misreads of a fraction someone read join that fraction.
    fraction = _fraction_backers(spans, keys)
    if fraction and len(fraction[1]) > 1:
        joined = [e for e in fraction[1] if keys[e] != fraction[0]]
        keys.update({e: fraction[0] for e in fraction[1]})
        moved = moved + joined
        score, winner = tally()
    # A sign or a Greek letter some readers saw beats the same reading without it (see richer).
    winner = richer(keys, winner) or winner
    total = sum(score.values()) or 1.0
    agreement = round(score[winner] / total, 3)
    # Where they disagree, a reading of real words beats a winner with a word that isn't one (see WORDS).
    if agreement < AGREE_IMPORTANT:
        winner = known_reading({k: next(spans[e][1] for e, kk in keys.items() if kk == k) for k in set(keys.values())},
                               score, winner) or winner
        agreement = round(score[winner] / total, 3)
    # The spelling chosen is the one most of the winning readers share word for word (so "CO 4 for the" wins over
    # one reader's "CO4for the", and "robin.lee@example.com", which every reader but one has, over a reader's
    # "robin lee@example com"), then a clean one (no full stop glued where a space was: "4 for", not one reader's
    # "4.for"), then the best-weighted, then the pivot's.
    backers = [e for e, k in keys.items() if k == winner and e not in moved]
    spellings = [tuple(spans[e][1]) for e in backers]
    speaker = max(backers, key=lambda e: (spellings.count(tuple(spans[e][1])),
                                          not _GLUE.search(" ".join(spans[e][1])), voters[e].weight, e == pivot))
    # A spelling whose words the document uses far more replaces it (see VOCABULARY): only when clearly so, since a
    # word broken at a line end is rare in both spellings ("com pass" and "compass" alike).
    usual = max(backers, key=lambda e: familiar(spans[e][1]))
    if (familiar(spans[speaker][1]) >= 0
            and familiar(spans[usual][1]) >= max(FAMILIAR_LEAST, FAMILIAR_TIMES * familiar(spans[speaker][1]))
            and not (_GLUE.search(" ".join(spans[usual][1])) and not _GLUE.search(" ".join(spans[speaker][1])))):
        speaker = usual
    readings = {e: " ".join(spans[e][0]).replace(DISTRUSTED, "") for e in everyone}
    # Whether a place holds an important word: on a page with a text layer, by the text layer's readings and the
    # winner (one OCR engine reading "III" as "111" doesn't make it a number); on a scan, by every reading.
    judges = [e for e in best_of_family.values() if not voters[e].ocr] or list(best_of_family.values())
    is_important = (any(tokens.important(w) for e in judges for w in spans[e][1])
                    or any(tokens.important(w) for w in spans[speaker][1]))
    families = len(best_of_family)
    # A broad majority stands even under the share: three or more families read the same, and no other reading has
    # more than one behind it (four OCR engines read "92°"; one read "920", one "92?").
    behind: dict[str, int] = {}
    for engine, key in keys.items():
        behind[key] = behind.get(key, 0) + 1
    broad = behind[winner] >= BROAD and all(n <= 1 for k, n in behind.items() if k != winner)
    flagged = families > 1 and not broad and agreement < (AGREE_IMPORTANT if is_important else AGREE)
    # On a scan the AI model's weight (3) can carry a place alone, against one other reader even past AGREE_IMPORTANT:
    # an important word read differently still needs a second family behind it, or a mark.
    if is_important and families > 1 and behind[winner] < 2 and all(voters[e].ocr for e in keys if keys[e] == winner):
        flagged = True
    ocr_keys = {keys[e] for e in keys if voters[e].ocr}
    ocr_families = sum(1 for e in keys if voters[e].ocr)
    if (not flagged and ocr_families >= BROAD and len(ocr_keys) == 1 and winner not in ocr_keys
            and all(not voters[e].ocr for e in keys if keys[e] == winner)):
        flagged = True
    chosen = [w.replace(DISTRUSTED, "") for w in spans[speaker][0]]
    return Segment(a, b, chosen, agreement, readings, families, is_important, flagged, speaker,
                   (spans[speaker][2], spans[speaker][3]))
