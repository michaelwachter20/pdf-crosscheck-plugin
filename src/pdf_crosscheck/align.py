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
"not". So with two families an important word needs both, with three one dissent is flagged, with four or more one
odd reading is outvoted; and three or more families agreeing stand when each other reading is one family's alone
(BROAD), whatever their share of the weight. A segment read by one family only is *single*: not flagged (nothing disagreed), but counted
in the review.

**Readers without positions** (PdfCraft gives text, not where each word is) keep their own order, which differs from
the others' in tables and columns: PdfCraft reads a table column by column. Where such a reader differs, but every
word of the winning reading is in its reading close by (ORDER_WINDOW words either side, as many times), or every
word it has here is in the pivot's reading close by, it read the same words in another order, and counts as
agreeing. It can only join a winner that way, never make one.

**A reader that can't be lined up** over a long stretch (more than LOST_SPAN words that match nothing, as when it
read two pages of a book straight across while the others read one page then the other) sits that stretch out
instead of voting on it: otherwise its one long mismatch would join every word there into one segment, and nothing
the others agree on could be accepted.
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
BROAD = 3                # families agreeing that make a majority stand when every other reading has one family


@dataclass
class Voter:
    engine: str
    family: str
    weight: float
    words: list[str]                       # the engine's own spelling, in its order
    norm: list[str] = field(default_factory=list)
    placed: bool = True                    # False: the engine doesn't say where its words are (its order is its own)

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


def _sits_out(lost: list[tuple[int, int]], a: int, b: int) -> bool:
    """True when the segment [a, b) (or the insertion at a, when a == b) lies in one of the reader's lost stretches."""
    return any(i1 <= a and b <= i2 and (b > a or i1 < a < i2) for i1, i2 in lost)


def vote(pivot: Voter, others: list[Voter]) -> list[Segment]:
    """The segments of one region, in pivot order (see the module's description). `pivot` must not abstain."""
    others = [v for v in others if v.engine not in abstaining([pivot, *others])]
    region_families = len({v.family for v in [pivot, *others]})
    n = len(pivot.norm)
    maps = {v.engine: _maps(pivot.norm, v.norm, n) for v in others}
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
    segments = [_decide(a, b, {e: sp for e, sp in spans.items() if sp is not None},
                        {e: v for e, v in voters.items() if spans.get(e) is not None}, pivot.engine)
                for a, b, spans in pieces]
    # Words only one family saw, where three or more read the region (the rest sat it out, unable to line up): a
    # lone reading, marked rather than taken on trust (rotated labels in a drawing, specks read as letters).
    if region_families >= BROAD:
        for seg in segments:
            if seg.families == 1 and seg.chosen:
                seg.flagged = True
    return segments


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


def _key(words: list[str]) -> str:
    """A reading as voted on: its normalized words with the spaces between them left out, and the specks OCR reads
    where a space was: a full stop or comma glued to a lowercase word ("shall.be", "4.for"), or a hyphen between a
    digit and one ("4-for"). Numbers and names keep theirs ("101.25", "MH-3", "C-101" must match exactly).

    >>> _key(["shall.be"]) == _key(["shall", "be"]), _key(["101.25"]) == _key(["10125"]), _key(["MH-3"])
    (True, False, 'MH-3')
    """
    return _GLUE.sub("", "".join(words))


def _decide(a: int, b: int, spans: dict, voters: dict[str, Voter], pivot: str) -> Segment:
    """The vote in one segment: each family's best-weighted member, then the reading with the most weight."""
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
                  or _same_words_nearby(voters[pivot], a, b, spans[e][1]))]
    if moved:
        keys.update({e: winner for e in moved})
        score, winner = tally()
    total = sum(score.values()) or 1.0
    agreement = round(score[winner] / total, 3)
    # The spelling chosen is a clean one (no full stop glued where a space was: "4 for", not "4.for"), then the one
    # most of the winning readers share word for word (so "CO 4 for the" wins over one reader's "CO4for the"), then
    # the best-weighted, then the pivot's.
    backers = [e for e, k in keys.items() if k == winner and e not in moved]
    spellings = [tuple(spans[e][1]) for e in backers]
    speaker = max(backers, key=lambda e: (not _GLUE.search(" ".join(spans[e][1])),
                                          spellings.count(tuple(spans[e][1])), voters[e].weight, e == pivot))
    readings = {e: " ".join(spans[e][0]) for e in voters}
    is_important = any(tokens.important(w) for e in best_of_family.values() for w in spans[e][1])
    families = len(best_of_family)
    # A broad majority stands even under the share: three or more families read the same, and no other reading has
    # more than one behind it (four OCR engines read "92°"; one read "920", one "92?").
    behind: dict[str, int] = {}
    for engine, key in keys.items():
        behind[key] = behind.get(key, 0) + 1
    broad = behind[winner] >= BROAD and all(n <= 1 for k, n in behind.items() if k != winner)
    flagged = families > 1 and not broad and agreement < (AGREE_IMPORTANT if is_important else AGREE)
    return Segment(a, b, list(spans[speaker][0]), agreement, readings, families, is_important, flagged, speaker,
                   (spans[speaker][2], spans[speaker][3]))
