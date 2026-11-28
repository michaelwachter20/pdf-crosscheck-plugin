"""Words as compared, and which words matter most.

Readers write the same word differently without disagreeing: a ligature ("ﬁnal"), curly quotes, a long dash, a soft
hyphen. `normalize` makes those the same before comparing; the Markdown keeps a reader's own spelling.

An *important* word is one where a wrong reading changes the meaning: anything with a digit (STA 12+50, EL 101.25,
24", RFI 12, 1.5%), a unit or sign that goes with numbers, and the few words that turn a requirement around ("not",
"no", "shall", "min"). These need a stronger majority before they're accepted without a mark (align.py).
"""

from __future__ import annotations

import re
import unicodedata

_SAME = str.maketrans({"‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
                       "“": '"', "”": '"', "„": '"', "″": '"',
                       "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-",
                       " ": " ", "­": None, "​": None, "‌": None, "‍": None,
                       "﻿": None, "⁄": "/", "˚": "°", "∆": "Δ"})

# Words that turn a requirement around or bound it: a reader dropping "not" is as bad as one misreading a number.
MEANING_WORDS = {"not", "no", "never", "none", "shall", "must", "may", "min", "max", "minimum", "maximum", "except",
                 "only", "without"}
_NUMBER_SIGNS = set("$%°±'\"#/")


def normalize(text: str) -> str:
    """The word as compared: Unicode compatibility form (ligatures split, full-width digits plain), quotes and dashes
    made plain, invisible characters dropped, outer spaces trimmed. Case is kept: "CO" and "co" differ on drawings.

    The quotes and primes are made plain before the compatibility form too, which would otherwise write a double
    prime as two single ones: 30.506″ (a text layer's) and 30.506" (OCR's) are the same.

    >>> normalize("ﬁnal"), normalize("12–16"), normalize("“MH-3”"), normalize("con­crete"), normalize("30.506″")
    ('final', '12-16', '"MH-3"', 'concrete', '30.506"')
    """
    return unicodedata.normalize("NFKC", text.translate(_SAME)).translate(_SAME).strip()


_LOOKALIKE = str.maketrans({"\ua78f": "\u00b7"})


def printed(text: str) -> str:
    """A word as the page shows it. A soft hyphen inside a word is a hyphen the page prints: a text layer can map the
    hyphen's glyph to it ("MH\u00ad3" is "MH-3" on the page); one at the word's end is where a line broke, kept for
    joining the halves. A character some fonts map a glyph to by mistake becomes the usual one ("\ua78f", a Latin
    letter, for the middle dot "\u00b7").

    >>> printed("MH\u00ad3"), printed("con\u00ad"), printed("TM\u00ad7 \ua78f")
    ('MH-3', 'con\xad', 'TM-7 \xb7')
    """
    return re.sub("\u00ad(?=\\w)", "-", text).translate(_LOOKALIKE)


def split(text: str) -> list[str]:
    """Words of a text, split on any space (normalized first, so a no-break space splits too).

    >>> split("STA 12+50 to  13+00")
    ['STA', '12+50', 'to', '13+00']
    """
    return normalize(text).split()


def important(word: str) -> bool:
    """True for a word whose misreading changes the meaning.

    >>> [w for w in ["STA", "12+50", "pipe", "24\\"", "not", "Not.", "shall", "$1,200", "concrete"] if important(w)]
    ['12+50', '24"', 'not', 'Not.', 'shall', '$1,200']
    """
    plain = normalize(word)
    if any(c.isdigit() for c in plain) or any(c in _NUMBER_SIGNS for c in plain):
        return True
    return plain.strip(".,;:()[]").lower() in MEANING_WORDS


_PRIVATE = re.compile("[-�]")


def garbled(text: str) -> float:
    """How much of a text layer is unreadable, 0 to 1: pdfminer's "(cid:12)" for a glyph with no character behind it,
    private-use characters and the replacement character (a font without a proper map), and runs of control
    characters. A page whose text layer is mostly this is treated like a scan: its text readers don't vote.

    >>> garbled("Pipe class III"), round(garbled("(cid:3)(cid:4)(cid:5) ok"), 2)
    (0.0, 0.88)
    """
    if not text:
        return 0.0
    bad = sum(len(m) for m in re.findall(r"\(cid:\d+\)", text))
    bad += len(_PRIVATE.findall(text))
    bad += sum(1 for c in text if unicodedata.category(c) == "Cc" and c not in "\n\r\t\f")
    return min(1.0, bad / max(len(text), 1))
