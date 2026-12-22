"""English words, for telling a word from a misreading of one ("Sometines", "nla", "northsouth").

The list is Tesseract's own: its English language file (eng.traineddata, Apache-2.0) carries the dictionary its OCR
leans on, and Tesseract's tools write it out (combine_tessdata, then dawg2wordlist). It's made the first time it's
wanted from the Tesseract on this computer, kept in the engines' models folder (wordlist\\eng.txt) and read from there
after; nothing is downloaded. Without Tesseract there's no list, and everything that uses one does without.

Only words of small letters are kept (338,080 entries become about 173,000): a capitalized word may be a name the list
lacks, so a word is only ever called unknown when it's all small letters.
"""

from __future__ import annotations

import re
import tempfile
from functools import lru_cache
from pathlib import Path

from . import programs
from .places import engines_home

_SMALL = re.compile(r"^[a-z]+(?:'[a-z]+)?$")


def place() -> Path:
    return engines_home() / "models" / "wordlist" / "eng.txt"


def build(target: Path) -> bool:
    """Write Tesseract's English word list to `target`, one small-letter word a line. False when it can't be made."""
    tesseract = programs.find("tesseract")
    if not tesseract:
        return False
    folder = tesseract.parent
    combine, dawg = folder / "combine_tessdata.exe", folder / "dawg2wordlist.exe"
    traineddata = folder / "tessdata" / "eng.traineddata"
    if not (combine.is_file() and dawg.is_file() and traineddata.is_file()):
        return False
    try:
        with tempfile.TemporaryDirectory() as scratch:
            prefix = Path(scratch) / "eng."
            programs.run(combine, ["-u", str(traineddata), str(prefix)], timeout=120)
            listed = Path(scratch) / "words.txt"
            programs.run(dawg, [f"{prefix}lstm-unicharset", f"{prefix}lstm-word-dawg", str(listed)], timeout=120)
            words = {w.strip().lower() for w in listed.read_text(encoding="utf-8", errors="replace").splitlines()}
    except (OSError, RuntimeError, ValueError):
        return False
    words = sorted(w for w in words if _SMALL.match(w))
    if len(words) < 1000:
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(words) + "\n", encoding="utf-8")
    return True


@lru_cache(maxsize=1)
def words() -> frozenset[str]:
    """The word list, made first if it isn't there yet; empty when it can't be had."""
    target = place()
    try:
        if not target.is_file() and not build(target):
            return frozenset()
        return frozenset(target.read_text(encoding="utf-8").split())
    except OSError:
        return frozenset()


def unknown(word: str, known: frozenset[str]) -> bool:
    """True for a word of small letters (punctuation around it aside) that isn't in `known`: a misreading, most
    likely. A word with a capital, a digit or a sign in it is never called unknown (a name, a number, "n/a").

    >>> known = frozenset({"sometimes", "north", "south"})
    >>> [w for w in ["Sometines", "sometines", "sometimes,", "nla", "n/a", "Waldo", "12+50", "northsouth"]
    ...  if unknown(w, known)]
    ['sometines', 'nla', 'northsouth']
    """
    bare = word.strip(".,;:!?\"'()[]“”‘’")
    return bool(known) and bool(_SMALL.match(bare)) and bare not in known
