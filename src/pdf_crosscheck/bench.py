"""Scoring readings against their right answers, so no change can quietly make one kind of PDF worse.

`python -m pdf_crosscheck bench FOLDER` reads every PDF in FOLDER that has its right answer beside it (NAME.truth.txt:
the words as a person reads them, in reading order, a page's lines in any wrapping) and says, for each:

- **right words**: the share of the right answer's words the Markdown has, in order (difflib's matching blocks over
  the words, compared without case and outer punctuation, a split word joined, ½ as 1/2; punctuation alone, such
  as a leader's dots, isn't a word);
- **wrong words**: words the Markdown has that aren't in the right answer at all, marked [?n] or not, and of the
  unmarked ones the important ones (a number, "not"): the number that must stay 0;
- **marks**: how many places are marked in all;
- **best engine**: the best any one engine does alone (each engine's own words in its own order).

The right answers and the readings stay outside the repository: they're made from real documents.
"""

from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from pathlib import Path

from . import tokens


def words_of(text: str) -> list[str]:
    """A text's words as scored: comments and [?n] marks out, words split at a line end joined, normalized."""
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    text = re.sub(r"\[\?\d+\]", "", text)
    # A word split at a line end goes on in small letters on the next line ("com-" + "pass"); not a page number
    # that comes between ("specifi-", "112", "cation").
    text = re.sub(r"([A-Za-z])-[ \t]*\n\s*(?=[a-z])", r"\1", text)
    # An equals sign is a word of its own however it's spaced: "=17.3" is "= 17.3".
    text = re.sub(r"\s*=\s*", " = ", text)
    found = []
    for word in tokens.normalize(text).split():
        word = word.strip("#|>*_").strip()
        # Punctuation alone isn't a word: how many dots a leader has (". . . .") or a stray dash says nothing.
        if is_word(word):
            found.append(word)
    return found


def is_word(word: str) -> bool:
    """True when `word` has a letter, a digit or a sign that means something (°, %, =...); not punctuation alone.

    >>> [is_word(w) for w in ("Lot", "54'", "=", ". .", "—", "•")]
    [True, True, True, False, False, False]
    """
    return bool(word) and bool(re.search(r"[^\W_]|[°′″'\"%$&§¶=+<>≤≥±×÷/]", word))


def key(word: str) -> str:
    return word.strip(".,;:()[]\"'").lower()


def share(truth: list[str], words: list[str]) -> float:
    """The share of `truth`'s words found in `words`, in order."""
    if not truth:
        return 1.0
    sm = SequenceMatcher(None, [key(w) for w in truth], [key(w) for w in words], autojunk=False)
    return sum(b.size for b in sm.get_matching_blocks()) / len(truth)


def markdown_words(md: str) -> list[str]:
    """The Markdown's text as the page has it: its title, captions and the text printed in pictures kept; left out
    are its comments, a model's descriptions, notes it adds itself (how many places disagreed, a table's finders
    disagreeing, a picture whose text nobody agreed on) and the "Picture (size)" label."""
    # The title ("# ...") is the document's own first heading, written once above the note on where it came from.
    title = md.split("\n", 1)[0][2:] if md.startswith("# ") else ""
    body = title + "\n" + (md.split("-->", 1)[1] if "-->" in md else md)
    body = re.sub(r"^> \*\*Picture\*\* \([^)]*\):?", "", body, flags=re.M)
    body = re.sub(r"^> Text in it:", "", body, flags=re.M)
    body = re.sub(r"^> (Description|\d+ places? where).*$|^\*The table finders.*$"
                  r"|\(the readers didn't agree on the (rest of the )?text in this picture\)", "", body, flags=re.M)
    return words_of(body)


def score(truth_text: str, md: str, data: dict, engine_words: dict[str, list[str]]) -> dict:
    """One PDF's scores (see the module's description)."""
    truth = words_of(truth_text)
    right = {key(w) for w in truth}
    marked = unmarked = important = 0
    quiet = []
    for page in data.get("pages", []):
        for element in page.get("elements", []):
            if element.get("kind") == "figure":
                continue
            found = element.get("tokens", []) + [t for row in element.get("rows", []) for c in row for t in c]
            for token in found:
                # Scored as the right answer is ("=17.3" is "=" and "17.3"): wrong when any piece is.
                pieces = [key(w) for w in words_of(token.get("text", ""))]
                if all(not k or k in right for k in pieces):
                    continue
                if token.get("flag"):
                    marked += 1
                else:
                    unmarked += 1
                    quiet.append(token["text"])
                    important += tokens.important(token["text"])
    best = max(((share(truth, w), e) for e, w in engine_words.items() if w), default=(0.0, ""))
    return {"right": share(truth, markdown_words(md)), "marked": marked, "unmarked": unmarked,
            "important_unmarked": important, "quiet": quiet[:30], "flags": len(data.get("flags", [])),
            "best": best[0], "best_engine": best[1], "truth_words": len(truth)}
