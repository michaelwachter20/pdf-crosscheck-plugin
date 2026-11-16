"""Scoring readings against their right answers, so no change can quietly make one kind of PDF worse.

`python -m pdf_crosscheck bench FOLDER` reads every PDF in FOLDER that has its right answer beside it (NAME.truth.txt:
the words as a person reads them, in reading order, a page's lines in any wrapping) and says, for each:

- **right words**: the share of the right answer's words the Markdown has, in order (difflib's matching blocks over
  the words, compared without case and outer punctuation, a split word joined, ½ as 1/2);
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
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    found = []
    for word in tokens.normalize(text).split():
        word = word.strip("#|>*_").strip()
        if word:
            found.append(word)
    return found


def key(word: str) -> str:
    return word.strip(".,;:()[]\"'").lower()


def share(truth: list[str], words: list[str]) -> float:
    """The share of `truth`'s words found in `words`, in order."""
    if not truth:
        return 1.0
    sm = SequenceMatcher(None, [key(w) for w in truth], [key(w) for w in words], autojunk=False)
    return sum(b.size for b in sm.get_matching_blocks()) / len(truth)


def markdown_words(md: str) -> list[str]:
    """The Markdown's text as the page has it: captions and the text printed in pictures kept; left out are its
    comments, a model's descriptions, notes it adds itself (how many places disagreed, a table's finders
    disagreeing, a picture whose text nobody agreed on) and the "Picture (size)" label."""
    body = md.split("-->", 1)[1] if "-->" in md else md
    body = re.sub(r"^> \*\*Picture\*\* \([^)]*\):?", "", body, flags=re.M)
    body = re.sub(r"^> Text in it:", "", body, flags=re.M)
    body = re.sub(r"^> (Description|\d+ places? where).*$|^\*The table finders.*$"
                  r"|\(the readers didn't agree on the text in this picture\)", "", body, flags=re.M)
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
                k = key(tokens.normalize(token.get("text", "")))
                if not k or k in right:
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
