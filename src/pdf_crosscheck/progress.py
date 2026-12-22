"""Telling the bar at the bottom of Project Analyzer's window what a reading is doing, behind the scenes.

Project Analyzer reads lines of the form `status: 42% words` (the bar at 42 %, the words beside it) and `status:
words` (no way to tell how far: the bar moves) from a long page, and shows them only in the bar, never in the results
(its plugins.py, "Saying how far"). From a terminal they're plain lines.

A reading's steps share the bar: sorting the pages (SORT), reading with every engine (READ, by far the longest),
comparing the readings and writing the Markdown (COMPOSE). At most one line every EVERY seconds, unless forced (a new
step), so a log stays readable.
"""

from __future__ import annotations

import time

SORT = (0.0, 0.05)
READ = (0.05, 0.92)
COMPOSE = (0.92, 1.0)
EVERY = 3.0


def minutes(seconds: float) -> str:
    """A duration in words.

    >>> minutes(20), minutes(200), minutes(3 * 3600 + 25 * 60), minutes(3600)
    ('under a minute', '3 min', '3 h 25 min', '1 h')
    """
    if seconds < 60:
        return "under a minute"
    whole = round(seconds / 60)
    if whole < 60:
        return f"{whole} min"
    hours, rest = divmod(whole, 60)
    return f"{hours} h" + (f" {rest} min" if rest else "")


class Status:
    """Prints `status:` lines (see the module's description). `prefix` goes before the words ("PDF 2 of 3: ")."""

    def __init__(self, say=print, every: float = EVERY):
        self.say, self.every, self.prefix, self.last = say, every, "", 0.0

    def __call__(self, step: tuple[float, float] | None, part: float | None, words: str, force: bool = False) -> None:
        """Say `words`, `part` (0 to 1) of the way through `step`; with no step or part, the bar just moves."""
        now = time.monotonic()
        if not force and now - self.last < self.every:
            return
        self.last = now
        if step is not None and part is not None:
            share = step[0] + (step[1] - step[0]) * min(max(part, 0.0), 1.0)
            self.say(f"status: {share * 100:.0f}% {self.prefix}{words}")
        else:
            self.say(f"status: {self.prefix}{words}")


def reading_words(done: int, total: int, running: list[str], elapsed: float, left: float | None,
                  pictures: tuple[int, int] | None = None) -> str:
    """The reading step in words: how many engines are done, which are reading now, how long so far and to go, and
    while the pages are drawn for OCR (`pictures`: drawn, of), how far that is.

    >>> reading_words(5, 19, ["docTR", "RapidOCR"], 700, 1800)
    'reading: 5 of 19 engines done; reading now: docTR, RapidOCR; 12 min so far, about 30 min left'
    >>> reading_words(0, 3, ["Docling"], 30, None)
    'reading: 0 of 3 engines done; reading now: Docling; under a minute so far'
    >>> reading_words(2, 21, ["pdfplumber"], 40, None, (120, 228)).split("; ")[1]
    'drawing the pages as pictures for OCR: 120 of 228'
    """
    words = f"reading: {done} of {total} engines done"
    if pictures:
        words += f"; drawing the pages as pictures for OCR: {pictures[0]} of {pictures[1]}"
    if running:
        words += f"; reading now: {', '.join(running)}"
    words += f"; {minutes(elapsed)} so far"
    if left is not None:
        words += ", almost done" if left < 60 else f", about {minutes(left)} left"
    return words
