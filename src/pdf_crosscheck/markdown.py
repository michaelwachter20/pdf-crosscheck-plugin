"""Writing a reading out: NAME.md (the document), NAME.review.md (every place the readers disagreed, and how sure
each page is) and NAME.json (all of it as data, for a program that uses the reading).

In NAME.md a word the readers didn't agree on carries a mark, `[?3]`, the number of its entry in the review; a place
where a reader saw a word the vote dropped is marked the same way, with no word. `--no-marks` leaves the marks out
(the review still lists them all). Page starts are HTML comments, `<!-- page 2 -->`: invisible when shown, there for
finding a page.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import date
from pathlib import Path

from . import __version__
from .compose import Document, Element, Token, level_of


def _words(tokens: list[Token], marks: bool) -> str:
    out = []
    for token in tokens:
        mark = f"[?{token.flag}]" if marks and token.flag else ""
        text = token.text + mark
        if text:
            out.append(text)
    return " ".join(out)


def _cell(tokens: list[Token], marks: bool) -> str:
    return _words(tokens, marks).replace("|", "\\|") or " "


def _heading_level(document: Document, element: Element) -> int:
    return min(level_of(document.heading_sizes, element.size) + 2, 4)   # the document's own title is the one "#"


def _element(document: Document, element: Element, marks: bool) -> str:
    if element.kind == "heading":
        return "#" * _heading_level(document, element) + " " + _words(element.tokens, marks)
    if element.kind == "paragraph":
        return _words(element.tokens, marks)
    if element.kind == "table":
        rows = [[_cell(c, marks) for c in row] for row in element.rows if any(row)]
        if not rows:
            return ""
        width = max(len(r) for r in rows)
        rows = [r + [" "] * (width - len(r)) for r in rows]
        lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
        table = "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows[1:]])
        if element.flag and marks:
            table += f"\n\n*The table finders didn't agree on this table's rows and columns [?{element.flag}].*"
        return table
    if element.kind == "figure":
        box = element.box
        size = f'{(box[2] - box[0]) / 72:.1f}" x {(box[3] - box[1]) / 72:.1f}"' if box else ""
        lines = [f"> **Picture** ({size})" + (f": {_words(element.caption, marks)}" if element.caption else "")]
        if element.description:
            lines.append("> Description (written by a model, not checked): " + " ".join(element.description.split()))
        if element.tokens:
            lines.append(f"> Text in it: {_words(element.tokens, marks)}")
        return "\n".join(lines)
    return ""


def to_markdown(document: Document, marks: bool = True) -> str:
    engines = ", ".join(f"{name} {r.version}" for name, r in document.engines.items() if not r.problem)
    flagged = len(document.flags)
    parts = [f"# {document.title}",
             f"<!-- Read from {document.source} ({len(document.pages)} pages) by PDF Crosscheck Plugin {__version__} on "
             f"{date.today().isoformat()}, cross-checking {engines}. -->"]
    if flagged and marks:
        parts.append(f"> {flagged} place{'s' if flagged != 1 else ''} where the readers disagreed "
                     f"{'are' if flagged != 1 else 'is'} marked [?n]: see the review file.")
    for page in document.pages:
        parts.append(f"<!-- page {page.page} -->" if not page.spread else
                     f"<!-- page {page.page}: two pages scanned side by side; the left one -->")
        for note in page.notes:
            parts.append(f"> {note}")
        right_started = False
        for element in page.elements:
            if page.spread and not right_started and element.box and (element.box[0] + element.box[2]) / 2 > page.spread:
                parts.append(f"<!-- page {page.page}: the right one -->")
                right_started = True
            text = _element(document, element, marks)
            if text:
                parts.append(text)
    return "\n\n".join(parts) + "\n"


def to_review(document: Document) -> str:
    lines = [f"# Review: {document.title}", "",
             f"How {document.source} was read, page by page, and every place the readers didn't agree.", "",
             "## Engines", "", "| Engine | Version | Seconds | Result |", "|---|---|---|---|"]
    for name, result in document.engines.items():
        outcome = result.problem or f"{sum(len(p.words) for p in result.pages)} words"
        lines.append(f"| {name} | {result.version} | {result.seconds} | {outcome} |")
    if document.fonts:
        lines += ["", "## Fonts the page's picture contradicted", "",
                  "Their text map doesn't match what they show (a math font storing \"(\" as \"1\"): where the OCR "
                  "engines read their words, the OCR readings decided.", "",
                  "| Font | Words checked | Contradicted | For example (text / OCR) |", "|---|---|---|---|"]
        lines += [f"| {font} | {n} | {wrong} | {'; '.join(examples)} |" for font, n, wrong, examples in document.fonts]
    lines += ["", "## Pages", "",
              "| Page | Kind | Voted on by | Words | All agreed | One reader only | Disagreements |", "|---|---|---|---|---|---|---|"]
    for page in document.pages:
        voters = "; ".join(f"{region}: {', '.join(names)}" for region, names in page.voters.items()) or "nobody"
        segments = max(page.unanimous + page.single + page.flags, 1)
        lines.append(f"| {page.page} | {page.kind} | {voters} | {page.words} | "
                     f"{round(100 * page.unanimous / segments)} % | {page.single} | {page.flags} |")
    lines += ["", f"## Disagreements ({len(document.flags)})", ""]
    if not document.flags:
        lines.append("None: wherever two or more readers read a word, enough of them agreed.")
    for flag in document.flags:
        chosen = flag.chosen or "(nothing)"
        lines += [f"### [?{flag.number}] page {flag.page}, {flag.region}" + (" (important)" if flag.important else ""),
                  "", f"…{flag.before} **{chosen}** {flag.after}…", "",
                  f"Chosen with {round(100 * flag.agreement)} % of the vote.", "", "| Engine | Read |", "|---|---|"]
        lines += [f"| {engine} | {text or '(nothing)'} |" for engine, text in flag.readings.items()]
        lines.append("")
    return "\n".join(lines) + "\n"


def to_json(document: Document) -> str:
    data = {"title": document.title, "source": document.source, "version": __version__,
            "engines": {n: {"version": r.version, "seconds": r.seconds, "problem": r.problem}
                        for n, r in document.engines.items()},
            "pages": [asdict(p) for p in document.pages], "flags": [asdict(f) for f in document.flags]}
    return json.dumps(data, ensure_ascii=False, indent=1)


def write(document: Document, folder: Path, stem: str, marks: bool = True) -> list[Path]:
    """NAME.md, NAME.review.md and NAME.json in `folder`, each written whole and then renamed into place."""
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for suffix, text in ((".md", to_markdown(document, marks)), (".review.md", to_review(document)),
                         (".json", to_json(document))):
        target = folder / f"{stem}{suffix}"
        scratch = target.with_name(target.name + ".part")
        scratch.write_text(text, encoding="utf-8")
        scratch.replace(target)
        written.append(target)
    return written
