"""A page's boxes, from the PDF's own coordinates to where they are on the page as it's shown.

A PDF counts from the bottom left of a sheet that may start anywhere (a MediaBox of 100 50 712 842), before the page
is turned (/Rotate: a landscape drawing stored on a portrait sheet). Every box in this plug-in counts from the top left
of the page as a viewer shows it. PDFium gives the first kind; these turn it into the second. pdfplumber turns pages
itself, but counts from its own `bbox`, not from the sheet's corner.
"""

from __future__ import annotations

Four = tuple[float, float, float, float]


def tidy(box) -> Four:
    """A box with its corners in order (a PDF may give any two opposite ones)."""
    x0, y0, x1, y1 = (float(v) for v in box)
    return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)


def on_sheet(box, media, turn: int) -> Four:
    """`box` (left, bottom, right, top, as the PDF counts) from the top left corner of the sheet `media` shown turned
    `turn` degrees clockwise: (x0, top, x1, bottom).

    >>> on_sheet((300, 500, 350, 520), (0, 0, 612, 792), 0)
    (300.0, 272.0, 350.0, 292.0)
    >>> on_sheet((300, 500, 350, 520), (0, 0, 612, 792), 90)
    (500.0, 300.0, 520.0, 350.0)
    >>> on_sheet((300, 500, 350, 520), (100, 50, 712, 842), 270)
    (322.0, 362.0, 342.0, 412.0)
    """
    x0, y0, x1, y1 = tidy(box)
    left, bottom, right, top = tidy(media)
    turn = int(turn or 0) % 360
    if turn == 90:
        return y0 - bottom, x0 - left, y1 - bottom, x1 - left
    if turn == 180:
        return right - x1, y0 - bottom, right - x0, y1 - bottom
    if turn == 270:
        return top - y1, right - x1, top - y0, right - x0
    return x0 - left, top - y1, x1 - left, top - y0


def size(media, turn: int) -> tuple[float, float]:
    """The width and height of a sheet as shown.

    >>> size((100, 50, 712, 842), 90)
    (792.0, 612.0)
    """
    _x, _y, width, height = on_sheet(media, media, turn)
    return width, height
