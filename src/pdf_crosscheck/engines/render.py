"""Pages as pictures, for the OCR engines: rendered once per reading into the work folder, shared by every engine.

300 dpi, greyscale: what OCR engines are tuned for. A scanned page rendered at 300 dpi is the scan itself, resampled
to that size; a text page becomes the picture OCR would have seen had it been printed and scanned.

**Straightening.** A scanned page (pdfinfo kind "scan") is straightened before any engine sees it: its tilt is
measured (the `deskew` package, on a small copy, quick) and, between STRAIGHTEN_MIN and STRAIGHTEN_MAX degrees, the
picture is turned back. Every OCR engine then reads the same straight page, so their words line up. A text or mixed
page is never turned: its OCR words must sit where the text layer's do. Without the package the page is left as is.
"""

from __future__ import annotations

import json
from pathlib import Path

DPI = 300
STRAIGHTEN_MIN, STRAIGHTEN_MAX = 0.2, 10.0      # degrees


def _kind(work: Path, number: int) -> str:
    try:
        infos = json.loads((work / "pages.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    return next((i.get("kind", "") for i in infos if i.get("page") == number), "")


def tilt(image) -> float:
    """The page's tilt in degrees (0.0 when it can't be measured), from a copy about 1000 pixels wide."""
    try:
        import numpy as np
        from deskew import determine_skew
    except ImportError:
        return 0.0
    small = image.copy()
    small.thumbnail((1000, 1000))
    angle = determine_skew(np.asarray(small.convert("L")))
    return float(angle) if angle is not None else 0.0


def page_image(pdf: Path, number: int, work: Path) -> Path:
    """The page's PNG in work/pages (made the first time it's asked for; a scan straightened, see above)."""
    target = work / "pages" / f"p{number:04d}.png"
    if target.is_file():
        return target
    import pypdfium2 as pdfium

    target.parent.mkdir(parents=True, exist_ok=True)
    doc = pdfium.PdfDocument(str(pdf))
    try:
        page = doc[number - 1]
        image = page.render(scale=DPI / 72, grayscale=True).to_pil().convert("L")
        page.close()
    finally:
        doc.close()
    if _kind(work, number) == "scan":
        angle = tilt(image)
        if STRAIGHTEN_MIN <= abs(angle) <= STRAIGHTEN_MAX:
            from PIL import Image

            image = image.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=255)
    scratch = target.with_suffix(".part.png")
    image.save(scratch)
    scratch.replace(target)
    return target


def to_points(pixels: float) -> float:
    """A length in the rendered picture, in PDF points, as a plain float (engines hand numpy numbers, which JSON
    can't write)."""
    return round(float(pixels) * 72 / DPI, 2)
