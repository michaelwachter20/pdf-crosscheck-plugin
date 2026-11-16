"""Pages as pictures, for the OCR engines: rendered once per reading into the work folder, shared by every engine.

300 dpi, greyscale: what OCR engines are tuned for. A scanned page rendered at 300 dpi is the scan itself, resampled
to that size; a text page becomes the picture OCR would have seen had it been printed and scanned.

**Straightening.** A scanned page (pdfinfo kind "scan") is straightened before any engine sees it: its tilt is
measured (the `deskew` package, on a small copy, quick) and, between STRAIGHTEN_MIN and STRAIGHTEN_MAX degrees, the
picture is turned back. Every OCR engine then reads the same straight page, so their words line up. A text or mixed
page is never turned: its OCR words must sit where the text layer's do. Without the package the page is left as is.

**Faded pages.** A scanned page whose darkest ink is a light grey (a faded photocopy: its darkest pixels lighter than
FADED_INK) is cleaned before any engine sees it (`clean_faded`): specks smoothed, the paper's own shade divided out,
the contrast stretched, and the greys pushed toward black. On a made-up faded photocopy that took Tesseract from 58%
to 77% of the right words and Windows OCR from 27% to 58%. Only faded pages: on a JPEG-blotched or low-resolution copy
whose ink is black, the same cleanup made the neural readers worse (RapidOCR lost 3 to 5 points), so those are read as
scanned. A blank page (nothing darker than the paper) is left alone too. A cleaned page leaves a marker beside its
picture (`cleaned`), for an engine that reads the PDF itself rather than the picture (OCRmyPDF).
"""

from __future__ import annotations

import json
from pathlib import Path

DPI = 300
STRAIGHTEN_MIN, STRAIGHTEN_MAX = 0.2, 10.0      # degrees
# A scan is faded when its darkest pixels (the darkest 0.2%) are lighter than FADED_INK and darker than PAPER. Black ink
# scanned, even blotched by JPEG or greyed by a dull scanner, has them at 100 or darker; a faded photocopy at 170-190.
FADED_INK, PAPER = 140, 235
BACKGROUND_MM = 5.0                             # wider than a bold heading's strokes, so letters aren't paper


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


def darkest(image) -> float:
    """The grey of the darkest 0.2% of the picture's pixels (0 black, 255 white): how dark its ink gets."""
    import numpy as np

    return float(np.percentile(np.asarray(image), 0.2))


def is_faded(image) -> bool:
    """True for a page whose ink is a light grey all over (see FADED_INK).

    >>> from PIL import Image, ImageDraw
    >>> page = Image.new("L", (400, 200), 255)
    >>> ImageDraw.Draw(page).rectangle((50, 50, 150, 100), fill=180)
    >>> is_faded(page), is_faded(Image.new("L", (400, 200), 255))
    (True, False)
    >>> ImageDraw.Draw(page).rectangle((200, 50, 300, 100), fill=20)
    >>> is_faded(page)
    False
    """
    return FADED_INK < darkest(image) < PAPER


def clean_faded(image):
    """A faded page made black on white: a 3-pixel median smooths the copier's specks; the paper's shade (its
    background: the lightest grey around each point, over BACKGROUND_MM, worked out on a quarter-size copy so it's
    quick) is divided out, so the paper is white everywhere; then the greys are stretched from the darkest to the
    lightest and pushed toward black (a power of 1.5), so a faint stroke is dark enough to read.

    >>> from PIL import Image, ImageDraw
    >>> page = Image.new("L", (400, 200), 240)
    >>> ImageDraw.Draw(page).rectangle((50, 50, 60, 120), fill=185)
    >>> clean = clean_faded(page)
    >>> clean.getpixel((55, 80)) < 40, clean.getpixel((300, 150)) > 245
    (True, True)
    """
    import numpy as np
    from PIL import Image, ImageFilter

    smooth = image.filter(ImageFilter.MedianFilter(3))
    quarter = smooth.resize((max(1, smooth.width // 4), max(1, smooth.height // 4)), Image.BILINEAR)
    size = int(BACKGROUND_MM / 25.4 * DPI / 4) | 1             # odd, as a rank filter needs
    paper = quarter.filter(ImageFilter.MaxFilter(size)).filter(ImageFilter.MinFilter(size))
    paper = np.asarray(paper.resize(smooth.size, Image.BILINEAR), dtype=np.float32)
    flat = np.clip(np.asarray(smooth, dtype=np.float32) / np.maximum(paper, 1.0), 0.0, 1.0)
    low, high = np.percentile(flat, (0.5, 99.5))
    if high - low < 0.04:
        return image
    flat = np.clip((flat - low) / (high - low), 0.0, 1.0) ** 1.5
    return Image.fromarray((flat * 255).astype(np.uint8), "L")


def cleaned(work: Path, number: int) -> bool:
    """True when the page's picture in work/pages was cleaned as faded (see above)."""
    return (work / "pages" / f"p{number:04d}.faded").is_file()


def page_image(pdf: Path, number: int, work: Path) -> Path:
    """The page's PNG in work/pages (made the first time it's asked for; a scan straightened, and cleaned when it's
    faded, see above)."""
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
        if is_faded(image):
            image = clean_faded(image)
            # Written before the picture, so whoever finds the picture finds the marker too.
            target.with_suffix(".faded").write_bytes(b"")
    scratch = target.with_suffix(".part.png")
    image.save(scratch)
    scratch.replace(target)
    return target


def to_points(pixels: float) -> float:
    """A length in the rendered picture, in PDF points, as a plain float (engines hand numpy numbers, which JSON
    can't write)."""
    return round(float(pixels) * 72 / DPI, 2)
