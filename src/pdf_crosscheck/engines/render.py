"""Pages as pictures, for the OCR engines: rendered once per reading into the work folder, shared by every engine.

300 dpi, greyscale: what OCR engines are tuned for. A scanned page rendered at 300 dpi is the scan itself, resampled
to that size; a text page becomes the picture OCR would have seen had it been printed and scanned.
"""

from __future__ import annotations

from pathlib import Path

DPI = 300


def page_image(pdf: Path, number: int, work: Path) -> Path:
    """The page's PNG in work/pages (made the first time it's asked for)."""
    target = work / "pages" / f"p{number:04d}.png"
    if target.is_file():
        return target
    import pypdfium2 as pdfium

    target.parent.mkdir(parents=True, exist_ok=True)
    doc = pdfium.PdfDocument(str(pdf))
    try:
        page = doc[number - 1]
        image = page.render(scale=DPI / 72, grayscale=True).to_pil()
        scratch = target.with_suffix(".part.png")
        image.save(scratch)
        scratch.replace(target)
        page.close()
    finally:
        doc.close()
    return target


def to_points(pixels: float) -> float:
    """A length in the rendered picture, in PDF points."""
    return round(pixels * 72 / DPI, 2)
