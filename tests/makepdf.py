"""Made-up PDFs whose right answer is known, for testing: a small PDF writer (standard fonts, lines, a JPEG picture;
no package needed), the made-up "Elm Street Drainage" pages, and a "scanned" copy of any PDF (rendered, tilted,
blurred and speckled like a photocopy, saved as pictures only).

Everything here is invented; nothing comes from a real job.

    python tests/makepdf.py OUT_FOLDER      writes elm-street.pdf and elm-street-scan.pdf there, to look at
"""

from __future__ import annotations

import io
import random
import sys
from pathlib import Path

WIDTH, HEIGHT = 612.0, 792.0     # US Letter, in points


def _escape(text: str) -> bytes:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)").encode("cp1252")


class Page:
    """One page: text, lines and pictures placed with top-left coordinates (as the readers report them)."""

    def __init__(self, width: float = WIDTH, height: float = HEIGHT, margin: float = 0.0):
        """`margin` > 0 makes a printer's sheet: the page (`width` x `height`) sits that far in from the sheet's
        edges as its crop box, and everything is placed on it as on a plain page. outside() writes in the margin."""
        self.margin = margin
        self.width, self.height = width + 2 * margin, height + 2 * margin
        self.ops: list[bytes] = []
        self.images: list[bytes] = []
        self.words: list[str] = []         # the text, in reading order: the right answer
        self.picture_words: list[str] = []

    def text(self, x: float, top: float, text: str, size: float = 11, bold: bool = False) -> float:
        """Write one line; returns the top of the next line."""
        x, top = x + self.margin, top + self.margin
        baseline = self.height - (top + size * 0.8)
        font = "F2" if bold else "F1"
        self.ops.append(b"BT /" + font.encode() + b" %.2f Tf %.2f %.2f Td (" % (size, x, baseline)
                        + _escape(text) + b") Tj ET")
        self.words += text.split()
        return top + size * 1.45

    def outside(self, text: str) -> None:
        """A printer's note in the sheet's bottom margin, outside the page (not part of the right answer)."""
        self.ops.append(b"BT /F1 6.00 Tf 10.00 4.00 Td (" + _escape(text) + b") Tj ET")

    def line(self, x0: float, y0: float, x1: float, y1: float, width: float = 0.8) -> None:
        m = self.margin
        self.ops.append(b"%.2f w %.2f %.2f m %.2f %.2f l S" % (width, x0 + m, self.height - y0 - m, x1 + m,
                                                                 self.height - y1 - m))

    def picture(self, image, x: float, top: float, w: float, h: float, words: list[str] = ()) -> None:
        """A picture (PIL image) placed in the box; `words` is the text drawn in it, the right answer for its OCR."""
        data = io.BytesIO()
        image.convert("L").save(data, format="JPEG", quality=92)
        self.images.append(b"%d %d" % image.size + b"|" + data.getvalue())
        name = f"Im{len(self.images)}".encode()
        self.ops.append(b"q %.2f 0 0 %.2f %.2f %.2f cm /" % (w, h, x + self.margin, self.height - top - h - self.margin)
                        + name + b" Do Q")
        self.picture_words += list(words)

    def table(self, x: float, top: float, widths: list[float], rows: list[list[str]], row_height: float = 18) -> float:
        """A ruled table; returns the top below it."""
        right = x + sum(widths)
        for r, row in enumerate(rows):
            y = top + r * row_height
            self.line(x, y, right, y)
            cx = x
            for c, (cell, w) in enumerate(zip(row, widths)):
                self.text(cx + 4, y + 4, cell, 10, bold=(r == 0))
                cx += w
        bottom = top + len(rows) * row_height
        self.line(x, bottom, right, bottom)
        cx = x
        for w in [0] + widths:
            cx += w
            self.line(cx, top, cx, bottom)
        return bottom + 14


def write(pages: list[Page], path: Path, title: str = "") -> Path:
    """The pages as a PDF file (fonts Helvetica and Helvetica-Bold, WinAnsi encoding)."""
    objects: list[bytes] = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog = add(b"")
    pages_obj = add(b"")
    font1 = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    font2 = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")
    kids = []
    for page in pages:
        xobjects = []
        for i, blob in enumerate(page.images, start=1):
            size, data = blob.split(b"|", 1)
            w, h = size.split()
            obj = add(b"<< /Type /XObject /Subtype /Image /Width " + w + b" /Height " + h
                      + b" /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /DCTDecode /Length %d >>\nstream\n"
                      % len(data) + data + b"\nendstream")
            xobjects.append(b"/Im%d %d 0 R" % (i, obj))
        content = b"\n".join(page.ops)
        stream = add(b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream")
        resources = b"<< /Font << /F1 %d 0 R /F2 %d 0 R >>" % (font1, font2)
        if xobjects:
            resources += b" /XObject << " + b" ".join(xobjects) + b" >>"
        resources += b" >>"
        crop = (b" /CropBox [%.2f %.2f %.2f %.2f]" % (page.margin, page.margin, page.width - page.margin,
                                                       page.height - page.margin)) if page.margin else b""
        kids.append(add(b"<< /Type /Page /Parent %d 0 R /MediaBox [0 0 %.2f %.2f]" % (
            pages_obj, page.width, page.height) + crop + b" /Resources " + resources + b" /Contents %d 0 R >>" % stream))
    objects[catalog - 1] = b"<< /Type /Catalog /Pages %d 0 R >>" % pages_obj
    objects[pages_obj - 1] = (b"<< /Type /Pages /Kids [" + b" ".join(b"%d 0 R" % k for k in kids)
                              + b"] /Count %d >>" % len(kids))
    info = add(b"<< /Title (" + _escape(title) + b") /Producer (pdf-crosscheck tests) >>") if title else None
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root %d 0 R" % (len(objects) + 1, catalog)
    out += (b" /Info %d 0 R" % info if info else b"") + b" >>\nstartxref\n%d\n%%%%EOF\n" % xref
    path.write_bytes(bytes(out))
    return path


def _detail_picture():
    """A made-up manhole detail: shapes and two labels, the labels being the picture's own text."""
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("L", (900, 520), 255)
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arialbd.ttf", 54)
    except OSError:
        font = ImageFont.load_default()
    draw.rectangle((120, 150, 420, 460), outline=0, width=6)
    draw.ellipse((520, 180, 800, 460), outline=0, width=6)
    draw.line((420, 320, 520, 320), fill=0, width=6)
    draw.text((140, 40), "MH-3 DETAIL", fill=0, font=font)
    return image, ["MH-3", "DETAIL"]


def elm_street(path: Path, margin: float = 0.0) -> tuple[Path, list[list[str]], list[str]]:
    """The made-up two-page specification: (the PDF, each page's words in reading order, the picture's words).

    Page 1: a title, two headings, a paragraph full of important words (stations, elevations, sizes, "not"), a ruled
    table, a picture with a caption. Page 2: notes with names, a date and more numbers."""
    one = Page(margin=margin)
    top = one.text(72, 60, "Elm Street Drainage Improvements", 20, bold=True) + 6
    top = one.text(72, top, "1. Storm Sewer", 14, bold=True)
    for line in ['Install 24" RCP Class III from MH-3 at STA 12+50 to MH-4 at STA 13+75.',
                 "The invert at MH-3 shall be EL 101.25 and the minimum slope is 0.50%.",
                 "The contractor shall not backfill until the inspector approves the bedding.",
                 "See RFI 12 and CO 4 for the revised alignment near Quarry Road."]:
        top = one.text(72, top, line)
    top = one.text(72, top + 8, "2. Structure Schedule", 14, bold=True)
    top = one.table(72, top + 2, [110, 90, 90, 90], [["Structure", "Station", "Rim", "Invert"],
                                                     ["MH-3", "12+50", "108.40", "101.25"],
                                                     ["MH-4", "13+75", "107.95", "100.62"],
                                                     ["CB-21", "14+10", "106.80", "103.15"]])
    image, picture_words = _detail_picture()
    one.picture(image, 72, top + 4, 300, 173, picture_words)
    one.text(72, top + 186, "Figure 1: Manhole MH-3 detail", 10)
    two = Page(margin=margin)
    top = two.text(72, 60, "3. Notes", 14, bold=True)
    for line in ["Notes by John Smith and Robin Lee, revised 10/14/2026.",
                 'Pipe bedding: 6" min. crushed stone, compacted to 95%.',
                 "Do not place concrete when the air temperature is below 40 F.",
                 "Cleanout CO-2 at STA 15+20 replaces the inlet shown on sheet C-101."]:
        top = two.text(72, top, line)
    if margin:
        for page in (one, two):
            page.outside("ELM_STREET_SPEC.indd 10/14/2026 8:14")
    write([one, two], path, "Elm Street Drainage Improvements")
    return path, [one.words, two.words], picture_words


def scanned(pdf: Path, path: Path, dpi: int = 200, seed: int = 7, tilt: float = 0.8) -> Path:
    """A photocopy-like copy of `pdf`: each page rendered, tilted by `tilt` degrees, blurred a little, speckled, and
    saved as pictures only (no text layer), the same size in points."""
    import pypdfium2 as pdfium
    from PIL import Image, ImageFilter

    rng = random.Random(seed)
    doc = pdfium.PdfDocument(str(pdf))
    pages = []
    try:
        for page in doc:
            image = page.render(scale=dpi / 72, grayscale=True).to_pil().convert("L")
            image = image.rotate(tilt, resample=Image.BICUBIC, expand=False, fillcolor=255)
            image = image.filter(ImageFilter.GaussianBlur(0.7))
            pixels = image.load()
            for _ in range(image.width * image.height // 900):
                x, y = rng.randrange(image.width), rng.randrange(image.height)
                pixels[x, y] = 0 if rng.random() < 0.5 else 255
            pages.append(image)
    finally:
        doc.close()
    pages[0].save(path, save_all=True, append_images=pages[1:], resolution=dpi)
    return path


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    folder.mkdir(parents=True, exist_ok=True)
    made, words, picture = elm_street(folder / "elm-street.pdf")
    scanned(made, folder / "elm-street-scan.pdf")
    print(f"Wrote {made} ({sum(len(w) for w in words)} words) and its scanned copy.")
