"""A made-up bench: three pages of an invented technical memo, written as a clean PDF and as a dozen kinds of bad copy,
each with its right answer beside it, for `python -m pdf_crosscheck bench`.

    python tests/makebench.py [FOLDER]     default: Documents\\PDF Crosscheck\\Bench Made (never inside the repository)

The right answer is written from the same lists that draw the pages, so it is exact: no one has to read a page to
know what it says. The pages hold what real job PDFs hold and engines get wrong: degrees, minutes and seconds,
plus-or-minus, fractions, less-or-equal, micro, squared and cubed, Greek letters, accented names, curly quotes and
dashes, stations and elevations, a ruled table, two columns, white on black, light grey, 6-point print, text turned
90 degrees in the margin and a stamp turned 30 degrees.

The copies (NAME: what it tests):
    born            the PDF as written: a clean text layer
    scan-300-q90    a good scan: 300 dpi, grey, JPEG quality 90
    scan-200-tilt   200 dpi, turned 1.5 degrees, JPEG quality 60
    jpeg-q20        150 dpi, JPEG quality 20: blocky edges
    jpeg-q8         150 dpi, JPEG quality 8: badly blocky
    low-100dpi      100 dpi, JPEG quality 50: small letters a few pixels tall
    fax-g4          black and white only, 200 dpi, CCITT Group 4 (a fax or an office scanner's smallest setting)
    photocopy       faint, blurred and speckled, turned -0.7 degrees, JPEG quality 40
    sideways        each page scanned turned a quarter, so the text runs up the page
    phone-photo     colour, a perspective tilt and uneven light, as a phone photographs a page, JPEG quality 50
    pdfcraft-made   the 150 dpi pages made into a PDF by PdfCraft (convert, optimize at quality 30)
    ocr-layer       jpeg-q20 with an OCR layer hidden in it by PdfCraft, as a scanner saves one

Needs PyMuPDF, pypdfium2, Pillow, numpy, OpenCV and img2pdf (all in the plug-in's Python), Windows' own fonts, and
PdfCraft for the last two copies (they're left out without it). Everything here is invented; nothing comes from a job.
"""

from __future__ import annotations

import io
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

WIDTH, HEIGHT = 612.0, 792.0     # US Letter, in points
FONTS = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
FACES = {"sans": "arial.ttf", "sansb": "arialbd.ttf", "serif": "times.ttf", "serifb": "timesbd.ttf",
         "serifi": "timesi.ttf", "cal": "calibri.ttf", "mono": "cour.ttf"}


def find_pdfcraft() -> Path | None:
    """PdfCraft's command-line program, found as the plug-in finds it (programs.py: Program Files, where the ArtCraft
    apps move between "PdfCraft" and "ArtCraft\\PdfCraft", a folder of the person's own through Windows' App Paths,
    Project Analyzer's saved folder). It was a fixed path, so once ArtCraft moved it the two PdfCraft copies were
    quietly left out."""
    import setup_path  # noqa: F401 - the package in src/
    from pdf_crosscheck import programs

    found = programs.find("pdfcraft")
    if not found:
        return None
    cli = found if found.name.lower() == "pdfcraft-cli.exe" else found.with_name("pdfcraft-cli.exe")
    return cli if cli.is_file() else None


PDFCRAFT = find_pdfcraft()


class Writer:
    """Draws onto a PyMuPDF page and keeps the page's right answer, in reading order, as it goes. Text in the margin
    or turned (`aside`) is read after the page's body, which is where a person reading the page takes it in."""

    def __init__(self, doc):
        self.doc, self.truth, self.page, self.body, self.asides = doc, [], None, [], []

    def new_page(self):
        self.finish_page()
        self.page = self.doc.new_page(width=WIDTH, height=HEIGHT)
        for name, file in FACES.items():
            self.page.insert_font(fontname=name, fontfile=str(FONTS / file))

    def finish_page(self):
        if self.page is not None:
            self.truth.append("\n".join(self.body + self.asides))
        self.body, self.asides = [], []

    def box(self, rect, text, face="serif", size=10.5, color=(0, 0, 0), align=0, aside=False):
        """Text wrapped into `rect` (x0, y0, x1, y1); it must fit."""
        import pymupdf

        rect = (*rect[:3], max(rect[3], rect[1] + size * 1.8))   # room for one line at least
        left = self.page.insert_textbox(pymupdf.Rect(*rect), text, fontname=face, fontsize=size, color=color,
                                        align=align, lineheight=1.2)
        if left < 0:
            raise ValueError(f"doesn't fit ({left:.0f} pt short): {text[:40]!r}")
        (self.asides if aside else self.body).append(text)
        return rect[1] + (rect[3] - rect[1]) - left       # where the text ended

    def turned(self, point, text, angle, face="sansb", size=9, color=(0, 0, 0), frame=False):
        """Text turned `angle` degrees about `point` (counterclockwise on the page), read after the body."""
        import pymupdf

        turn = (pymupdf.Point(*point), pymupdf.Matrix(angle))
        width = pymupdf.get_text_length(text, fontname="helv", fontsize=size) * 1.05
        if frame:
            self.page.draw_rect(pymupdf.Rect(point[0] - 6, point[1] - size - 4, point[0] + width + 6, point[1] + 6),
                                color=color, width=1.5, morph=turn)
        self.page.insert_text(pymupdf.Point(*point), text, fontname=face, fontsize=size, color=color, morph=turn)
        self.asides.append(text)

    def table(self, x, y, widths, rows, size=8.5):
        """A ruled table, the first row its header in bold; read row by row."""
        import pymupdf

        height = size * 2.0
        right = x + sum(widths)
        for r, row in enumerate(rows):
            top = y + r * height
            for c, cell in enumerate(row):
                left = x + sum(widths[:c])
                self.page.insert_text(pymupdf.Point(left + 4, top + height * 0.68), cell,
                                      fontname="sansb" if r == 0 else "sans", fontsize=size)
            self.body.append(" ".join(row))
        bottom = y + len(rows) * height
        for r in range(len(rows) + 1):
            self.page.draw_line((x, y + r * height), (right, y + r * height), width=0.6)
        for c in range(len(widths) + 1):
            edge = x + sum(widths[:c])
            self.page.draw_line((edge, y), (edge, bottom), width=0.6)
        return bottom


def memo(path: Path) -> list[str]:
    """Writes the three-page memo to `path`; returns each page's right answer."""
    import pymupdf

    doc = pymupdf.open()
    w = Writer(doc)

    # Page 1: a memo's first page, set in Times, with the characters engines most often misread.
    w.new_page()
    w.box((72, 60, 540, 84), "Elm Street Drainage Improvements", face="sansb", size=18)
    w.box((72, 88, 540, 104), "Technical Memorandum No. 7 \u2014 Storm Sewer Design", face="sans", size=12)
    w.box((72, 108, 540, 122), "Prepared by Robin Lee, P.E. \u00b7 Reviewed by Jos\u00e9 N\u00fa\u00f1ez \u00b7 "
          "March 14, 2025", face="serifi", size=10)
    w.page.draw_line((72, 128), (540, 128), width=0.8)
    w.box((72, 138, 540, 154), "1. Purpose", face="serifb", size=12.5)
    end = w.box((72, 156, 540, 236), "This memorandum sets the pipe sizes, slopes and inverts for the storm sewer "
                "between MH-3 and MH-7 on Elm Street (Sta. 10+00 to 14+25). Design storm: 10-year, 60-minute; "
                "intensity i = 3.2 in/hr; runoff coefficient C = 0.80; drainage area A = 4.75 ac. Peak flow "
                "Q = CiA = 12.16 cfs, carried by 1,140 LF of pipe.")
    w.box((72, end + 10, 540, end + 26), "2. Criteria", face="serifb", size=12.5)
    y = end + 30
    for line in ("\u2022 Minimum velocity 2.5 ft/s; maximum 15 ft/s.",
                 "\u2022 Minimum cover 3\u2032-0\u2033 over the pipe crown; \u2265 4\u2032-0\u2033 under pavement.",
                 "\u2022 Slope \u2264 5.0% unless anchored; tolerance \u00b10.02 ft on inverts.",
                 "\u2022 Pipe: 18\u2033 RCP Class III (ASTM C76); joints per \u00a7 02630 \u00b6 3.4.",
                 "\u2022 Bedding: \u00be\u2033 crushed stone, 6\u2033 min.; compaction \u2265 95% (AASHTO T-180).",
                 "\u2022 Trench width: pipe O.D. + 2 \u00d7 12\u2033; \u00bd\u2033 joint gap at most."):
        w.box((84, y, 540, y + 16), line, size=10.5)
        y += 17
    w.box((72, y + 8, 540, y + 24), "3. Notes", face="serifb", size=12.5)
    end = w.box((72, y + 26, 540, y + 120), "Temperatures below 40\u00b0F require cold-weather concreting. "
                "Concrete f\u2032c = 4,000 psi; w/c \u2264 0.45. Crack widths > 0.3 mm (300 \u00b5m) shall be "
                "repaired. Quantities: 1,250 ft\u00b2 of pavement; 85 yd\u00b3 of excavation; 2.4 m\u00b3 of grout. "
                "The contractor\u2019s \u201cas-built\u201d survey is due 14 days after the walk-through\u2026 "
                "not before.", face="serifi", size=10.5)
    w.box((72, 740, 540, 752), "Elm Street Drainage \u00b7 TM-7 \u00b7 Page 1 of 3", face="sans", size=7, align=1)
    w.turned((40, 600), "DRAFT FOR REVIEW \u2014 NOT FOR CONSTRUCTION", 90, size=9, color=(0.3, 0.3, 0.3))

    # Page 2: a ruled table of structures, survey control, and a turned stamp.
    w.new_page()
    w.box((72, 60, 540, 78), "4. Structure Schedule", face="serifb", size=13)
    end = w.table(72, 84, [58, 66, 58, 54, 54, 58, 66], [
        ["Structure", "Station", "Offset", "Rim El.", "Inv. In", "Inv. Out", "Pipe"],
        ["MH-3", "10+00.00", "12.0\u2032 RT", "108.42", "101.18", "100.98", "18\u2033 RCP"],
        ["MH-4", "11+15.50", "12.0\u2032 RT", "107.95", "100.40", "100.20", "18\u2033 RCP"],
        ["CB-5", "12+02.75", "18.5\u2032 LT", "107.31", "\u2014", "99.71", "15\u2033 HDPE"],
        ["MH-6", "13+40.00", "12.0\u2032 RT", "106.88", "99.02", "98.82", "24\u2033 RCP"],
        ["MH-7", "14+25.00", "0.0\u2032", "106.20", "98.47", "98.27", "24\u2033 RCP"]])
    w.box((72, end + 6, 540, end + 18), "Note: existing utilities are shown at their approximate locations.",
          face="sans", size=8, color=(0.55, 0.55, 0.55))
    w.box((72, end + 30, 540, end + 48), "5. Survey Control", face="serifb", size=13)
    y = end + 52
    for line in ("CP-101 N 512,384.27 E 1,204,876.53 El. 109.315 (NAD 83 / NAVD 88)",
                 "CP-102 N 512,611.90 E 1,205,140.08 El. 108.772",
                 "Bearing CP-101 to CP-102: N 49\u00b012\u203235\u2033 E, 348.96\u2032",
                 "Curve C-1: \u0394 = 12\u00b030\u203200\u2033, R = 500.00\u2032, L = 109.08\u2032, T = 54.76\u2032",
                 "Benchmark BM-2: chiseled square on the NE headwall, El. 104.06 \u00b1 0.01"):
        w.box((84, y, 540, y + 15), line, face="mono", size=9.5)
        y += 16
    w.box((72, y + 10, 540, y + 26), "6. Quantities", face="serifb", size=13)
    w.table(72, y + 30, [210, 70, 60, 80], [
        ["Item", "Quantity", "Unit", "Unit Price"],
        ["18\u2033 RCP Class III", "520", "LF", "$84.50"],
        ["24\u2033 RCP Class III", "620", "LF", "$112.00"],
        ["Precast manhole, 4\u2032 dia.", "4", "EA", "$4,850.00"],
        ["Crushed stone bedding", "85", "CY", "$46.25"]], size=9)
    w.box((72, 740, 540, 752), "Elm Street Drainage \u00b7 TM-7 \u00b7 Page 2 of 3", face="sans", size=7, align=1)
    w.turned((390, 700), "APPROVED AS NOTED", 30, size=14, color=(0.75, 0.1, 0.1), frame=True)
    w.turned((585, 300), "SCHEDULE CHECKED 03/14/2025 R.L.", 90, size=8)

    # Page 3: two columns in Calibri, a white-on-black bar, Greek and accents, 6-point print.
    w.new_page()
    w.page.draw_rect(pymupdf.Rect(72, 58, 540, 80), color=None, fill=(0.1, 0.1, 0.1))
    w.box((80, 62, 532, 78), "SECTION 7 \u2014 CONSTRUCTION SEQUENCE", face="sansb", size=12, color=(1, 1, 1))
    left = ("Phase 1 begins at the outfall and works upstream, so every new pipe drains as it is laid. The "
            "contractor shall keep one lane of Elm Street open at all times; flaggers are required when the "
            "trench is within 10 ft of traffic. Existing 12\u2033 clay pipe is removed only after the new run "
            "between MH-6 and MH-7 is tested and accepted. Office staff will efficiently log every fluid "
            "sample taken.")
    right = ("Phase 2 replaces the inlets on Quarry Road. Erosion control (silt fence and inlet protection) "
             "goes in first and stays until 70% of the disturbed area is stabilized. Turbidity shall not exceed "
             "29 NTU above background. Questions go to Robin Lee (robin.lee@example.com) or John Smith at "
             "(555) 012-3487; plans are posted at www.elm-street.example/tm7.")
    w.box((72, 92, 300, 330), left, face="cal", size=10.5)
    w.box((312, 92, 540, 330), right, face="cal", size=10.5)
    w.box((72, 342, 540, 358), "Statistics of the settlement readings", face="serifb", size=12)
    w.box((72, 360, 540, 420), "Mean settlement \u03bc = 0.42 in; \u03c3 = 0.08 in; \u03b1 = 0.05; "
          "\u03b2 = 1.2; \u03c0 \u2248 3.1416; the \u03bb factor is 0.85. Readings by Zo\u00eb M\u00fcller and "
          "Fran\u00e7ois L\u00e9vesque at the fa\u00e7ade of the pump station; settlement \u00f7 time gives "
          "\u00bc in per month.", face="serif", size=10.5)
    w.box((72, 430, 540, 470), "Parcel 05-1180-012-0040, Lot 18, Block B; easement recorded in Book 3127, "
          "Page 455. Fee $1,234.56 paid; 15% retainage held.", face="mono", size=9)
    w.box((72, 700, 540, 712), "Revision 2 \u2014 2025-03-14 \u2014 clarified the bedding depth and the "
          "turbidity limit.", face="sans", size=6)
    w.box((72, 740, 540, 752), "Elm Street Drainage \u00b7 TM-7 \u00b7 Page 3 of 3", face="sans", size=7, align=1)
    w.finish_page()
    doc.subset_fonts()
    doc.save(str(path), garbage=3, deflate=True)
    doc.close()
    return w.truth


# --- The bad copies --------------------------------------------------------------------------------------------------

def render(pdf: Path, dpi: int, color: bool = False) -> list:
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(pdf))
    try:
        return [page.render(scale=dpi / 72, grayscale=not color).to_pil().convert("RGB" if color else "L")
                for page in doc]
    finally:
        doc.close()


def speckle(image, rng: random.Random, every: int):
    pixels = image.load()
    for _ in range(image.width * image.height // every):
        x, y = rng.randrange(image.width), rng.randrange(image.height)
        pixels[x, y] = 0 if rng.random() < 0.5 else 255
    return image


def jpeg(image, quality: int) -> bytes:
    out = io.BytesIO()
    image.save(out, "JPEG", quality=quality)
    return out.getvalue()


def to_pdf(pictures: list[bytes], path: Path, size=(WIDTH, HEIGHT)) -> Path:
    """Pictures (JPEG or TIFF bytes, kept as they are) into a PDF of pages `size` points."""
    import img2pdf

    layout = img2pdf.get_layout_fun((img2pdf.in_to_pt(size[0] / 72), img2pdf.in_to_pt(size[1] / 72)))
    path.write_bytes(img2pdf.convert(pictures, layout_fun=layout))
    return path


def phone(image, rng: random.Random):
    """A phone's photo of the page: a little perspective, light falling off to one corner, a warm cast."""
    import cv2
    import numpy as np

    a = np.asarray(image).astype(np.float32)
    h, w = a.shape[:2]
    m = 0.03
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    moved = np.float32([[w * m, h * m * 0.5], [w * (1 - m * 0.4), 0], [w, h * (1 - m * 0.3)], [w * m * 0.6, h]])
    a = cv2.warpPerspective(a, cv2.getPerspectiveTransform(corners, moved), (w, h), borderValue=(235, 230, 220))
    yy, xx = np.mgrid[0:h, 0:w]
    light = 1.0 - 0.28 * ((xx / w) * 0.6 + (yy / h) * 0.4)
    a = a * light[..., None] * np.array([1.0, 0.97, 0.9])
    a = a + rng.gauss(0, 1) + np.random.default_rng(rng.randrange(10**6)).normal(0, 4, a.shape)
    from PIL import Image

    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def pdfcraft(*args: str) -> None:
    subprocess.run([str(PDFCRAFT), *args], check=True, capture_output=True, timeout=600)


def copies(born: Path, folder: Path, truth: str) -> list[Path]:
    """Writes every bad copy of `born` into `folder`, each with the right answer beside it."""
    from PIL import Image, ImageEnhance, ImageFilter

    rng = random.Random(11)
    made = []

    def keep(name: str, pictures: list[bytes], size=(WIDTH, HEIGHT)) -> Path:
        path = to_pdf(pictures, folder / f"{name}.pdf", size)
        made.append(path)
        return path

    keep("scan-300-q90", [jpeg(p, 90) for p in render(born, 300)])
    keep("scan-200-tilt", [jpeg(p.rotate(1.5, resample=Image.BICUBIC, fillcolor=255), 60) for p in render(born, 200)])
    q20 = keep("jpeg-q20", [jpeg(p, 20) for p in render(born, 150)])
    keep("jpeg-q8", [jpeg(p, 8) for p in render(born, 150)])
    keep("low-100dpi", [jpeg(p, 50) for p in render(born, 100)])
    fax = []
    for page in render(born, 200):
        bw = speckle(page.point(lambda v: 255 if v > 150 else 0).convert("L"), rng, 4000).convert("1")
        out = io.BytesIO()
        bw.save(out, "TIFF", compression="group4", dpi=(200, 200))
        fax.append(out.getvalue())
    keep("fax-g4", fax)
    faint = []
    for page in render(born, 200):
        page = ImageEnhance.Contrast(page).enhance(0.45)
        page = ImageEnhance.Brightness(page).enhance(1.25)
        page = page.rotate(-0.7, resample=Image.BICUBIC, fillcolor=245).filter(ImageFilter.GaussianBlur(1.0))
        faint.append(jpeg(speckle(page, rng, 1500), 40))
    keep("photocopy", faint)
    keep("sideways", [jpeg(p.rotate(90, expand=True), 60) for p in render(born, 200)], size=(HEIGHT, WIDTH))
    keep("phone-photo", [jpeg(phone(p, rng), 50) for p in render(born, 150, color=True)])

    if PDFCRAFT:
        with tempfile.TemporaryDirectory(prefix="makebench-") as work:
            work = Path(work)
            pictures = []
            for n, page in enumerate(render(born, 150), 1):
                pictures.append(work / f"page{n}.jpg")
                page.save(pictures[-1], "JPEG", quality=85)
            pdfcraft("batch", *map(str, pictures), "--steps", "convert,optimize", "--quality", "30",
                     "--out-dir", str(work / "pdf"))
            pdfcraft("combine", *[str(work / "pdf" / f"{p.stem}.pdf") for p in pictures],
                     "--out", str(folder / "pdfcraft-made.pdf"))
            made.append(folder / "pdfcraft-made.pdf")
            pdfcraft("batch", str(q20), "--steps", "ocr", "--out-dir", str(work / "ocr"))
            shutil.copyfile(work / "ocr" / q20.name, folder / "ocr-layer.pdf")
            made.append(folder / "ocr-layer.pdf")
    for path in made:
        path.with_suffix(".truth.txt").write_text(truth, encoding="utf-8")
    return made


def make(folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    born = folder / "born.pdf"
    truth = "\n\n".join(memo(born)) + "\n"
    born.with_suffix(".truth.txt").write_text(truth, encoding="utf-8")
    return [born, *copies(born, folder, truth)]


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Documents" / "PDF Crosscheck" / "Bench Made"
    if Path(__file__).resolve().parent.parent in [target.resolve(), *target.resolve().parents]:
        sys.exit("Not inside the repository: the bench's readings and right answers stay outside it.")
    if not PDFCRAFT:
        print("PdfCraft isn't installed (or its pdfcraft-cli.exe isn't beside it): pdfcraft-made and ocr-layer are "
              "left out", file=sys.stderr)
    for path in make(target):
        print(path)
