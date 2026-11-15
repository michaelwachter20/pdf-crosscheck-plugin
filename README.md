# PDF Crosscheck Plugin

Reads a PDF with every PDF reader and OCR engine that fits the computer, one at a time, lines their readings up word
by word, votes, and writes the PDF as Markdown: headings, paragraphs, tables, pictures with their captions and the text
in them. A second file, the review, lists every place the readers disagreed, what each one read, and what was chosen.
Nothing is sent anywhere: every engine runs on this computer.

It is a plug-in for Project Analyzer, and works alone from the command line too.

```bash
python -m pdf_crosscheck read "D:\Specs\Elm Street Drainage.pdf" --out "D:\Reading"
python -m pdf_crosscheck engines
```

## What comes out

- **`NAME.md`**: the document. A word the readers didn't agree on carries a mark, `[?3]`, the number of its entry in
  the review. `--no-marks` leaves the marks out.
- **`NAME.review.md`**: each engine and how it did; each page, what kind it is, who voted on it and how much they
  agreed; and every disagreement, with the words around it and each engine's reading.
- **`NAME.json`**: all of it as data (Project Analyzer stores it into a job).

## How the cross-check works

1. **Each page is sorted** (`pdfinfo.py`): a real text layer, a scan, or text with pictures. A text layer that is mostly
   unreadable (a font without a character map) counts as a scan.
2. **Every engine reads**, one at a time, in a process of its own with a memory cap, from a copy of the PDF in the
   temporary folder. A reading is kept (by the PDF's fingerprint and the engine's version), so stopping half way or
   reading again costs nothing.
3. **The words are lined up**: readers that know where their words are are put in the same order, line by line; then
   each is matched against the reader that gives the page its structure.
4. **Each piece is voted on.** Readers built on the same engine vote once, as a *family* (pdfplumber is built on
   pdfminer, so they're one vote). On a text page the text-layer readers carry the vote and OCR counts lightly: it
   can't outvote a clean text layer, but it decides when the text layer is broken. On a scan only OCR votes. Spacing
   differences don't count (`12 + 50` is `12+50`).
5. **Important words need a stronger majority**: anything with a digit (stations, elevations, sizes, RFI numbers,
   dates), units and signs, and words like *not*, *shall*, *min*. With two families they must agree; with three, one
   dissent is marked; with four or more, one odd reading is outvoted.
6. **Never a quiet guess**: whatever didn't reach its majority is chosen by the vote and marked.

## Engines

| Engine | Family | Kind | Here now |
|---|---|---|---|
| pdfplumber | pdfminer | text layer, tables, font sizes | yes |
| pdfminer.six | pdfminer | text layer | yes |
| PDFium (pypdfium2) | pdfium | text layer | yes |
| PdfCraft text | pdfcraft | text layer | when ArtCraft's PdfCraft is installed |
| Tesseract | tesseract | OCR | when Tesseract is installed |
| PdfCraft OCR | pdfcraft-ocr | OCR | when ArtCraft's PdfCraft is installed |

Planned, each installed only after a yes with its download size:

- **Phase 1 (fits a 7 GB laptop):** Windows' own OCR, docTR (OnnxTR), PaddleOCR's models (RapidOCR), EasyOCR,
  OCRmyPDF (with Ghostscript), Poppler `pdftotext`, pypdf, PyMuPDF, OpenDataLoader PDF (Java), LiteParse and pdf2md
  (Node), Camelot, Tabula and img2table for tables, deskew and page-dewarp for book scans, Florence-2 for describing
  pictures.
- **Phase 2 (a 96 GB, CPU-only PC):** Docling, MinerU (pipeline and its 1.2B model), granite-docling, PaddleOCR-VL
  and PP-StructureV3.
- **Left out:** Marker and Surya (their model license needs a paid license for larger companies), olmOCR (a 7B model,
  minutes a page without a strong graphics card), TurboOCR (needs an NVIDIA card and Linux), Novalad (no released
  code), paperless-ngx (a document server running OCRmyPDF), Umi-OCR (PaddleOCR's engine again), Pandoc (doesn't read
  PDFs; may be used to turn the Markdown into Word).

## Known limits (0.1.0)

- Columns are read across the page, line by line; tables are found on text pages only (ruled tables); a picture is
  described by its size, caption and the text in it. Phases 1 and 2 add layout, scanned tables and descriptions.
- With two OCR engines a scan's every disagreement is a tie, so it's marked: more engines turn ties into majorities.
- Heading levels on scans follow OCR's measure of the text, which varies from page to page.

## Installing

As a Project Analyzer plug-in: *Plug-ins > Install a plug-in*, then *Set up a plug-in* (it downloads pdfplumber,
pypdfium2 and Pillow into a Python of its own, after a yes). Alone:

```bash
python -m venv .venv
```

```bash
.venv\Scripts\python -m pip install -e .
```

## Tests

```bash
python -m unittest discover -s tests -t tests
```

The tests make their own PDFs (`tests/makepdf.py`): a made-up two-page specification with a ruled table and a picture,
and a "scanned" copy of it (tilted, blurred, speckled). The born-digital one must come out word for word with no
disagreement; on the scan, every important word in the output that isn't the right answer must carry a mark.
