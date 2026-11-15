# Changelog

## v0.1.0 (unreleased)

The cross-check itself, with the engines already on the reference PC (nothing to download).

- Six engines in five families: pdfplumber and pdfminer.six (one family), PDFium, PdfCraft's text, Tesseract and
  PdfCraft's OCR (given an image-only copy, so its vote is its OCR alone).
- Each page sorted as text, scan or mixed; a garbled text layer counts as a scan; pictures without text in them are
  read by OCR alone and their text goes with the picture.
- Each engine in its own process under a Windows job-object memory cap, from a copy of the PDF in the temporary
  folder; readings kept by the PDF's fingerprint and the engine's version.
- Words lined up per region and voted on by family, with a stronger majority for important words; readers without
  word positions may agree in their own order (a table read column by column) but never make a winner that way.
- Markdown with headings (levels from text sizes), paragraphs, ruled tables cell by cell, pictures with caption and
  their text; `[?n]` marks; a review file; a JSON copy.
- The output folder can't be the PDF's folder or inside it.
- Tests on made-up PDFs with a known right answer, born-digital and "scanned".
