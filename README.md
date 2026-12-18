# PDF Crosscheck Plugin

Reads a PDF with every PDF reader and OCR engine that fits the computer, one at a time, lines their readings up word
by word, votes, and writes the PDF as Markdown: headings, paragraphs, tables, pictures with their captions and the text
in them. A second file, the review, lists every place the readers disagreed, what each one read, and what was chosen.
Nothing is sent anywhere: every engine runs on this computer.

It is a tool of its own for the PDFs you choose: in Project Analyzer it's the plug-in page **Read PDFs thoroughly**
(pick one or several PDFs and an output folder; each becomes its own `.md`), and it works alone from the command line
too. Project Analyzer reads its jobs with its own PDF reader and never through this plug-in.

```bash
python -m pdf_crosscheck read "D:\Specs\Elm Street Drainage.pdf" "D:\Specs\MH-3 detail.pdf" --out "D:\Reading"
python -m pdf_crosscheck engines
python -m pdf_crosscheck pages "D:\Specs\Elm Street Drainage.pdf"
```

`read` reads the PDFs one after another; one that can't be read doesn't stop the others, and two of the same name
(from different folders) get `NAME` and `NAME (2)`. `pages` says, quickly and without OCR, what kind each page is
(text, mixed, scan, and whether a scan has an old OCR layer hidden in it), one line of JSON per PDF.

## What comes out

- **`NAME.md`**: the document. A word the readers didn't agree on carries a mark, `[?3]`, the number of its entry in
  the review. `--no-marks` leaves the marks out.
- **`NAME.review.md`**: each engine and how it did; each page, what kind it is, who voted on it and how much they
  agreed; and every disagreement, with the words around it and each engine's reading.
- **`NAME.json`**: all of it as data, for a program that uses the reading.

While it reads, its workings are in the output folder too, in a hidden `.pdf-crosscheck` folder, so nothing goes to
C: when the output is on another drive: the PDF's copy and its page pictures (removed at the end), every engine's
temporary files (removed), and the kept readings (they stay, so reading the same PDF into the same folder again
costs nothing).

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
   can't outvote a clean text layer, but it decides when the text layer is broken. Where a text reader shows a glyph
   with no character behind it (`(cid:29)`, `/H20841`), the text layer is broken in that spot and OCR decides there.
   On a scan only OCR votes. Spacing differences don't count (`12 + 50` is `12+50`).
5. **Important words need a stronger majority**: anything with a digit (stations, elevations, sizes, RFI numbers,
   dates), units and signs, and words like *not*, *shall*, *min*. With two families they must agree; with three, one
   dissent is marked; with four or more, one odd reading is outvoted.
6. **Never a quiet guess**: whatever didn't reach its majority is chosen by the vote and marked.

## Sized to the computer

Before it reads, it says its plan (`--plan` stops there): which engines fit this computer, how many run at once, and
about how long it will take. Light engines run side by side while there is memory for them; a heavy one (a PyTorch
model) runs alone with every core; a single-threaded OCR engine on a long PDF gets one process per free core, each
with its share of the pages. Each engine has a memory cap, and free memory is looked at again before each start, so
it uses the whole computer without taking it (or a Project Analyzer reading beside it) down. On a bigger computer the
same reading simply runs more at once, and engines that need more memory come in by themselves.

**An NVIDIA video card** of 4 GB or more is used by the AI model, PaddleOCR-VL: about 49 seconds a page on an 8 GB
RTX A1000 (2.3 GB of the card at its peak), against 8.4 minutes on a 24-core processor. The other engines take
seconds a page on the processor and don't need one. *Install PDF engines* puts in PyTorch's NVIDIA (CUDA) build for
the card's driver (about 2.5 GB more). The card is shared with everything else on the computer (Civil 3D, a browser,
Teams can hold gigabytes of it), so as the model starts the card's free memory is read (`nvidia-smi`): it goes on
the card only when what it needs is free there with 0.75 GB to spare, and otherwise reads on the processor. *PDF
engines on this computer* says which it will be (**AI model on**), and the reading says where it read.
`PDF_CROSSCHECK_DEVICE=cpu` keeps it on the processor.

## Engines

21 engines in 17 families (a family votes once):

| Engine | Family | Kind |
|---|---|---|
| pdfplumber, pdfminer.six | pdfminer | text layer (pdfplumber: tables, font sizes) |
| PDFium (pypdfium2), LiteParse | pdfium | text layer |
| pypdf | pypdf | text layer |
| PyMuPDF | mupdf | text layer, tables |
| Poppler pdftotext | xpdf | text layer |
| PdfCraft text | pdfcraft | text layer (when ArtCraft's PdfCraft is installed) |
| pdf2md | pdfjs | text layer |
| OpenDataLoader PDF | verapdf | text layer, in its own reading order (Java) |
| Tesseract, OCRmyPDF | tesseract | OCR (OCRmyPDF straightens the page first) |
| PdfCraft OCR | pdfcraft-ocr | OCR |
| Windows OCR | windows | OCR, built into Windows |
| docTR (OnnxTR) | doctr | OCR |
| RapidOCR, RapidOCR medium | paddle | OCR, PaddleOCR's PP-OCRv6 models (medium: larger, off unless ticked) |
| PaddleOCR-VL 1.8 (0.9B) | paddleocr-vl | the AI model: reads the page picture whole, headings, lists, signs, formulas |
| Camelot, Tabula | | ruled tables on text pages |
| img2table | | tables in scans |

**The AI model is off unless asked for.** PaddleOCR-VL (PaddleOCR-VL-1.8, Apache-2.0, about 1.9 GB) is
PaddleOCR's document model, run through transformers. Scored alone on the made-up bench it read 91 to 94% of the
right words on every scan, more than any other engine, and it writes headings, bullets and signs (≥, ±) as they are.
It takes the video card (about a minute a page) or every core for minutes a page, so a reading leaves it out unless
**Also read with the AI model** is ticked (`read --ai`) or it's ticked by hand (marked `*` in Project Analyzer's
*Engines to use*); **Check this computer** never ticks it.

When it reads, its vote on a scanned page weighs 3: more than any two other OCR engines agreeing, less than four (on
a text page it counts lightly, as every OCR engine). On the made-up bench the cross-check then read 89.3% of the
right words, against 84.5% without it and 86.3% when it counted as one OCR engine. Its words have no positions on
the page, so on a scanned page with a table they're given the positions the other OCR engines found for the same
words (its own position mode takes three times as long): it votes on the tables too, and the cross-check read 91.2%
of the right words, more than PaddleOCR-VL alone on the faded photocopy and the phone photo.

EasyOCR, Docling, granite-docling and Florence-2 were removed: on the same bench each read less than PaddleOCR-VL,
and voting beside it they outvoted it.

**RapidOCR medium** (PaddleOCR's PP-OCRv6 medium models, about 140 MB) is also used only when it's ticked or named.
On its own it reads a scan a little better than the small models RapidOCR comes with (1 to 3 points more of the
right words on 8 of 9 made-up scans, about half as many wrong words), but worse on a faded photocopy, and in the
full cross-check it moved the average only from 86.7% to 86.9%, at about twice the time (6.7 s a page against 3.0)
and memory (1.3 GB at the peak against 0.7). It's the same family as RapidOCR, so ticking both still gives one vote.
Worth it on a scan you need read as well as possible.

The models go into the plug-in's `models` folder as plain files (the Hugging Face cache would need Windows symbolic
links, which an ordinary account can't make): PaddleOCR-VL's into `models\paddleocr-vl`, docTR's into
`models\onnxtr`, PaddleOCR's medium models into `models\rapidocr`; not the user's profile, so removing the plug-in's
folder removes them too. **Install PDF engines** downloads them all (the *AI models* part, about 2.1 GB).
Downloads check each site's certificate against Windows' own list (`download.py`); where Python can't check one
that Windows trusts, Windows' own `curl.exe` downloads it. The check is never turned off. A reading never downloads
one: until its model is here, an engine shows as missing and is left out, and a reading runs Hugging Face's library
offline. Hugging Face's own notes go to `models\.huggingface` too, so nothing of the plug-in's is in `~\.cache` or
anywhere else in the user's profile.

**What a reading does with what's installed.** Set up but with no engines installed, a PDF with a text layer is still
read (pdfplumber, pdfminer.six, PDFium); a scanned page needs an OCR engine, so `read` stops with an error saying so
and writes nothing, rather than a page that only says no engine could read it. If every OCR engine fails on a page,
the files are written for a person to look at but `read` still ends with an error.

Scans are straightened before OCR (`deskew`), so every engine reads the same straight page. A faded scan (a
photocopy whose ink is a light grey) is also cleaned first: the paper's shade divided out and the ink darkened.
Scans whose ink is black are read as scanned: the same cleanup made the neural readers worse on blotchy JPEGs.

Still to come:

- **Phase 2, the rest (the 96 GB PC, with its 8 GB NVIDIA card):** MinerU (its pipeline and its 1.2B model) and
  PP-StructureV3. Each is several GB and needs 8 to 16 GB of memory. How much PaddleOCR-VL's vote helps the full
  cross-check is still to be scored on the bench, and whether it should give a scan its structure.
- **Left out:** Marker and Surya (their model license needs a paid license for larger companies), olmOCR (a 7B model,
  minutes a page without a strong graphics card), TurboOCR (needs an NVIDIA card and Linux), Novalad (no released
  code), paperless-ngx (a document server running OCRmyPDF), Umi-OCR (PaddleOCR's engine again), Pandoc (doesn't read
  PDFs; may be used to turn the Markdown into Word).

## Known limits (0.2.0)

- Equations: a stacked fraction is read as its pieces, and a font that stores "(" as another character is read as
  that character by every text reader alike (OCR engines can't read stacked equations either, so nothing contradicts
  it).
- Pronunciation and other phonetic symbols ("ə") are read as the nearest letter by every OCR engine.
- On a scan, "≤" and "≥" are read as "<" and ">", "±" as "+", by every OCR engine, unmarked (nothing contradicts
  them); Greek letters as their Latin look-alikes, "ñ" and "ü" often as "ii". Two other shapes every engine misreads
  are marked: a stacked fraction read as "%" ("wall%"), and an equation label with a letter read as a digit ("(5.51)"
  in a document of "(5.5A)", "(5.5B)"...).
- Two columns are read one after the other when an empty strip runs between them (a narrow gutter counts when it's
  clearly wider than the spaces between words); columns whose text touches across the gutter are read across.
- Text turned a quarter (a note up the margin) is read after the page's body; text turned clockwise comes out word by
  word backwards, and text at another angle (a stamp at 30 degrees) is read where it falls, often backwards.
- Heading levels on scans follow OCR's measure of the text, which varies from page to page.
- Curved book pages (page-dewarp) aren't flattened yet; tilted ones are straightened.

## Installing

It's a plug-in of [Project Analyzer](https://github.com/michaelwachter20/project-analyzer) (0.4.0 or newer), on
Windows.

1. On this repository's [Releases page](https://github.com/michaelwachter20/pdf-crosscheck-plugin/releases), download
   the latest `pdf-crosscheck-plugin-vX.Y.Z.zip` and unzip it (Downloads is fine: Project Analyzer copies it).
2. In Project Analyzer: *Plug-ins > Install a plug-in*, choose the unzipped folder, then *Set up a plug-in* (its own
   Python and the first packages, from pypi.org; it asks first).
3. **PDF Crosscheck > Install PDF engines**: choose **Where the engines go** (a folder of their own, so an update of
   the plug-in doesn't download them again), tick *Download and install what's missing* and press *Check*.

To update, install the new release's folder the same way; engines in a folder of their own are kept.

**Install PDF engines** says what's missing and how big it is, asks, and installs it all
into the engines folder (about 4 GB when everything is missing, the AI model included; 2.5 GB more with an NVIDIA
card). **PDF engines on this computer** shows what's ready. From the command line, `python -m pdf_crosscheck install`
lists what's missing and `install --yes` installs it.
Ticking **Look for updates** (`install --updates`) also says which installed engines have a newer version, within the
versions the plug-in allows and past them: it asks pypi.org, GitHub, Eclipse Temurin and npm, and downloads nothing.

**The engines folder** is the plug-in's own folder unless you choose another: **Where the engines go** on the install
page, or `install --to "D:\PDF engines"`. It's remembered (in `%LOCALAPPDATA%\PDF Crosscheck\engines-folder.txt`), and
a folder of its own is worth it: Project Analyzer replaces the plug-in's folder when the plug-in is updated, and
engines kept elsewhere aren't downloaded again. A folder that already has other files in it gets a
`PDF Crosscheck engines` folder inside it. Choosing another folder later leaves the old one as it is: delete it to
free its space.

**Python 3.12.** The engines run in two Pythons of their own, `.venv-engines` and `.venv-torch`, built from Python
3.12 (or 3.13): some of their packages (onnxruntime, scikit-image) aren't published for newer ones yet. When the
window runs on a newer Python, the installer finds 3.12 with Windows' `py` launcher; with no 3.12 on the computer it
says to install it from python.org (it sits beside the others). `PDF_CROSSCHECK_PYTHON` names one by hand.

By hand, in the engines folder, so nothing touches the computer's Python:

```bash
py -3.12 -m venv .venv-engines
```

```bash
.venv-engines\Scripts\python -m pip install -r requirements\engines.txt
```

```bash
py -3.12 -m venv .venv-torch
```

```bash
.venv-torch\Scripts\python -m pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple -r requirements\torch.txt
```

With an NVIDIA card, then PyTorch's build for it (cu132 for a driver that runs CUDA 13.2 or newer; `nvidia-smi` says
which):

```bash
.venv-torch\Scripts\python -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu132
```

(`requirements\` is the plug-in's folder's.) Then the programs in the engines folder's `tools\` (not in Git): Poppler
for Windows unpacked into `tools\poppler`, a Java 21 runtime (Eclipse Temurin JRE) into `tools\java`, and
`npm install --prefix tools\node @llamaindex/liteparse @opendocsg/pdf2md`.
Tesseract and PdfCraft are found where they're installed. About 3 GB in all. `python -m pdf_crosscheck engines` says
what's ready.

## Scoring against right answers

`python -m pdf_crosscheck bench FOLDER` reads every PDF in FOLDER that has its right answer beside it
(`NAME.truth.txt`: the page's words as a person reads them) and scores each: the share of the right words the
Markdown has, in order; the best any one engine does alone; wrong words marked and not marked, and of the unmarked
ones the important ones (numbers, "not"), which must stay at 0. Run it after any change, so that making one kind of
PDF better can't quietly make another worse. Right answers made from real documents stay outside the repository.

## Tests

```bash
python -m unittest discover -s tests -t tests
```

The tests make their own PDFs (`tests/makepdf.py`): a made-up two-page specification with a ruled table and a picture,
and a "scanned" copy of it (tilted, blurred, speckled). The born-digital one must come out word for word with no
disagreement; on the scan, every important word in the output that isn't the right answer must carry a mark.

## Publishing a release

For the maintainer. Pushing a version tag builds the download and publishes it on the Releases page by itself
([.github/workflows/release.yml](.github/workflows/release.yml)); the zip holds the paths in
[release_files.txt](release_files.txt), no tests.

1. Set the version in **three** places, all the same: `pyproject.toml`, `plugin.json` and
   `src/pdf_crosscheck/__init__.py`. Give CHANGELOG.md a `## v0.2.1 (date)` section: it becomes the release's notes.
   If the plug-in now needs a newer Project Analyzer, raise `"analyzer"` in `plugin.json`.
2. Run the tests and commit.
3. In GitHub Desktop, *History*, right-click that commit, *Create Tag...*, name it `v0.2.1`; then *Push origin*.
4. The repository's *Actions* tab shows the build; a minute later the release is on the Releases page. A tag that
   doesn't match all three versions, or a CHANGELOG without its section, stops the build before anything is
   published.
