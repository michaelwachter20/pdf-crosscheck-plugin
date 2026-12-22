# Trying the heavy engines on the big PC (hand-over)

> **Done, kept as a record.** The trial ended on 2026-12-17 (Results, below): PaddleOCR-VL stayed, EasyOCR, Docling,
> granite-docling and Florence-2 were removed, so commands here that name them no longer work. What isn't tried yet is
> in the README, "Still to come". For how things are now, read [CLAUDE.md](../CLAUDE.md) and the README.

**For the AI assistant working with the user on the bigger computer.** Read this first, then [CLAUDE.md](../CLAUDE.md)
and [README.md](../README.md). It says what the user is about to do, where the work stands, the rules they've set,
and what to bring back. Written 2026-11-16, at commit `e2f37ff` plus this file (v0.2.0, unreleased).

## What the user is doing

Trying every high-end, high-intensity PDF reader on a computer big enough to run them all: a 96 GB, 24-core PC with
an 8 GB NVIDIA RTX A1000. (This said "count the card as no card"; that was never tested, and on 2026-12-17
PaddleOCR-VL took 8.4 minutes a page on the processor, so the AI models now use the card when it has room: README,
"Sized to the computer", with their measured speed on the card; see Results below.) So far the plug-in
had only been run on a 7 GB laptop, where the AI models are squeezed or left out. The questions for the day:

1. **The heavy engines already wired up** (EasyOCR, Docling, granite-docling, Florence-2): do they run well there,
   how fast, how much memory, and does the cross-check get better with them in?
2. **The phase-2 engines not written yet** (MinerU, PP-StructureV3; PaddleOCR-VL is now an engine, `paddleocr-vl`,
   through transformers in .venv-torch): they need 8 to 16 GB, so they
   were left for this PC. Install, wire up and score the ones whose licenses allow it.
3. **Which engines stay**, with what defaults, and the registry's numbers made true from measurements.

## The user's rules (they hold here too)

- **No job or personal data in the repository**, ever: not in code, comments, tests, docs or commit messages, and
  not their name or email. Examples are made up ("Elm Street Drainage", "RFI 12", "MH-3", "STA 12+50", John Smith,
  Robin Lee). If work PDFs are used for testing, they, their right answers and their readings stay in a local folder
  outside every repository, and every fix they show gets a made-up test. Before each commit, read the whole diff for
  anything that came from a document (names, numbers, places, file names).
- **Nothing cloud.** Every engine runs on the computer. No model bigger than a 96 GB CPU-only PC can run.
- **Licenses:** nothing whose code or model license needs paying for company use. Marker and Surya are out for that
  reason; olmOCR (7B, needs a strong card) and TurboOCR (NVIDIA + Linux) are out for hardware. Check each new engine's
  code *and* model-weights license before installing it, and tell the user what it is.
- **Downloads are the user's choice:** say what, where from and about how big, and install only after a yes. That
  includes models fetched on first use (below).
- **A PDF is only ever read.** The plug-in copies it into a temporary work folder; the output folder may not be the
  PDF's folder. At work, PDFs on a network share are copied to the local disk first; outputs, benches and caches stay
  on the local disk (Project Analyzer refuses writes to network drives altogether).
- **It's a company computer:** install only into the plug-in's own folder (its `.venv`s, `tools\`, `models\`); change
  no system settings. Tesseract's installer asks Windows for permission: if that's refused, leave it, since the other
  OCR families still vote.
- **Commits:** run the tests first, commit locally, **no AI attribution lines** (no Co-Authored-By). The user pushes
  with GitHub Desktop. (The repository was private then; it's public now.)
- **Plain words** with the user: what it does and what it found, not jargon.

## Where things stand

23 engines in 18 families (README, "Engines"). The ones this day is about, as the registry has them
(`src/pdf_crosscheck/engines/__init__.py`; `seconds_per_page` is measured on the 7 GB, 12-thread laptop):

| Engine | Kind | Needs free | s/page (laptop) | Notes |
|---|---|---|---|---|
| EasyOCR | OCR | 1.5 GB | 15 | PyTorch, `.venv-torch` |
| Docling | text layer, layout, TableFormer tables | 2.5 GB | 8 | its tables join the comparison; on a scan only its tables count |
| granite-docling (258M) | reads the page picture whole | 4 GB | 300 | **off by default** (`on_by_default=False`): used only when named |
| Florence-2 (base) | a sentence about each picture | 1.2 GB | 10 | reads only pages with pictures |
| docTR (OnnxTR) | OCR | 1.6 GB | 6 | light, but ran out of memory twice on the laptop ("bad allocation") |

What happened on the laptop, over 22 saved readings:
- **granite-docling** never ran in a bench, always for lack of free memory. When it was first wired up it took over
  5 minutes a page.
- **docTR** failed twice for memory.
- **Tabula** failed once on a soft hyphen in a table; fixed in `e2f37ff`.
- **Florence-2** ran 6 times, because it only reads PDFs that have pictures.
- Everything else ran every time.

How the plug-in sizes itself to a computer (`plan.py`):
- Light engines run side by side while there's memory. A heavy one (`heavy=True`, the PyTorch models) runs alone with
  every core.
- An engine that needs more memory than the computer has is left out.
- `per_page_here` *guesses* the speed on a bigger computer: threaded and heavy engines get faster by 12 / cores above
  12 cores, so granite-docling estimates about 4 minutes a page on 16 threads. That guess has never been checked;
  measure it.
- **Engines to use** in Project Analyzer's window is a tick box per engine (`engines --names`). The AI models are
  marked `*`. **Check this computer** (`engines --suggest`) leaves out an AI model that needs more memory free than
  there is now, and any engine slower than `SLOW_SECONDS` = 60 s a page here.

Commands (all with the plug-in's own Python, `.venv\Scripts\python -m pdf_crosscheck ...`):

```
machine                         memory, free memory, cores, graphics card
engines                         what's installed and ready, by family
read FILE --plan                the plan and time estimate only
read FILE --engines a,b --pages 1-2 --again --out FOLDER
bench FOLDER [--engines a,b] [--verbose]     read and score every PDF that has NAME.truth.txt beside it
install / install --yes         what's missing (with sizes) / install it
```

`bench --engines` was added with this file: a reading leaves granite-docling out unless it's named, so scoring it
needs the full list with it added. Each engine's time is in the review file's engine table (`NAME.review.md`) and in
`NAME.json` under `engines.<name>.seconds`. Readings are kept per computer in
`%LOCALAPPDATA%\pdf-crosscheck-plugin\cache`, so the first bench there reads everything fresh, and later ones score
from the cache in minutes. A Claude desktop session sees a private copy of AppData, so its cache isn't the one a
double-clicked window uses.

## Setting up the big PC

1. **The code:** clone `pdf-crosscheck-plugin` with GitHub Desktop into `Documents\GitHub` (and Project Analyzer
   beside it if the user wants the window). Python 3.12 must be on the PC; Node.js LTS only for LiteParse and pdf2md.
2. **The plug-in's own Python**, by hand the first time (README, "Installing"):
   `python -m venv .venv`, then `.venv\Scripts\python -m pip install -r requirements\engines.txt -e .`
3. **The rest:** `.venv\Scripts\python -m pdf_crosscheck install` lists what's missing with sizes (about 4 GB when
   everything is: PyTorch CPU builds, Poppler, Java 21, the Node engines, Tesseract). Show the user, and run
   `install --yes` on their yes.
4. **Models:** `install --yes` now downloads them too (the *AI models* part, about 2.2 GB), all into `models\`:
   Docling's into `models\docling` (about 0.8 GB, plus 0.5 GB for granite-docling), EasyOCR's, docTR's and
   Florence-2's into `models\easyocr`, `models\onnxtr` and `models\florence`. A reading never downloads a model: an
   engine whose model isn't here shows as missing and is left out.
5. **Check it:** `machine` should show about 96 GB and 16 logical cores, and `engines` should show every engine ready
   (PdfCraft's two only if ArtCraft's PdfCraft is installed there). Then run the tests:
   `.venv\Scripts\python -m unittest discover -s tests -t tests` (89 tests, about 7 minutes on the laptop).

## The bench files

Two folders that live outside Git, about 13 MB together. The user brings them over (USB stick or OneDrive) to the
same places under `Documents\PDF Crosscheck\`:

- **`Bench`**: six real PDFs, test1 to test6a, 34 pages. They are book and handbook pages (a dictionary scan with a
  hidden OCR layer, two textbooks with a text layer, a book scanned in two-page spreads, a scanned handbook with
  tables and equations), each with its right answer typed from the page. Not job documents, and never committed.
- **`Bench Made`**: 12 made-up copies of a 3-page memo, 36 pages: clean, good scan, tilted, JPEG at quality 20 and 8,
  100 dpi, G4 fax, faded photocopy, sideways, phone photo, a PdfCraft-made PDF and one with a PdfCraft OCR layer.
  `tests/makebench.py` remakes it, but the two PdfCraft copies need PdfCraft, so copying is simpler.

Baseline on the laptop, 2026-11-16, every engine but granite-docling. Right words = share of the right answer's
words in the Markdown, in order. "Wrong, unmarked, important" must stay 0.

| PDF | right words | best engine alone | wrong, marked | wrong, unmarked | of them important | marks |
|---|---|---|---|---|---|---|
| born | 99.5% | 86.7% pypdfium2 | 0 | 0 | 0 | 1 |
| fax-g4 | 86.0% | 85.0% rapidocr | 13 | 4 | 1 | 34 |
| jpeg-q20 | 83.7% | 83.2% rapidocr | 18 | 2 | 1 | 55 |
| jpeg-q8 | 76.7% | 81.9% rapidocr | 40 | 1 | 1 | 62 |
| low-100dpi | 79.2% | 83.2% rapidocr | 80 | 1 | 0 | 60 |
| ocr-layer | 84.0% | 83.2% rapidocr | 19 | 2 | 1 | 53 |
| pdfcraft-made | 92.0% | 84.7% rapidocr | 14 | 5 | 3 | 51 |
| phone-photo | 92.5% | 83.2% rapidocr | 18 | 5 | 4 | 47 |
| photocopy | 77.9% | 74.7% tesseract | 78 | 0 | 0 | 67 |
| scan-200-tilt | 84.5% | 83.7% onnxtr | 18 | 2 | 1 | 37 |
| scan-300-q90 | 94.0% | 84.2% rapidocr | 14 | 3 | 0 | 39 |
| sideways | 85.9% | 27.1% rapidocr | 11 | 5 | 1 | 37 |
| test1 | 98.1% | 90.5% windows-ocr | 2 | 0 | 0 | 16 |
| test2a | 96.4% | 92.7% tesseract | 24 | 0 | 0 | 62 |
| test3 | 98.5% | 97.7% liteparse | 0 | 4 | 4 | 13 |
| test4 | 97.8% | 97.8% liteparse | 2 | 0 | 0 | 6 |
| test5 | 99.5% | 96.3% windows-ocr | 19 | 7 | 0 | 130 |
| test6a | 94.1% | 89.4% tesseract | 62 | 2 | 1 | 75 |

What these numbers say:
- **Where the vote loses to one engine:** jpeg-q8 and low-100dpi, where RapidOCR alone does better.
- **Where it misses wrong important words:** "of them important" isn't 0 on ten PDFs. Most are the shapes every OCR
  engine misreads alike (README, "Known limits"), which nothing contradicts. So a heavy engine that reads them
  differently (Docling, granite-docling, PaddleOCR-VL) is exactly what could mark them.
- **What to compare on the big PC:** watch whether those two columns move.

Use `--verbose` to see the unmarked words.

## The day, step by step

Warn the user before anything long: a heavy engine takes every core while it reads.

1. **Set up and test** (above).
2. **Bench as is:** `bench "...\Bench Made" --ai`, then `bench "...\Bench" --ai` (the AI models are off by default
   now: the user found them too much to run unasked; `--ai` puts EasyOCR, Docling and Florence-2 back, as the
   laptop's baseline had them). Compare with the baseline: the AI models now get the memory they lacked. Note each engine's seconds a page from the JSON, and its
   peak memory (Task Manager, or the `limits.py` cap if one is hit).
3. **granite-docling, carefully:** time one page first:
   `read "...\Bench Made\photocopy.pdf" --pages 1 --engines granite-docling --again`. At about 4 minutes a page,
   all 70 bench pages take about 4 to 5 hours, so run it on a few scans first (the Bench Made scans, test1). Then
   bench with the default list plus granite-docling: `bench FOLDER --engines <every name in engines' list>`. Say
   whether its vote helped (right words, marks) or only cost time.
4. **Check the plan's guesses:** compare `read FILE --plan`'s estimate with the real times. If the core scaling in
   `plan.per_page_here` is wrong, fix the formula rather than writing big-PC numbers into the registry:
   `seconds_per_page` stays the laptop's, so the estimate stays right on both computers. Fix `min_free_gb` if an
   engine's real peak is far from it. Check what **Check this computer** ticks there.
5. **Phase 2, the new engines**, one at a time, each only after the user's yes on its license, download and size:
   - **PaddleOCR-VL** (a 0.9B document model): done, through transformers 5 in .venv-torch, no PaddlePaddle needed
     (`engines/vl_engines.py`). Measure it on the card.
   - **PP-StructureV3** (PaddleOCR's layout and table pipeline): it needs PaddlePaddle, whose pinned packages may
     clash with PyTorch's, so give it a Python of its own (`.venv-paddle`, like `.venv-torch`) and a
     `requirements/paddle.txt`.
   - **MinerU** (its pipeline, and its 1.2B model): check the license first; it has changed between versions.

   How an engine is added: see "Adding an engine" below.
6. **Decide with the user** which engines stay on by default. Anything slower than a minute a page goes
   `on_by_default=False`, as granite-docling does. Write the numbers into the README's engine table and the
   CHANGELOG (generic words only).
7. **Before leaving:** run the tests, commit locally, and add a short "Results" section at the end of this file
   (numbers and decisions, nothing from any document) so the next session at home starts from them. The user pushes.

## Adding an engine

- **A module** in `src/pdf_crosscheck/engines/` with `read_<name>(pdf, pages, work, infos) -> list[PageReading]` and
  `available_<name>() -> (ok, version or why not)`. Report words with boxes in top-left PDF points (`model.py`). Read
  only the copy you're given, and write scratch files only into `work`.
- **A registry entry** in `engines/__init__.py`: its own family unless it's built on an engine already there; its kind
  and weights; `min_free_gb` from its measured peak; `seconds_per_page` as on the laptop (estimate from the big PC's
  time × cores / 12 if it can't run on the laptop at all); `heavy=True` for a model; `python=` its venv;
  `on_by_default=False` if it takes minutes a page; for a PyTorch model, `gpu_gb` (the card memory it needs) and
  `gpu_seconds_per_page`, and in its reader use `where.device()` (never a library's own "auto"). Add it to
  `STRUCTURE_*` / `SCAN_TABLES` only if it should give a page its structure.
- **Install:** a `Part` in `install.py` (what, where from, size) and its requirements file; models into `models\<name>`
  as plain files (the Hugging Face cache needs symbolic links an ordinary account can't make).
- **The window:** nothing to do; `engines --names` lists it, and `cli._tick_label` names it (add a `KIND_WORDS`
  entry for a new kind).
- **A test** on a made-up PDF (`tests/makepdf.py`), skipped when the engine isn't installed, so the laptop's suite
  still passes.
- **Kept readings** are keyed by each engine's version and its reading code's fingerprint, so a changed engine reads
  again by itself.

## If work PDFs are used

Only if the user asks. Copy them into a local folder outside every repository, for example
`Documents\PDF Crosscheck\Bench Work`, and write each `NAME.truth.txt` by reading the page. Nothing from them goes
into the repository: fix the general problem, prove it with a made-up test, and read the diff before committing. A
drawing sheet has no right reading order, so score it for words found, not their order. Project Analyzer no longer
reads a job's pages through this plug-in at all (its old `analyze.py pdfs` step was removed): the plug-in only reads
the PDFs a person picks.

## Results

**Decision, 2026-12-17:** after the bench below, the user had EasyOCR, Docling, granite-docling and Florence-2 removed.
PaddleOCR-VL is the one AI model (`read --ai`); the PaddleOCR family's RapidOCR (small) and RapidOCR medium stay. The
rest of this file is the record of how it got there.

**2026-12-17, the full bench with PaddleOCR-VL** (every default engine on the processor, PaddleOCR-VL on the card;
35 minutes for the 12 made-up PDFs; then re-scored from the kept readings with its vote weighed differently):

| PaddleOCR-VL in the cross-check | average right words | |
|---|---|---|
| not used | 84.5% | |
| one OCR vote (0.9, as now) | 86.3% | better on every scan, fewer wrong words marked or not |
| weight 2.5 on scans | 87.8% | |
| **weight 3 on scans** | **89.3%** | **chosen**: more than any two families agreeing, less than four |
| weight 5 on scans | 88.7% | unmarked important words no more than at 0.9 |
| **weight 3, and positions borrowed on table pages** | **91.2%** | **now**; 5 important words unmarked against 9 |
| PaddleOCR-VL alone | 91.8 to 94.5% on every scan | |

- On a scanned page with a table, PaddleOCR-VL (like PdfCraft OCR) sits out: its words have no positions, so its
  table words can't be told from the rest of the page (compose.compose_page). Page 2 of every made-up PDF has tables,
  so that's a third of the bench where it adds nothing.
- Done: its scan weight is 3 (`engines.VL_WEIGHT`), and on a scanned page with a table its words borrow the OCR
  readers' positions (`compose.borrow_positions`), so it votes on tables too. Its own "Spotting:" task gives real
  positions (8 location tokens a line, 0 to 1000 across and down) but took 185 s for a page against 63 s. Borrowing
  on every scanned page was worse (a phone photo 95.7% to 87%: repeated words placed on the wrong line).

**2026-12-17, the AI models on the video card** (8 GB NVIDIA RTX A1000, PyTorch 2.16 for CUDA 13.4; made-up bench
pages; each model's loading counted in; Civil 3D closed, about 6.5 GB of the card free):

| AI model | a page on the card | card memory at its peak | on the processor |
|---|---|---|---|
| PaddleOCR-VL | 49 s (147 s for 3 pages) | 2.3 GB | 501 s a page on all 24 cores |
| granite-docling | 12 s (37 s for 3 pages) | 1.2 GB | not measured here (about 5 min on the laptop) |
| Florence-2 | 8 s for one picture | 1.3 GB | not measured here |
| Docling | 4 s (13 s for 3 pages) | 1.0 GB | not measured here |
| EasyOCR | 3 s (8 s for 3 pages) | 1.7 GB | 11.8 s for one page |

- PaddleOCR-VL read the one scored page as well as RapidOCR (208 and 214 of its words right, in order), with its
  headings and signs written as they are; how much its vote helps the cross-check is still to be scored.
- granite-docling gave only 272 words for 3 pages that hold about 620, with two tables: look at what it leaves out.
- With Civil 3D open only about 2 GB of the card was free, so the models then read on the processor (by design).
**The AI models alone, on the card** (`bench "...\Bench Made" --engines easyocr,docling,granite-docling,paddleocr-vl`,
43 minutes for 36 pages; the processor-only engines left out at the user's request):

| PDF | the four voting | PaddleOCR-VL alone | wrong, unmarked (important) |
|---|---|---|---|
| born | 96.0% | 92.2% | 1 (1) |
| fax-g4 | 81.5% | 92.0% | 30 (27) |
| jpeg-q20 | 78.9% | 92.8% | 28 (20) |
| jpeg-q8 | 65.2% | 92.7% | 57 (36) |
| low-100dpi | 61.1% | 93.7% | 58 (39) |
| ocr-layer | 79.2% | 92.8% | 28 (20) |
| pdfcraft-made | 77.5% | 92.7% | 33 (27) |
| phone-photo | 77.4% | 92.3% | 23 (18) |
| photocopy | 62.4% | 90.8% | 29 (23) |
| scan-200-tilt | 68.2% | 92.2% | 33 (29) |
| scan-300-q90 | 80.7% | 92.7% | 32 (32) |
| sideways | 80.7% | (not scored: a bench quirk on turned pages) | 37 (35) |

- **PaddleOCR-VL is the best single reader on every scan**, 91 to 94% of the right words, the faded photocopy and
  the 100 dpi scan included. On the same set in November the best single engine was RapidOCR at 83 to 85%, and the
  full default cross-check averaged 86.7%.
- **The four voting together do worse than PaddleOCR-VL alone** (61 to 81% on scans): EasyOCR and granite-docling
  outvote it, granite-docling leaves much of a page out, and Docling gives no words on a scan. Its words carry no
  boxes, and it isn't an engine that gives a page its structure (STRUCTURE_OCR), so on a page with tables only
  EasyOCR's words were placed.
- Next: a full bench with PaddleOCR-VL beside the default engines (needs the processor-only engines too), and then
  decide whether it should give a scan its structure or weigh more than one OCR vote.
