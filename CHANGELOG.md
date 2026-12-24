# Changelog

## v0.2.1 (2026-12-24)

From a full review of the code; no new features.

**What a reading gets right**

- **A paragraph the lead reader missed is no longer lost.** When it left out a whole run of words, the other readers'
  text there vanished without a mark, even when two of three had read it. Now it's in the document when enough of
  them read it, and marked and in the review when they don't.
- **The AI model alone no longer decides a number unmarked.** Its vote weighs 3 on a scan, so against one other reader
  "13+15" beat "13+75" with no mark. A number, a sign or a "not" that only one family read so is marked.
  On the bench: the same words (91.4% right with the AI model, 5 important ones unmarked, before and after) and 4 more
  marks over 12 PDFs.
- **Words lie where they are on turned and cropped pages.** On a page turned in the PDF (`/Rotate`), one whose sheet
  doesn't start at 0, 0, or one with an off-centre crop box, several readers' words were placed elsewhere, so they
  were lined up with the wrong ones and pictures' text was taken for the page's (`frames.py`). Tabula's tables on a
  page turned 270 degrees, which it puts off the page, are left out.
- **PaddleOCR-VL's text:** money keeps its dollar sign ("$12,500"), "# 4 rebar" its number sign, and fractions, raised
  numbers and units written as formulas come out as text ("3/4", "ft²"). A page whose answer reached the model's limit
  says so: the end of it is missing from that reading.
- **The same PDF comes out the same every time.** A tie in the vote went to whichever engine happened to end first.

**Commands**

- `read` checks the output folder against every PDF's folder before it reads any.
- Two PDFs named "Spec" beside one really named "Spec (2)" no longer write over each other.
- An engine that fails in an unexpected way is reported and the reading goes on; it waited forever.
- With two NVIDIA cards, the AI model reads on the one that was found to have room.
- "Check this computer" looks at the video card too. `bench` scores each engine by its own reading (`pdfcraft` could get
  `pdfcraft-ocr`'s) and ends with an error when a PDF couldn't be read.
- Quicker on dense pages (each word is compared with the OCR words near it, not all of them), and PdfCraft OCR no
  longer holds every page's picture in memory at once.

The first reading after this update reads a PDF again with the text, table and PdfCraft readers and PaddleOCR-VL
instead of taking what was kept; the other OCR engines' kept readings still count.

## v0.2.0 (2026-12-18)

- **PaddleOCR-VL votes on scanned pages with tables.** Its words have no positions, so there it sat out (its table
  words couldn't be told from the rest of the page): a third of the made-up bench. On such a page its words are now
  given the positions the OCR reader that reads most like it found for them (`compose.borrow_positions`): the same
  word's box, or the box of the word in its place where that reader misread it; a word only it read follows the one
  before it, wrapping at the text's right edge. Its own position mode ("Spotting:") took 185 s for such a page on the
  card against 63 s, so it isn't used. Only on pages with tables: elsewhere it already votes in its own order, and
  borrowed boxes put a word read twice on a page on the other one's line (a phone photo's paragraph mixed into the
  next). On the made-up bench the cross-check now reads 91.2% of the right words (89.3% before), more than
  PaddleOCR-VL alone on the faded photocopy and the phone photo, with 5 important words wrong and unmarked against 9.

- **PaddleOCR-VL's vote on a scan weighs 3.** As one OCR vote among six it was outvoted where it was right: on the
  made-up bench the cross-check read 86.3% of the right words, against its own 93%. Re-scored from the same readings:
  84.5% without it, 87.8% at 2.5, 89.3% at 3, 88.7% at 5, with no more important words left wrong and unmarked.
  At 3 it outweighs any two other OCR engines agreeing, not four, so a page it made text up on isn't taken from it
  alone. On a text page it counts lightly, as every OCR engine.

- **The bench scores a PDF scanned sideways.** Its pages are read from a copy turned upright, and the readings are
  kept under that copy's key; the bench looked under the PDF's own, found no engine's reading, and gave its best
  engine 0%. It looks under the turned copy's key now (`cli.kept_digest`).

- **PaddleOCR-VL is the AI model; EasyOCR, Docling, granite-docling and Florence-2 are removed.** Scored on the
  made-up bench on the video card, PaddleOCR-VL alone read 91 to 94% of the right words on every scan, more than any
  other engine, while the other four each read less and, voting beside it, outvoted it (the four together 61 to 81%).
  `read --ai` and *Also read with the AI model* now add PaddleOCR-VL; it's still never ticked for you. The PyTorch
  engines' Python holds only PyTorch and transformers now, and *Install PDF engines* no longer fetches the removed
  models (about 2.2 GB less). Tables come from pdfplumber, PyMuPDF, Camelot and Tabula on text pages and img2table on
  scans; a picture has no sentence describing it any more.

- **The AI models read on an NVIDIA video card.** Every engine ran on the processor: PyTorch was its processor
  build, Docling was told "cpu", EasyOCR `gpu=False`. With an NVIDIA card of 4 GB or more, Install PDF engines now
  puts in PyTorch's CUDA build for the card's driver (trying PyTorch's CUDA indexes newest first, from its own index
  alone), and EasyOCR, Docling, granite-docling, Florence-2 and PaddleOCR-VL read on the card. The card is shared
  (Civil 3D can hold most of it), so its free memory is read as each one starts (`gpu.py`, `nvidia-smi`): it goes on
  the card only when what it needs is free there with room to spare, else on the processor as before, and the
  reading says which. The engines page says where the AI models will read. `PDF_CROSSCHECK_DEVICE=cpu` keeps them on
  the processor. Measured on an 8 GB RTX A1000, a page: PaddleOCR-VL 49 s (501 s on the 24-core processor),
  granite-docling 12 s, Florence-2 8 s a picture, Docling 4 s, EasyOCR 3 s, none using more than 2.3 GB of the card;
  the plan's estimates and each model's card memory are these numbers.
- **granite-docling reads on a video card.** There transformers fetched compiled code for some of its layers from
  Hugging Face, which a reading (offline) can't, so it failed. Readings set `USE_HUB_KERNELS=NO`: its own layers are
  used, and nothing downloaded with a model ever runs.
- **PaddleOCR-VL, an engine to name.** PaddleOCR's 0.9-billion-parameter document model (PaddleOCR-VL-1.8,
  Apache-2.0, about 1.9 GB), through transformers in the PyTorch engines' Python, a family of its own, used only
  when named. It reads the page picture whole; its LaTeX signs are written as the characters (`\pm` as ±). On one
  made-up scanned page it read as many words right as RapidOCR, but took 8.4 minutes on the 24-core processor.
  Scored alone on the made-up bench, on the card, it read 91 to 94% of the right words on every scan, more than any
  other engine; Greek letters it writes as LaTeX (`\Delta`) are written as the letters.
  Install PDF engines fetches it with the AI models, into `models\paddleocr-vl`. The PyTorch engines' Python now
  needs transformers 5 (as requirements/torch.txt already said); one with 4 is installed again.

- **RapidOCR medium, an engine to tick for a hard scan.** PaddleOCR's PP-OCRv6 medium models (about 140 MB),
  through RapidOCR, in RapidOCR's family (one vote with it), used only when ticked or named. On the made-up scans it
  read 1 to 3 points more of the right words than the small models on 8 of 9 and got about half as many words wrong,
  but did worse on the faded photocopy; in the whole cross-check the average went from 86.7% to 86.9%, at 6.7 s a
  page instead of 3.0 and 1.3 GB at the peak instead of 0.7. Install PDF engines fetches its models with the other
  AI models, into `models\rapidocr`, each checked against the SHA-256 RapidOCR publishes.
- **Downloads work where Python can't check a site's certificate but Windows can.** RapidOCR's own downloader checks
  modelscope.cn against certifi's list, which lacks its authority on some computers (CERTIFICATE_VERIFY_FAILED),
  though Windows trusts it. The installer's downloads (`download.py`) check certificates against Windows' own list,
  and when Python still can't, Windows' own `curl.exe` (Windows' TLS) downloads the file. The check is never turned
  off.
- **Tesseract installs where the Microsoft Store's source can't be reached.** winget searched the Store's source too,
  and where the network inspects HTTPS that search failed on the Store's pinned certificate and stopped the install.
  It asks winget's own source only now, as Project Analyzer does.
- **Look for updates sees Tesseract 5.5.** It asked UB Mannheim's repository, which stopped at 5.4.0; the Windows
  installer is now published with Tesseract's own releases (5.5.3), though not with every one. It names the newest
  release that has a Windows installer.
- **The made-up bench has its two PdfCraft copies again.** `tests/makebench.py` looked for PdfCraft at a fixed
  path, so once ArtCraft moved it to `Program Files\ArtCraft\PdfCraft` the copies were quietly left out. It finds
  PdfCraft as the plug-in does (Program Files in either place, a folder of your own through Windows' App Paths,
  Project Analyzer's saved folder) and says when it can't.
- **The engines page fits the window with two video cards.** Both were on one line, past the 100 characters the
  results box shows; each now has its own.

From a night of scoring six real PDFs against right answers written from their pages (a law dictionary scanned
with a hidden OCR layer, two technical textbooks with a text layer, a book scanned in two-page spreads, a scanned
handbook with tables and equations): `bench` scores a folder of PDFs with their right answers.

- **The engines install on a computer whose newest Python is 3.15.** The engines' Pythons were made from the one
  running the window, so on 3.15 Install PDF engines failed: onnxruntime (docTR, RapidOCR) had no packages for it,
  scikit-image (EasyOCR) tried to build from source and failed, and the AI models then had nothing to run in. The
  engines now have Pythons of their own, `.venv-engines` and `.venv-torch`, built from a Python their packages are
  published for (3.12, then 3.13: the running one if it is, else found with the `py` launcher; with none, it says to
  install 3.12 from python.org). One left from before, made with another version, is made again. The plug-in's own
  `.venv` (made by Project Analyzer) now only runs the commands and the text-layer readers.
- **Choose where the engines go.** Install PDF engines has a **Where the engines go** folder box (`install --to
  FOLDER`): their Pythons, `tools\` and `models\` go there from then on, remembered in
  `%LOCALAPPDATA%\PDF Crosscheck\engines-folder.txt`, outside the plug-in's folder, which an update of the plug-in
  replaces (so engines kept elsewhere aren't downloaded again). A folder that already holds other files gets a
  `PDF Crosscheck engines` folder inside it; a folder inside the plug-in's or on the network is refused. The engines
  page and the install list say which folder is in use.
- **Downloads stay off C:.** pip kept every download in `%LOCALAPPDATA%\pip\cache` and unpacked in `%TEMP%`, so with
  the engines on another drive a full install still put gigabytes on C:. pip's cache, npm's cache and the temporary
  folder are now the engines folder's `.install`, emptied once everything is in (kept after a failure, so trying
  again doesn't download it all again). The install's lines also reach the window again after `--to`: the fresh
  process it starts wrote to a hidden console.
- **A reading works in its output folder, not on C:.** Its work folder (the PDF's copy, the page pictures: about
  0.4 MB a page), the kept readings and the temporary files of every program it starts (Tesseract, OCRmyPDF, Java,
  Node, the AI libraries) went to `%TEMP%` and `%LOCALAPPDATA%`, on C:, whatever drive the Markdown went to. They're
  now in the output folder's hidden `.pdf-crosscheck` folder; the work and temporary files are removed when the
  reading ends, the kept readings stay (`--again` reads anew).
- **xpdf's pdftotext isn't taken for Poppler's.** Git for Windows puts xpdf's `pdftotext` on PATH; it has no
  `-bbox-layout`, so the Poppler engine failed on every PDF (exit 99) and the installer, finding "Poppler", never
  fetched it. Only a `pdftotext -v` that says Poppler counts.
- **A PDF with a sideways scan no longer stops the reading.** A scanned page lying on its side is turned upright in
  the working copy before reading, and that was done with pypdf, which only the engines' Python has: the reading
  itself runs in the plug-in's own Python (Project Analyzer's window starts it there), so it stopped with "No module
  named 'pypdf'". It's done with PDFium now. A test reads every import of the reading's own modules, inside functions
  too, and finds only the plug-in's own packages (pdfplumber, pypdfium2, Pillow).
- **The window says what a reading is doing.** For hours the bar at the bottom of Project Analyzer's window only
  moved beside "Read PDFs thoroughly...": a line came only when an engine ended. Every few seconds it now says the
  step and how far along it is: copying the PDF, sorting the pages (200 of 961), checking which way up each scanned
  page is, turning pages upright, then "reading: 5 of 19 engines done; reading now: docTR, EasyOCR; 12 min so far,
  about 30 min left", then comparing the readings and writing the Markdown, with the bar filling as it goes
  (`status:` lines, progress.py; the results list doesn't show them).
- **The page pictures are drawn on many cores, and the text readers don't wait for them.** The first OCR engine to
  start drew the pictures every OCR engine reads, one page at a time on one core, while it held every core (docTR
  takes them all), so nothing else could start: for a textbook's 228 pictures the computer sat idle for 4 minutes,
  "reading: 0 of 21 engines done". Now the reading draws them first, in several processes side by side (as many as
  half the cores and the free memory allow), while the engines that read the text layer start at once; an engine
  that reads pictures starts once they're drawn. The bar says "drawing the pages as pictures for OCR: 120 of 228".
- **A blank page isn't an unread one.** A scanned book's blank page (the back of its title page) made a 228-page
  reading that had gone well end with "No engine could read page 20: the reading isn't complete": every OCR engine
  had read it and found nothing. A scanned page the OCR engines read without trouble and found nothing on is now "A
  blank page"; "No engine could read this page", which makes the reading end with an error, is left for a page none
  could read (no OCR engine, or each one failed on it).
- **Show-through on a blank page isn't text.** The same book has 14 more blank leaves whose other side shows through
  faintly. Its hidden OCR layer, made by whoever scanned it, had read that as text; the OCR engines read those pages
  and found nothing (or a speck read as "P"), so the layer stood alone and about 4,800 words of gibberish were written
  out ("SA wdiFirwen- oe ons"), none of it marked. One OCR engine did the same on a sticker inside the back cover, and
  on the cloth of the front cover. Where OCR engines of two families or more read a scanned page and found nothing,
  and no two of the other readers agree on more than half of what the shorter one found (the same word in the same
  place), the page is now blank, with a note saying how many words were left out and whose they were. Two readers
  agreeing (faint print, a lone page number) still stand.
- **Which way up each scanned page is, kept too.** Read again with every engine's reading kept, the same 228-page
  book still took 6 minutes: 5 of them Tesseract checking which way up each scanned page is, one page after another,
  as on the first reading. Its answers are now kept with the readings (by the PDF's SHA-256, its settings and which
  Tesseract), so only pages it hasn't seen are checked; those are checked several at once (half the cores, at most
  8), and after turning only the turned pages are sorted again, not the whole PDF. Read again: 64 s; read the first
  time, the check takes about half as long.
- **A sideways page Tesseract isn't sure of is read both ways.** The same book's page 71, a bid table printed
  sideways in small serif type, scored 0.66 on Tesseract's orientation check (2 is needed), so it stayed sideways and
  every engine read it as gibberish ("NOLONITIV ALNNOO LNAWLAVdaG"). When the check says turn but isn't sure, Tesseract
  now reads the page upright and turned. The page is turned when the turned reading has 10 or more words Tesseract is
  sure of and twice as many as the upright one (page 71: 42 against none). In that book 4 more pages, all blank, got an
  unsure "turn", and they read as nothing both ways. Kept answers from before are checked again.
- **A table isn't written twice on a scanned page.** On a scan, each table is voted on by itself and the page's text
  without its words. PdfCraft OCR says what it read but not where, so its words couldn't be told apart and its whole
  page went into the text vote. Next to that, the other readers' word or two outside the table was too thin a reading
  to count. The table's words came out a second time, scrambled and unmarked, as a paragraph above the table, on pages
  70, 88, 90, 91 and 210 and through the index. Where a scanned page has a table, a reader that doesn't say where its
  words are now sits out the vote on the rest of the page.
- **Running heads and page numbers leave the text.** The chapter's name and the printed page number at the top of
  each page were read as text and spliced into sentences: "up to 50% 108 of its original volume", "The schedule lists
  the sequence ADVANCED CONSTRUCTION ROLES 83 in which…", about 70 times in that book, mostly unmarked. A short line
  in a page's top or bottom margin is now left out when its number follows the book's page numbering (the page in the
  PDF less the same few pages, on 3 pages or more). It's also left out when its number was misread ("4B") but its
  words are those of a head that follows. Each line is taken from every reader that says where its words are, since
  one reader misses a head another finds. A reader that doesn't say where loses the head's words when its reading
  starts or ends with them. 174 of the book's 228 pages had one.
- **Engines on their newest versions.** Each read again by every PDF the next time, its version being in where its
  readings are kept:
  - PyMuPDF 2 (from 1.28): the same words, boxes, sizes and boldness on 134 pages of three PDFs; its table finder no
    longer takes scraps of drawings and plats for tables and finds real ones 1.28 missed (a traverse's latitudes and
    departures, a list of acronyms).
  - Camelot 2 (from 1.0.9), told to find lines in the page's picture only (`engine="raster"`): its new default adds
    the PDF's drawn lines in another frame, so on a printed book's cropped page every line came twice and a 4 x 4
    table came out 9 x 9. On 174 pages of five PDFs it finds the same tables in the same places, and no longer takes
    a plat, a map or a screenshot for one.
  - pypdf 7 (from 5.9; Camelot 1 held it back): split words come back whole ("Ver tical", "pur suant") and symbols
    come through as themselves (27°43′19.5″, not `/uni00B0`), but some separate runs are run together: "3.Surveying",
    and "Page 5 of 11" as "Page of 511". Overall it agrees with the other text readers more often (2,084 words apart
    on 133 pages, against 2,243), and where it runs numbers together it's outvoted.
  - WinRT 4 (from 3.2; Windows OCR): the same words in the same boxes on eight pages of a book. Its Windows packages
    are numbered after the Windows SDK behind an epoch (`4!10.0.28000.2957`), which Look for updates now reads.
  - img2table 2 (from 1.4) and OpenCV 5. OpenCV comes as three packages (opencv-python, its -headless and -contrib
    builds) that write the same `cv2` folder, and the engines asked for different ones: the one pip happened to put
    in last was the one used (here contrib 5.1, though the plug-in allowed only 4). The plug-in now asks for the
    contrib build, which img2table needs (`cv2.ximgproc`), and Install PDF engines puts it in last; an engines
    Python without `cv2.ximgproc` counts as not installed. On 38 scanned pages of a book img2table 2 finds the same
    tables in the same places, no longer takes a sewer profile for one, and misses a ruled form that 1.4 found.
  - transformers 5 (from 4.57; Florence-2, Docling's models), with docling-ibm-models 4.0.5 (4.0.4 held
    huggingface_hub below the 2 that transformers 5 needs): Docling, EasyOCR and Florence-2 read the same words,
    tables and descriptions on eight pages of three PDFs.
- **One page Tabula fails on no longer loses the whole book's.** On a rotated table with a slanted ruling line,
  Tabula's Java stops ("lines must be orthogonal"), and that one page of a 23-page handbook left Tabula out of the
  whole reading. The page is now noted as one Tabula can't read and the others are read; a note like that, which
  reading again won't change, doesn't stop the reading being kept (a timeout still does).
- **A font whose text map is broken is caught.** A font can store its glyphs as the wrong characters: a textbook's
  math font stores "(" as "1" and ")" as "2", so "(317°17′00″)" read "1317°17′00″2" in all eight text readers and
  outvoted every OCR engine, which read it right. Each font is now checked against the page's picture: where three
  or more OCR families read one of its words alike, that's a check. A font the picture contradicts three times or
  more, in a quarter of its checks or more, is distrusted, and the OCR readings decide its words, as where a glyph
  has no character at all. On 12 pages of the textbook the body font disagreed with OCR on 0.3% of 4,318 words and
  no sound font on more than 8.5%; the math font on 100%, and a heading font storing "lanD" for LAND on 94%. A word
  with a letter OCR can't read (φ, λ) counts against no font. The review lists the fonts distrusted, with examples.
- **A sign or a Greek letter some readers saw is kept.** OCR drops a degree or prime sign, a minus, a plus-minus far
  more often than it adds one, and never makes up a Greek letter: the reading with the sign wins where two families
  or more saw it, and one with "δ" over "d" where one did ("dW" and "dl" in an equation were "δW" and "δl").
- **A word list.** Tesseract's own English dictionary (172,664 words of small letters), written out from the
  Tesseract on the computer the first time it's wanted, into the engines' `models\wordlist`. Where readers disagree
  and the winner has a word of small letters that's neither in it nor common in the document ("sometines"), a
  reading of real words with a third of the winner's weight or more is written instead (still marked). A line-end
  hyphen is kept when the joined word isn't a word but both halves are ("north-south", not "northsouth").
- **″ and " are the same.** The comparison's Unicode step wrote a double prime as two single ones before making it a
  plain quote, so a text layer's 30.506″ and OCR's 30.506" never agreed.
- **OCRmyPDF's words stay words.** Its output's text was read back with pdfplumber, which joins letters into a word
  by how close they sit, and OCRmyPDF sets a word's letters further apart than that: on a two-page book scan 1,489
  of its 1,917 words were single letters, and one line reached the Markdown unmarked as "p o i n t i s s e t a t
  t h e e x a c t". It's now read back with PDFium, which joins letters at the spaces OCRmyPDF wrote (762 words).
- **granite-docling doesn't loop.** Docling's settings for it decode greedily with no repetition penalty, and on a
  page of a deed form's blanks it wrote the same thing until it ran out of room: 701 seconds, and the page's last two
  thirds missing without a word said. With Docling's own newer penalty (1.05) the page took 102 seconds and came out
  whole; three dense handbook pages came out the same, word for word.
- **Docling OCRs scans only.** Its OCR was turned on for every page of a reading once any page had a picture, and on
  a page with a text layer its OCR's words replaced the text layer's: three pages of a born-digital handbook came out
  with 30 errors that voted as a text reader's ("However;" and "consideration:" for full stops, "ofhouseholds",
  "+500" for "±500"). With OCR on for scans only, the same pages have none of them, and Docling reads them in 37
  seconds, not 86. The words inside a picture on a text page are the OCR engines' to read.
- **Docling reads only the pages it's given.** It was handed the range from the first page to the last, so pages
  57, 87 and 111 of a scanned book had it OCR every page between (55) in the time allowed for 3, and it was stopped.
  It now reads each run of consecutive pages on its own: those 3 pages took 87 seconds.
- **LiteParse reads past the 1000th page.** It stops there unless told how many pages, and wasn't told: on a
  5,425-page law dictionary it gave 340,625 words where the other text readers gave 1.75 million, every page past the
  1000th empty. It's now given `--max-pages`.
- **OCRmyPDF isn't stopped on a long PDF.** Told to OCR a few pages of the whole PDF, OCRmyPDF still copies every other
  page into its output, so each of a long PDF's processes wrote the whole book: on a 228-page scan, its 15 processes
  at once, next to the other readers, ran past their time and the reading went without OCRmyPDF. Each process now
  gives it a PDF of just its pages (15 pages: 90 seconds against 147, alone), and its time per page is set from what
  it takes (8 seconds on the reference laptop, not 5).
- **A reading nobody waits on can give engines more time.** An engine that reads a whole book in one process and runs
  past its time loses all of it: EasyOCR used 61% of its time on a 228-page scan, so a book with twice the words a page
  could lose hours of reading. PDF_CROSSCHECK_PATIENCE=3 gives each engine three times the time for its pages (never
  less than the usual), for a queue of long books, where a stuck engine only holds the queue up.
- **Install PDF engines can look for updates.** Check only said what was missing; an installed engine stayed at its
  version for good. Ticking *Look for updates* (`install --updates`, updates.py) lists each installed package of the
  engines' two Pythons beside the newest release the plug-in allows (no release candidates, nothing withdrawn), names
  a newer one past that, and does the same for Poppler, Tesseract, the Java 21 and the Node engines. It only asks
  pypi.org, GitHub, Eclipse Temurin and npm; nothing is downloaded or installed, and it says that an updated engine
  reads every PDF again (its kept readings are filed under its version).
- **A PDF with pages turned upright finds what it kept.** Readings are kept by the working copy's SHA-256, taken
  after sideways pages are turned; PDFium writes a new random file ID each time it saves, so a PDF with a sideways
  scan never found its kept readings: read again, or after a stop, it read everything anew (3 hours for a book's AI
  models). They're kept by the original PDF's SHA-256 and the turns now (runner.turned_digest).
- **Sorting the pages lets each go.** pdfplumber keeps every page it has opened, with its characters: sorting a
  961-page book took 6 GB. Each page is closed once sorted.
- **PdfCraft in a folder of your choosing is found.** The ArtCraft Launcher let it be installed in
  F:\pdfcraft\PdfCraft, which isn't on PATH or in Program Files, and Apps & features records no folder for it: PdfCraft
  and PdfCraft OCR read as missing, while Project Analyzer's What's installed found it (its folder had been given
  there by hand). It's now also looked for where Windows' App Paths says its installer put pdfcraft.exe, and in the
  folder given Project Analyzer ("It's elsewhere"). The parts list showed it under INSTALLED with a + and the word
  "missing", while MISSING said nothing was: it's now under the heading that's true, with where it is or how to get it.
- **pdfminer's warnings stay out of a reading's output.** A PDF that sets a colour with two numbers made pdfminer
  (inside pdfplumber) print "Cannot set non-stroke color: 2 components specified ..." each time: 311 lines for one
  textbook, which looked like errors. The text is read all the same; its errors still show.
- **A glyph with no character no longer wins the vote.** In a surveying textbook the bars of an absolute value
  (`|-0.223|`) have no character in the text layer: pdfplumber and pdfminer write `(cid:29)`, pypdf `/H20841`, the
  others leave them out. Four OCR engines read the bars, but `(cid:29)-0.223(cid:29)` went into the Markdown with 16 %
  of the vote. Such a placeholder now marks the spot as broken: the OCR readings decide there when two or more OCR
  families read it, otherwise only the readers showing a placeholder step back. Still marked when OCR disagrees.
- **The AI models get time to load.** A worker process was stopped after 120 seconds plus four times its pages'
  reading time: Docling on 4 pages had 248 seconds, less than it takes to load its models, so a short reading lost
  it. An AI model (`heavy`) now has 10 minutes more.
- **Any video card is found, with its memory.** The engines page looked only for an NVIDIA card (through
  `nvidia-smi`), so a computer with an AMD card said "no NVIDIA graphics card". Every card is now read from the
  registry, where its driver writes its name and memory, whatever the maker: `Video card  AMD Radeon RX 5700 XT,
  8.0 GB of video memory`. The engines still read on the processor; this only says what the computer has.
- **A tool of its own for the PDFs you choose.** Project Analyzer no longer reads a job's scanned pages through the
  plug-in (its `pdf_reader` capability is gone): its page **Read PDFs thoroughly** takes one or several PDFs (a field
  of kind `files`; Browse picks several at once) and writes a Markdown copy of each. `read A.pdf B.pdf ...` reads them
  one after another; one that can't be read doesn't stop the others (the run then ends with an error naming it), and
  two of the same name get `NAME` and `NAME (2)`.
- **AI models only when asked for.** EasyOCR, Docling and Florence-2 take every core and gigabytes of memory while
  they read, so `read` leaves them out unless `--ai` is given (the page's **Also read with the AI models** tick) or
  they're named; their boxes under *Engines to use* start unticked and **Check this computer** never ticks them.
  `bench --ai` as `read --ai`.
- **A scan with no OCR engine is refused, not "read".** With only the set-up packages, a scanned page came out as
  "No engine could read this page." and `read` ended well, so a program using the reading took that note for text.
  Now `read` stops with an error before reading (no OCR engine installed), or after (every OCR engine failed on a
  page; the files are still written for a person to see).
- **Nothing in the user's profile, and a quiet install log.** Hugging Face's own notes (which version of each model
  was fetched) went to `~\.cache\huggingface`; they now go to `models\.huggingface` (`HF_HOME`). The AI models
  part's log had progress bars as lines of garbled block characters, an "install hf_xet" suggestion for every file
  and a PyTorch warning; those are turned off where they start (`model_env`) and filtered if a library prints one
  anyway. A reading runs Hugging Face offline (`HF_HUB_OFFLINE`), so it can't download a model even by mistake.
- **A reading never downloads a model.** EasyOCR, docTR, Docling, Florence-2 and granite-docling are ready only once
  their models are in `models\`; until then each shows as missing and is left out, with "Install PDF engines" as why.
- **The installer downloads the AI models too** (*AI models*, about 2.2 GB): EasyOCR, docTR, Docling, Florence-2 and
  granite-docling, each by its own engine module (`fetch_models`) in the Python it runs in, so a reading never stops
  to download. All of them go into the plug-in's `models\` folder: EasyOCR's (was `~\.EasyOCR`), docTR's (was
  `~\.cache\onnxtr`) and Florence-2's (was Hugging Face's cache, which needs symbolic links) no longer land in the
  user's profile, so removing the plug-in's folder removes them.
- After a check that downloaded nothing, the installer says plainly to tick the box and press Check again.
- No `SyntaxWarning` from `docling_engines.py` (a backslash in its notes).

- **One frame for every engine.** A printed book's PDF often has a larger sheet around the page (its crop box):
  pdfplumber, pdfminer, PDFium, Poppler, OCRmyPDF and Camelot measured from the sheet, the others from the page,
  so their words didn't line up and printer's notes in the margin were read as text. Every reading is now moved into
  the crop box's frame and what's outside it is dropped.
- **Words in small capitals or with a big first letter** ("C ontinuously") are no longer split: pdfplumber groups
  words by spacing alone.
- **Line ends:** a paragraph that ends mid-word joins the next; a compound keeps its own hyphen ("week-to-week");
  words in capitals join ("SEVERANCE"); a sign stored apart goes back on its word ("90 °" -> "90°").
- **Text layer against the picture:** when three or more OCR families agree on something the text layer's winner
  isn't, the place is marked. On a text page an OCR misread with a digit in it no longer makes a place "important".
- The scheduler counts running engines at their expected memory, so two big ones don't start side by side on a
  computer short of memory.
- **An engine's kept reading is always used.** An engine whose reading is in the cache is no longer left out for
  want of memory (it needs none): Docling's tables on the scanned handbook were being dropped this way.
- **Scanned tables.** On a scan each table is voted on by itself, row by row. And where the lead OCR engine made
  garbage of a stretch (a shaded table row) that two or more other families read alike, those others vote there and
  outvote it, instead of sitting the stretch out as unable to line up (a made-up example: "rlm elevaton nn 40 an"
  is now "Rim elevation (ft) 108.40 107.95").
- **Camelot on a page with a crop box** gave tables stretched by the sheet's size over the page's; now in place.
- A table that fewer than half of the finders saw is left as text (one finder taking a ruled box for a table).
- **Shapes every OCR engine misreads alike** are marked, as important, with a review entry: a percent sign on a word
  ("wall%", a stacked fraction) and an equation label with a digit where the document's other labels have a letter
  ("(5.51)" among "(5.5A)", "(5.5B)"...).
- **Spelling from the document's own words.** Where readers agree on a reading but space it differently, the
  spelling whose words the whole document uses far more is written ("of the", not four OCR engines' "ofthe").
- **A line that starts in small letters or ends with a hyphen is never a heading**, however tall a scan measures
  it (the first line of a column, "ing the work..."): it joins its paragraph, so a word broken across the two lines
  is whole again.
- A picture whose text the readers mostly disagree on keeps the runs of words they did agree on (a sentence or
  caption printed in it); only the scraps give way to the note.
From a dozen made-up PDFs with exact right answers (`tests/makebench.py`: one memo as a clean PDF and as a good
scan, a tilted one, JPEG at quality 20 and 8, 100 dpi, a G4 fax, a faded photocopy, a page scanned sideways, a phone
photo, a PDF made by PdfCraft and one with PdfCraft's hidden OCR layer):

- **A faded scan is cleaned before it's read**: on a page whose ink is a light grey, the paper's shade is divided out
  and the ink darkened, for every OCR engine. The made-up faded photocopy went from 58% to 78% of the right words,
  with no wrong word left unmarked (Windows OCR alone went from 27% to 58%). Scans whose ink is black are read as
  scanned: on blotchy JPEGs the same cleanup made the neural readers worse. OCRmyPDF, which reads the PDF rather than
  the cleaned picture, sits a faded page out, so Tesseract's reading of the cleaned page speaks for their family.
- **Specks between two columns** (a dot or a quote OCR found in a copier's specks) no longer join the columns.
- **The same reading every time:** the engines vote in a fixed order, not the order they finished in. Two spellings
  that tied on everything ("AASHTO T-180" and "AASHTOT-180") could be written either way from one run to the next.
- **A page scanned sideways or upside down is turned upright** before anything reads it: Tesseract's orientation
  detection says how far, and the working copy's page is turned (/Rotate). It read almost nothing before.
- **Turned text** (a note up a margin, a sideways line) is read by itself after the page's body, in its own direction.
  It joined the lines beside it (splitting a title) and pdfplumber and OCRmyPDF read its letters backwards
  ("NOITCURTSNOC").
- **Two columns under a heading bar** are read one after the other: a cut just under the bar is made when it leaves a
  gutter, and a narrow gutter counts when it's three times the spaces between words.
- **A hyphen a text layer stores as a soft hyphen** ("MH\u00ad3") is written as the hyphen the page prints, and a
  middle dot mapped to a look-alike letter as the middle dot.
- **The spelling most readers share is written**, before one reader's "clean" spelling: an email address kept its dots
  ("robin.lee@example.com", not one engine's "robin lee@example com").
- `bench` counts the document's title.
- **`pages`**: each page's kind (text, mixed, scan, an old hidden OCR layer), one JSON line per PDF, without OCR,
  for a program choosing what to read; `plugin.json` offers the plug-in as a `pdf_reader`, so Project Analyzer can
  send a job's scanned pages through it.
- **Engines to use** on *Read a PDF thoroughly* is a tick box for each engine installed that fits this computer
  (`engines --names` lists them); untick one to leave it out. It was a box to type names in. The AI models (EasyOCR,
  Docling, granite-docling, Florence-2) are marked *, with a note that they need a lot of memory and every core.
  **Check this computer** (`engines --suggest`) ticks the ones this computer runs well now and says why the others
  aren't: not enough memory free for an AI model, or minutes a page.
- **granite-docling only when it's asked for**: `read` without `--engines` leaves it out, and its box starts unticked.
  On a CPU it reads a page in minutes.
- `engines` asks the engines whether they're ready four at a time, so it takes half as long.
- **Tabula with a sign outside plain ASCII in a table** (a soft hyphen, a degree sign) lost that page's tables: Java
  wrote its answer in the Windows code page, not UTF-8. It's now asked for UTF-8 (`-Dstdout.encoding`).
- `bench --engines` scores a chosen list of engines (granite-docling is in a reading only when it's named).
  `docs/HEAVY-ENGINES-TRIAL.md` hands the heavy engines' trial on the 96 GB PC over to whoever runs it.
- `bench` scores punctuation alone (a leader's dots) as no word, doesn't join a word broken at a line end with a
  page number between, and counts "=" as a word however it's spaced.

From the first real PDF (two book pages scanned face down, with a poor hidden OCR layer):

- A scan with a hidden OCR layer is read as a scan; the old layer gets one vote. Pages are cut into blocks (columns,
  two book pages side by side: a *spread*, marked in the Markdown); OCR engines' own lines are kept; a reader that
  can't be lined up over a long stretch sits it out; a broad majority stands; lone readings are marked; a picture
  whose text nobody agrees on gets one note; words split across lines are joined. On that page the result went from
  86.7 % to 94.5 % of the right words, better than any one engine (90.5 %), and every wrong word is marked.
- **PDF engines on this computer** reads as a report: the computer, how many engines are ready, then each kind of
  engine with what it does. **Install PDF engines** installs whatever is missing (install.py), after asking.

Phase 1: the light engines, and sized to the computer.

- **15 more engines**, 21 in all in 16 families: pypdf, PyMuPDF (with tables), Poppler pdftotext, LiteParse, pdf2md,
  OpenDataLoader PDF; OCRmyPDF, Windows OCR, docTR (OnnxTR), RapidOCR, EasyOCR; Camelot, Tabula, img2table; Florence-2
  for picture descriptions. Two Pythons of the plug-in's own (.venv, .venv-torch for PyTorch) and a tools folder
  (Poppler, Java, the Node engines); each engine is asked whether it's ready in its own Python.
- **Sized to the computer** (plan.py): which engines fit, light ones side by side as memory and cores allow, heavy
  ones alone with every core, single-threaded OCR split across cores on long PDFs; a time estimate before reading
  (`--plan` stops there). Memory caps with room to grow; EasyOCR sizes its page to its cap.
- **Tables compared**: the finders' grids that cover the same place are one table; a disagreement on rows and columns
  (or a finder seeing none) is marked. Scanned tables come out as tables (img2table's grid, the OCR vote's words).
- **Scans straightened** before OCR, drawn once in the plug-in's own Python so every engine reads the same page.
- Voting: spacing and specks glued between words ("shall.be", "4.for") don't count as disagreement, and the clean,
  most shared spelling is the one written; each chosen word goes where its own reader saw it, when that's near.
- The scanned test page now comes out word for word, its table cell by cell.

Phase 2, begun:

- **Docling** (layout, TableFormer, picture classification) votes on text pages, adds its tables to the comparison and
  its picture kinds to the descriptions; on a scan it gives its tables only. **granite-docling** (258M) reads the page
  picture whole, where there's 4 GB free. Their models are kept in the plug-in's `models` folder as plain files.
- A heavy engine that can't have its memory now is left out of the plan, and said so, instead of counted in the
  estimate and refused when its turn comes.
- Kept readings now also depend on the fingerprint of the code that reads each engine's output, so a fix reads again.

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
