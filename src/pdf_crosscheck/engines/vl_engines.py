"""PaddleOCR-VL 1.8 (PaddlePaddle; weights Apache-2.0) in the engines' PyTorch Python, through transformers' own
classes (no code is downloaded with the model, only its weights and settings).

A 0.9-billion-parameter document model: it reads the page picture whole and writes its text out, line by line, with
headings, lists, signs (≥, ±) and formulas, in its own family. Its words carry no boxes (they're compared in its own
reading order: align.py). Slow on a processor: 8.4 minutes for one page on the 24-core PC (measured),
so it's used only when it's named; on an NVIDIA video card (gpu.py) it runs in bfloat16, about 49 s a page on an 8 GB
RTX A1000, using 2.3 GB of the card.

Its model goes into the engines folder's `models\\paddleocr-vl` as plain files (about 1.9 GB), downloaded by the
installer's "AI models" part (fetch_models); a reading never downloads it.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from ..model import LASTING, PageReading, Word
from . import MODELS as ENGINE_MODELS
from . import render
from .where import device

VL = "PaddlePaddle/PaddleOCR-VL-1.8"
VL_MODELS = ENGINE_MODELS / "paddleocr-vl"
VL_FILES = ["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"]
_DONE = ".downloaded"
PROMPT = "OCR:"                 # the model card's task for reading the text
MAX_TOKENS = 4096               # a dense page is 1,500 or more; the card's 512 cut a whole page short
NOT_DOWNLOADED = "its model isn't downloaded yet: Install PDF engines (the AI models part)"

# The model writes signs as LaTeX ("tolerance \(\pm 0.02\) ft"): the common ones as the characters a page shows.
LATEX = {r"\pm": "±", r"\geq": "≥", r"\ge": "≥", r"\leq": "≤", r"\le": "≤", r"\times": "×", r"\cdot": "·",
         r"\circ": "°", r"\%": "%", r"\approx": "≈", r"\neq": "≠", r"\deg": "°",
         # A curve's delta and the like ("C-1: \Delta = 12°30'00''").
         r"\Delta": "Δ", r"\delta": "δ", r"\alpha": "α", r"\beta": "β", r"\theta": "θ", r"\phi": "φ", r"\mu": "μ",
         r"\pi": "π", r"\sigma": "σ", r"\Sigma": "Σ", r"\omega": "ω", r"\Omega": "Ω"}


# Around words, a fraction and small raised or lowered text, as LaTeX writes them.
_WRAPPED = re.compile(r"\\(?:text|textbf|textit|mathrm|mathbf|mathit|mathsf|operatorname|boldsymbol)\s*\{([^{}]*)\}")
_FRAC = re.compile(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
_RAISED = re.compile(r"\^\s*(?:\{([0-9+\-]+)\}|([0-9]))")
_RAISED_SIGNS = str.maketrans("0123456789+-", "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079\u207a\u207b")
# Dollar signs around a formula, as Markdown tells them from money: nothing but the formula against them, and no digit
# after the last ("$12+50$", not "$12,500 and $13,000").
_MATH = re.compile(r"(?<![\\$])(\$\$?)(?=\S)([^$\n]*?[^\s$\\])\1(?![\d$])")
# A lone "#" before a bar size is the drawing's, not a heading's ("# 4 rebar at 12 in.").
_HEADING = re.compile(r"^\s*#{1,6}\s+(?!(?<=#\s)\d{1,2}\s+(?:re)?(?:bars?|dowels?|stirrups?|ties?|hoops?|wire|sieve|stone|@))",
                      re.M | re.I)


def models_here() -> bool:
    """PaddleOCR-VL's weights are in the engines' models folder (what the installer looks for)."""
    return (VL_MODELS / _DONE).is_file()


def fetch_models() -> None:
    """Download PaddleOCR-VL into VL_MODELS; the `_DONE` mark is written last, so a download cut off half way is
    finished next time rather than used. Run by the installer, in this Python (.venv-torch)."""
    if not models_here():
        from huggingface_hub import snapshot_download

        snapshot_download(VL, local_dir=str(VL_MODELS), allow_patterns=VL_FILES)
        (VL_MODELS / _DONE).write_text("downloaded\n", encoding="utf-8")


def available_paddleocr_vl() -> tuple[bool, str]:
    """Ready only with its weights downloaded, and a transformers that knows the model (5 or newer)."""
    import transformers

    if int(transformers.__version__.split(".")[0]) < 5:
        return False, f"it needs transformers 5 (this is {transformers.__version__}): Install PDF engines again"
    if not models_here():
        return False, NOT_DOWNLOADED
    return True, f"PaddleOCR-VL-1.8 (transformers {transformers.__version__})"


def plain(text: str) -> str:
    """The model's text with its LaTeX signs as characters and its math brackets gone, Markdown marks left out.

    >>> plain(r"• Slope ≤ 5.0%; tolerance \\(\\pm 0.02\\) ft on inverts.")
    '• Slope ≤ 5.0%; tolerance ± 0.02 ft on inverts.'
    >>> plain("## 2. Criteria"), plain(r"$12+50$ to $\\geq 3$"), plain(r"Curve C-1: \\Delta = 12°30'")
    ('2. Criteria', '12+50 to ≥ 3', "Curve C-1: Δ = 12°30'")

    Money keeps its dollar sign, and a bar size its number sign:

    >>> plain("CO 4: $12,500 and $13,000"), plain(r"a total of \\$1,200.00"), plain("# 4 rebar at 12 in.")
    ('CO 4: $12,500 and $13,000', 'a total of $1,200.00', '# 4 rebar at 12 in.')
    >>> plain(r"$\\frac{3}{4}$ in. \\text{stone}, 40 $\\mathrm{ft}^{2}$, 50\\% \\& 6\\,in."), plain(r"$12^{\\circ}30^{\\prime}$")
    ('3/4 in. stone, 40 ft², 50% & 6 in.', "12°30'")
    """
    text = re.sub(r"\\[()\[\]]", "", text)
    text = _MATH.sub(r"\2", text).replace(r"\$", "$")
    for _ in range(3):              # one inside another: \frac{\text{in}}{12}
        text = _FRAC.sub(r"\1/\2", _WRAPPED.sub(r"\1", text))
    text = re.sub(r"\\(?:left|right)(?![A-Za-z])", "", text)
    text = re.sub(r"\\(?:[,;:! ]|quad|qquad)(?![A-Za-z])|\\(?:[,;:! ])", " ", text)
    text = re.sub(r"\\([&#_{}])", r"\1", text)
    text = re.sub(r"\^\s*\{?\s*((?:\\prime\s*)+)\}?", lambda m: "'\""[m.group(1).count("prime") > 1], text)
    for latex, sign in sorted(LATEX.items(), key=lambda kv: -len(kv[0])):
        text = re.sub(re.escape(latex) + r"(?![A-Za-z])", sign, text)
    text = text.replace("^{°}", "°").replace("^°", "°")
    text = _RAISED.sub(lambda m: (m.group(1) or m.group(2)).translate(_RAISED_SIGNS), text)
    text = re.sub(r"_\{([^{}]*)\}", r"\1", text)
    text = _HEADING.sub("", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def _model():
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.set_num_threads(max(1, int(os.environ.get("PDF_CROSSCHECK_THREADS", "1") or 1)))
    where = device()
    # On the card in bfloat16, as the model card runs it (half the memory); on the processor in float32.
    dtype = torch.bfloat16 if where == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    model = AutoModelForImageTextToText.from_pretrained(str(VL_MODELS), dtype=dtype).to(where).eval()
    return AutoProcessor.from_pretrained(str(VL_MODELS)), model


def read_paddleocr_vl(pdf: Path, pages: list[int], work: Path, infos) -> list[PageReading]:
    """Each page's text as the model writes it, a line of words per line, in its own reading order."""
    import torch
    from PIL import Image

    processor, model = _model()
    sizes = {i.page: (i.width, i.height) for i in infos}
    found = []
    for number in pages:
        with Image.open(render.page_image(pdf, number, work)) as picture:
            image = picture.convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": PROMPT}]}]
        inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                                               return_tensors="pt").to(model.device)
        with torch.inference_mode():
            outputs = model.generate(**inputs, max_new_tokens=MAX_TOKENS)
        said = outputs[0, inputs["input_ids"].shape[-1]:]
        text = processor.decode(said, skip_special_tokens=True)
        # LASTING: it would stop at the same place next time, so the reading is kept, with this said (compose.py).
        cut = (f"{LASTING}its answer reached its limit of {MAX_TOKENS} tokens, so the end of the page is missing from "
               "its reading") if len(said) >= MAX_TOKENS else ""
        words = []
        for line_no, line in enumerate((l for l in plain(text).splitlines() if l.strip()), start=1):
            words += [Word(w, line=line_no) for w in line.split()]
        found.append(PageReading(number, *sizes[number], words, note=cut))
    return found
