"""The engines that need PyTorch, run in the engines' second Python (.venv-torch), on the NVIDIA video card when
runner.py chose it for them (where.device(); gpu.py), else on the processor:

- **EasyOCR**: a detection model (CRAFT) and a recognition model, its own family. Lines, split into words.
- **Florence-2** (base, 0.23 billion parameters; MIT): writes a sentence describing each picture on a page. It runs
  on a laptop's CPU in seconds a picture. It describes; it doesn't vote on words. It's transformers' own Florence-2
  with the weights converted for it (florence-community/Florence-2-base), so no code is downloaded with the model:
  only its weights.

Both are told how many cores they may use (PDF_CROSSCHECK_THREADS, from plan.py). Their models go into the engines
folder's `models\\easyocr` and `models\\florence` (not Git), like Docling's, so nothing lands in the user's profile
and removing the engines folder removes them. The installer's "AI models" part downloads them (fetch_models); a
reading never does: until they're here, each engine says it isn't ready (available_*) and is left out.
"""

from __future__ import annotations

import os
from pathlib import Path

from ..model import PageReading, words_from_line
from . import MODELS as ENGINE_MODELS
from . import render
from .where import device

FLORENCE = "florence-community/Florence-2-base"
# EasyOCR's models and its (unused) custom-network folder: without both, it makes ~\.EasyOCR in the user's profile.
EASYOCR_MODELS = ENGINE_MODELS / "easyocr"
EASYOCR_FILES = ("craft_mlt_25k.pth", "english_g2.pth")   # its text finder and its English reader
# Florence-2's weights as plain files: Hugging Face's own cache would need Windows symbolic links (as for Docling).
FLORENCE_MODELS = ENGINE_MODELS / "florence"
FLORENCE_FILES = ["*.json", "*.safetensors", "*.txt", "*.model"]   # weights, settings and tokenizer; not other formats
_DONE = ".downloaded"                                                  # written once a download has finished


def models_here() -> bool:
    """EasyOCR's and Florence-2's models are in the engines' models folder (what the installer looks for)."""
    return (all((EASYOCR_MODELS / "model" / name).is_file() for name in EASYOCR_FILES)
            and (FLORENCE_MODELS / _DONE).is_file())


def fetch_models() -> None:
    """Download EasyOCR's and Florence-2's models into the engines' models folder, skipping what's already there.
    Run by the installer, in this Python (.venv-torch)."""
    _easyocr_reader()
    _florence_folder()


def _easyocr_reader(on_card: bool = False):
    """EasyOCR's reader, its models in EASYOCR_MODELS (downloaded the first time), on the video card or not."""
    import easyocr

    return easyocr.Reader(["en"], gpu=on_card, verbose=False,
                          model_storage_directory=str(EASYOCR_MODELS / "model"),
                          user_network_directory=str(EASYOCR_MODELS / "user_network"))


def _florence_folder() -> Path:
    """Florence-2's folder, downloading it the first time. The `_DONE` mark is written last, so a download cut off
    half way is finished next time rather than used."""
    if not (FLORENCE_MODELS / _DONE).is_file():
        from huggingface_hub import snapshot_download

        snapshot_download(FLORENCE, local_dir=str(FLORENCE_MODELS), allow_patterns=FLORENCE_FILES)
        (FLORENCE_MODELS / _DONE).write_text("downloaded\n", encoding="utf-8")
    return FLORENCE_MODELS
FLORENCE_TASK = "<DETAILED_CAPTION>"     # a sentence or two: the longest one rambled and guessed numbers


def _threads() -> int:
    return max(1, int(os.environ.get("PDF_CROSSCHECK_THREADS", "1") or 1))


def _sizes(infos) -> dict:
    return {i.page: (i.width, i.height) for i in infos}


# --- EasyOCR ---------------------------------------------------------------------------------------------------------

NOT_DOWNLOADED = "its model isn't downloaded yet: Install PDF engines (the AI models part)"


def available_easyocr() -> tuple[bool, str]:
    """Ready only with its models in the engines folder: a reading never downloads one on its own (downloads are the
    person's choice, asked by the installer)."""
    import easyocr

    if not all((EASYOCR_MODELS / "model" / name).is_file() for name in EASYOCR_FILES):
        return False, NOT_DOWNLOADED
    return True, easyocr.__version__


def read_easyocr(pdf: Path, pages: list[int], work: Path, infos) -> list[PageReading]:
    import torch

    torch.set_num_threads(_threads())
    on_card = device() == "cuda"
    reader = _easyocr_reader(on_card)
    # Its text detector works on the page scaled to `canvas` pixels on the long side; its first layer alone holds 64
    # copies of that picture as numbers (a 2560-pixel page: 1.3 GB in one block), so the page it reads is sized to
    # the memory it may use: full 300 dpi with 6 GB or more, about 150 dpi with 3, about 115 dpi below that. On the
    # video card that block is in the card's memory, which runner.py only chose with room for a 1600-pixel page.
    cap = float(os.environ.get("PDF_CROSSCHECK_CAP_GB", "0") or 0)
    canvas = 1600 if on_card else 2560 if cap >= 6 else 1600 if cap >= 3 else 1280
    sizes = _sizes(infos)
    found = []
    for number in pages:
        words = []
        for n, (corners, text, conf) in enumerate(reader.readtext(str(render.page_image(pdf, number, work)),
                                                                  canvas_size=canvas), start=1):
            xs, ys = [p[0] for p in corners], [p[1] for p in corners]
            box = (render.to_points(min(xs)), render.to_points(min(ys)), render.to_points(max(xs)),
                   render.to_points(max(ys)))
            for word in words_from_line(text, box, conf=round(float(conf), 3)):
                word.block = n      # a piece of a line, not a whole one
                words.append(word)
        found.append(PageReading(number, *sizes[number], words))
    return found


# --- Florence-2 ------------------------------------------------------------------------------------------------------

def available_florence() -> tuple[bool, str]:
    """Ready only once its weights are downloaded (as available_easyocr)."""
    import transformers

    if not (FLORENCE_MODELS / _DONE).is_file():
        return False, NOT_DOWNLOADED
    return True, f"{FLORENCE} (transformers {transformers.__version__})"


def _florence():
    """Florence-2's processor and model (transformers' own classes: nothing from the model's repository runs)."""
    import torch
    from transformers import AutoProcessor, Florence2ForConditionalGeneration

    torch.set_num_threads(_threads())
    folder = str(_florence_folder())
    processor = AutoProcessor.from_pretrained(folder)
    model = Florence2ForConditionalGeneration.from_pretrained(folder, dtype=torch.float32)
    return processor, model.to(device()).eval()


def describe(processor, model, image) -> str:
    import torch

    inputs = processor(text=FLORENCE_TASK, images=image.convert("RGB"), return_tensors="pt").to(model.device)
    with torch.no_grad():
        ids = model.generate(input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"], max_new_tokens=120,
                             num_beams=3, do_sample=False)
    if hasattr(processor, "post_process_generation"):
        text = processor.batch_decode(ids, skip_special_tokens=False)[0]
        answer = processor.post_process_generation(text, task=FLORENCE_TASK, image_size=image.size)
        return str(answer.get(FLORENCE_TASK, "")).strip()
    return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()


def read_florence(pdf: Path, pages: list[int], work: Path, infos) -> list[PageReading]:
    """A sentence for each picture (pdfinfo's pictures: images large enough to matter, without text on them),
    from its crop of the page render."""
    from PIL import Image

    processor, model = _florence()
    by_page = {i.page: i for i in infos}
    found = []
    for number in pages:
        info = by_page[number]
        reading = PageReading(number, info.width, info.height)
        with Image.open(render.page_image(pdf, number, work)) as page_image:
            scale = page_image.width / info.width
            for box in info.pictures:
                crop = page_image.crop(tuple(int(v * scale) for v in box))
                reading.pictures.append({"box": tuple(box), "text": describe(processor, model, crop)})
        found.append(reading)
    return found
