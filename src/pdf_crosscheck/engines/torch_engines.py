"""The engines that need PyTorch, run in the plug-in's second Python (.venv-torch), CPU only:

- **EasyOCR**: a detection model (CRAFT) and a recognition model, its own family. Lines, split into words.
- **Florence-2** (base, 0.23 billion parameters; MIT): writes a sentence describing each picture on a page. It runs
  on a laptop's CPU in seconds a picture. It describes; it doesn't vote on words. It's transformers' own Florence-2
  with the weights converted for it (florence-community/Florence-2-base), so no code is downloaded with the model:
  only its weights.

Both are told how many cores they may use (PDF_CROSSCHECK_THREADS, from plan.py). Their models are downloaded the
first time. EasyOCR's go into the plug-in's own `models\\easyocr` folder (not Git), like Docling's, so nothing lands
in the user's profile and removing the plug-in's folder removes them; Florence-2's still go to Hugging Face's cache.
"""

from __future__ import annotations

import os
from pathlib import Path

from ..model import PageReading, words_from_line
from . import render

FLORENCE = "florence-community/Florence-2-base"
# EasyOCR's models and its (unused) custom-network folder: without both, it makes ~\.EasyOCR in the user's profile.
EASYOCR_MODELS = Path(__file__).resolve().parents[3] / "models" / "easyocr"
FLORENCE_TASK = "<DETAILED_CAPTION>"     # a sentence or two: the longest one rambled and guessed numbers


def _threads() -> int:
    return max(1, int(os.environ.get("PDF_CROSSCHECK_THREADS", "1") or 1))


def _sizes(infos) -> dict:
    return {i.page: (i.width, i.height) for i in infos}


# --- EasyOCR ---------------------------------------------------------------------------------------------------------

def available_easyocr() -> tuple[bool, str]:
    import easyocr

    return True, easyocr.__version__


def read_easyocr(pdf: Path, pages: list[int], work: Path, infos) -> list[PageReading]:
    import easyocr
    import torch

    torch.set_num_threads(_threads())
    reader = easyocr.Reader(["en"], gpu=False, verbose=False,
                            model_storage_directory=str(EASYOCR_MODELS / "model"),
                            user_network_directory=str(EASYOCR_MODELS / "user_network"))
    # Its text detector works on the page scaled to `canvas` pixels on the long side; its first layer alone holds 64
    # copies of that picture as numbers (a 2560-pixel page: 1.3 GB in one block), so the page it reads is sized to
    # the memory it may use: full 300 dpi with 6 GB or more, about 150 dpi with 3, about 115 dpi below that.
    cap = float(os.environ.get("PDF_CROSSCHECK_CAP_GB", "0") or 0)
    canvas = 2560 if cap >= 6 else 1600 if cap >= 3 else 1280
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
    import transformers

    return True, f"{FLORENCE} (transformers {transformers.__version__})"


def _florence():
    """Florence-2's processor and model (transformers' own classes: nothing from the model's repository runs)."""
    import torch
    from transformers import AutoProcessor, Florence2ForConditionalGeneration

    torch.set_num_threads(_threads())
    processor = AutoProcessor.from_pretrained(FLORENCE)
    model = Florence2ForConditionalGeneration.from_pretrained(FLORENCE, dtype=torch.float32)
    return processor, model.eval()


def describe(processor, model, image) -> str:
    import torch

    inputs = processor(text=FLORENCE_TASK, images=image.convert("RGB"), return_tensors="pt")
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
