"""Where an AI model reads, in its worker process: the NVIDIA video card or the processor. A module of its own, in the
engines' Pythons only: the reading's own Python (the plug-in's .venv) hasn't PyTorch."""

from __future__ import annotations

import os


def device() -> str:
    """"cuda" when runner.py chose the video card for this engine (PDF_CROSSCHECK_DEVICE, gpu.choose_device) and this
    PyTorch can reach the card; else "cpu"."""
    if os.environ.get("PDF_CROSSCHECK_DEVICE", "").strip().lower() != "cuda":
        return "cpu"
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"
