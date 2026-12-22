"""The NVIDIA video card, for the AI models (the PyTorch engines): whether there is one they can use, how much of its
memory is free now, which CUDA its driver runs, and whether the engines' PyTorch is the build that can use it.

Only the AI model uses a card, and only an NVIDIA one (PyTorch's CUDA builds): PaddleOCR-VL. The other engines
(Tesseract, RapidOCR, docTR, the text-layer readers) take seconds a page on the processor and have no use for one.

The card is shared: Civil 3D, a browser or Teams may hold gigabytes of its memory, and an engine that runs out of it
fails. So the card's free memory is read when an engine is about to start (`nvidia-smi`, which comes with NVIDIA's
driver), and an engine goes on the card only when what it needs is free there with room to spare
(`choose_device`); otherwise it runs on the processor as before. An engine is never moved half way through.

PDF_CROSSCHECK_DEVICE=cpu keeps every engine on the processor (and has the installer put in PyTorch's CPU build);
`cuda` or unset lets them use the card when they fit.

Standard library only: the planner and the installer run in the plug-in's own Python, which hasn't PyTorch.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
MARGIN_GB = 0.75            # left free on the card for the programs already using it (Windows draws the screen there)
SMALLEST_GB = 4.0           # a card with less memory than this isn't worth PyTorch's CUDA build (2.5 GB to download)
SETTING = "PDF_CROSSCHECK_DEVICE"


@dataclass(frozen=True)
class Card:
    name: str
    total_gb: float
    free_gb: float
    cuda: str               # the newest CUDA its driver runs ("13.4"), "" when it doesn't say
    uuid: str = ""          # its own id ("GPU-1f2e..."): with two cards, PyTorch's first one may be the other


def allowed() -> bool:
    """Whether the AI models may use a card at all (PDF_CROSSCHECK_DEVICE isn't `cpu`)."""
    return os.environ.get(SETTING, "").strip().lower() not in ("cpu", "none", "off", "no")


def _smi() -> str | None:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    for folder in (Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32",
                   Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA Corporation" / "NVSMI"):
        if (folder / "nvidia-smi.exe").is_file():
            return str(folder / "nvidia-smi.exe")
    return None


def parse_cards(listing: str, cuda: str = "") -> list[Card]:
    """`nvidia-smi --query-gpu=name,memory.total,memory.free,uuid --format=csv,noheader,nounits` as cards (MiB to GB).

    >>> parse_cards("NVIDIA RTX A1000, 8188, 3679, GPU-1f2e\\n", "13.4")
    [Card(name='NVIDIA RTX A1000', total_gb=8.0, free_gb=3.6, cuda='13.4', uuid='GPU-1f2e')]
    >>> parse_cards("")
    []
    """
    cards = []
    for line in listing.splitlines():
        parts = [p.strip() for p in line.rsplit(",", 3)]
        if len(parts) == 4 and parts[1].replace(".", "").isdigit() and parts[2].replace(".", "").isdigit():
            cards.append(Card(parts[0], round(float(parts[1]) / 1024, 1), round(float(parts[2]) / 1024, 1), cuda,
                              parts[3]))
    return cards


def driver_cuda(header: str) -> str:
    """The newest CUDA the driver runs, from nvidia-smi's header ("CUDA Version: 12.4", newer drivers "CUDA UMD
    Version: 13.4").

    >>> driver_cuda("| NVIDIA-SMI 616.92   KMD Version: 616.92   CUDA UMD Version: 13.4 |"), driver_cuda("nothing")
    ('13.4', '')
    """
    found = re.search(r"CUDA (?:UMD )?Version:\s*([\d.]+)", header)
    return found.group(1) if found else ""


def cards() -> list[Card]:
    """The NVIDIA cards and their memory free now; [] without an NVIDIA driver."""
    smi = _smi()
    if not smi:
        return []
    try:
        listing = subprocess.run([smi, "--query-gpu=name,memory.total,memory.free,uuid",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20, creationflags=NO_WINDOW)
        header = subprocess.run([smi], capture_output=True, text=True, timeout=20, creationflags=NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired):
        return []
    if listing.returncode != 0:
        return []
    return parse_cards(listing.stdout, driver_cuda(header.stdout))


def best() -> Card | None:
    """The NVIDIA card with the most memory, when there is one worth using (SMALLEST_GB or more)."""
    found = sorted(cards(), key=lambda c: c.total_gb, reverse=True)
    return found[0] if found and found[0].total_gb >= SMALLEST_GB else None


def torch_build(venv: Path) -> str:
    """Which CUDA the PyTorch in `venv` was built for ("13.2"), "" for the CPU build or none: read from its
    version.py, without starting that Python."""
    try:
        text = (venv / "Lib" / "site-packages" / "torch" / "version.py").read_text(encoding="utf-8")
    except OSError:
        return ""
    found = re.search(r"^cuda\s*(?::[^=]*)?=\s*['\"]([\d.]+)['\"]", text, re.M)
    return found.group(1) if found else ""


def choose_device(gpu_gb: float, venv: Path, card: Card | None = None) -> tuple[str, str]:
    """Where an engine about to start runs: ("cuda", why) on the card when it may use one, the engines' PyTorch can,
    and `gpu_gb` is free there with MARGIN_GB to spare; else ("cpu", why). `card` is read now when not given.

    >>> from pathlib import Path
    >>> choose_device(0.0, Path("."), Card("NVIDIA RTX A1000", 8.0, 6.0, "13.4"))[0]
    'cpu'
    """
    if not gpu_gb:
        return "cpu", "it doesn't use a video card"
    if not allowed():
        return "cpu", f"{SETTING} keeps it on the processor"
    if not torch_build(venv):
        return "cpu", "PyTorch here is its processor-only build"
    card = card or best()
    if not card:
        return "cpu", "no NVIDIA video card with 4 GB or more"
    if card.free_gb < gpu_gb + MARGIN_GB:
        return "cpu", f"{card.name} has {card.free_gb} GB free and it needs {gpu_gb} GB"
    return "cuda", f"on {card.name}"
