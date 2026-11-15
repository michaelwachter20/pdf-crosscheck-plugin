"""Lets the tests run from a checkout without installing: the package in src/ is put on the import path."""

import sys
from pathlib import Path

SRC = str(Path(__file__).resolve().parent.parent / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
