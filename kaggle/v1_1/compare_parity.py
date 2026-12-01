#!/usr/bin/env python3
"""Stable CLI entry point for the v1.1 parity comparator.

This wrapper only fixes import resolution and delegates to
``compare_9b_parity.main``. It contains no execution logic of its own.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare_9b_parity import main


if __name__ == "__main__":
    raise SystemExit(main())
