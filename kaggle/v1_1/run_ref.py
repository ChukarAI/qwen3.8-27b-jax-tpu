#!/usr/bin/env python3
"""Stable CLI entry point for the v1.1 PyTorch reference driver.

This wrapper only fixes import resolution and delegates to
``run_9b_ref.main``. It contains no execution logic of its own.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_9b_ref import main


if __name__ == "__main__":
    raise SystemExit(main())
