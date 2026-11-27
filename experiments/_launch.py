"""Enable direct script execution from a checkout."""

from pathlib import Path
import sys


def enable_direct_execution():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
