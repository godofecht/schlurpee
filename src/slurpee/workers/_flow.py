"""Load only the standard-library runtime in isolated backend environments."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from slurpee.runtime import execute, lib
