"""Makes the repo root importable so tests can reach eval/ (not packaged)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
