from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_system import run_named


if __name__ == "__main__":
    run_named("anharmonic_1d", output_dir=Path(__file__).resolve().parent / "outputs")
