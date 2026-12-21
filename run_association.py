"""Run from the PFSDATAG checkout without setting PYTHONPATH."""
from pathlib import Path
import sys
import os

if __name__ == "__main__":
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root / "src"))
    from evidence.cli import main
    raise SystemExit(main(root))
