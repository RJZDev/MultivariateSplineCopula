"""3D ASE experiment for the gumbel copula. Run: python run_gumbel.py --N 100 --reps 100"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main("gumbel"))
