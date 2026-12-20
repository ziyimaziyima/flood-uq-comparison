"""Clyde-5D, MFMC. Usage: python cases/glasgow_5d/mfmc.py [--stage active|fit|predict|evaluate|all]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flooduq.run import run_surrogate

if __name__ == "__main__":
    run_surrogate("glasgow_5d", "mfmc")
