"""Clyde-3D, MLMC. Usage: python cases/glasgow_3d/mlmc.py [--stage fmc|scan|mlmc|maps|all]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flooduq.run import run_mlmc

if __name__ == "__main__":
    run_mlmc("glasgow_3d")
