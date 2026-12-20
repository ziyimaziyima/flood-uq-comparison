"""Loading the evaluation maps written by the case scripts."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

OUT = Path(config.OUTPUT_ROOT) / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def load(city, dim, method, keys):
    """Maps of one case and method, e.g. load("Inverurie", "2D", "AK", ["pfm_true"])."""
    folder = Path(config.OUTPUT_ROOT) / f"{city.lower()}_{dim.lower()}" / method.lower() / "evaluation"
    path = folder / f"{method.upper()}_maps.npz"
    settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    with np.load(path) as z:
        maps = {k: z[k] for k in keys}
    return maps, settings, str(path)
