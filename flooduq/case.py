"""Case definition, input loading and output folders."""
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

N_POOL = 10000


@dataclass(frozen=True)
class Case:
    key: str
    site: str           # "Inverurie" or "Glasgow" (used in file names)
    label: str          # e.g. "Don-2D"
    dim: int
    columns: tuple
    modes: int
    degree: int
    cost_lf: float
    cost_hf: float
    ak_n: int
    mfmc_n_lf: int
    mfmc_n_hf: int
    input_csv: str
    hf_root: str
    lf_root: str
    fmc_dir: str
    out_root: str

    @property
    def name(self):
        return f"{self.site}_{self.dim}D"

    def out(self, *parts):
        return Path(self.out_root, *parts)


def load_case(key):
    """Build a Case from config.py in the repository root."""
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import config
    c = dict(config.CASES[key])
    data = Path(config.DATA_ROOT)
    return Case(key=key, site=c["site"], label=c["label"], dim=c["dim"], columns=tuple(c["columns"]),
                modes=c["modes"], degree=c["degree"], cost_lf=c["cost_lf"], cost_hf=c["cost_hf"],
                ak_n=c["ak_n"], mfmc_n_lf=c["mfmc_n_lf"], mfmc_n_hf=c["mfmc_n_hf"],
                input_csv=str(data / c["input_csv"]), hf_root=str(data / c["hf_dir"]),
                lf_root=str(data / c["lf_dir"]), fmc_dir=str(data / c["fmc_dir"]),
                out_root=str(Path(config.OUTPUT_ROOT) / key))


def load_inputs(case, n_expected=N_POOL):
    """Input matrix of the full sample pool, rows ordered by ID = 1..N."""
    df = pd.read_csv(case.input_csv, encoding="utf-8-sig")
    if not np.array_equal(df["ID"].to_numpy(), np.arange(1, len(df) + 1)):
        raise RuntimeError("column ID must be 1..N in row order")
    X = df[list(case.columns)].to_numpy(float)
    if not np.isfinite(X).all():
        raise RuntimeError("non-finite inputs")
    if n_expected is not None and len(X) != n_expected:
        raise RuntimeError(f"expected {n_expected} input rows, found {len(X)}")
    return X
