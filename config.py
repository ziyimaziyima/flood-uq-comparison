"""Data locations and case settings.

Set FLOOD_DATA and FLOOD_OUTPUT (environment variables) or edit DATA_ROOT and
OUTPUT_ROOT below. Paths in CASES are relative to DATA_ROOT.

Expected data for each case:
  inputs.csv   input samples, column "ID" = 1..10000 plus the input columns
  max_5m/      LISFLOOD-FP maximum depth grids at 5 m  (e.g. MC_Inverurie_00001.max)
  max_10m/     the same events at 10 m
  fmc_npy/     5 m FMC maps as sparse .npy + .json (e.g. MC_Inverurie_00001.npy)
"""
import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get("FLOOD_DATA", "data"))
OUTPUT_ROOT = Path(os.environ.get("FLOOD_OUTPUT", "results"))

_DON = ("Don_peak_m3s", "Urie_peak_m3s")
_CLYDE = ("upstream1_Qmax_after_extend", "upstream2_Qmax_after_shift", "upstream3_Qmax_after_shift")

CASES = {
    "inverurie_2d": dict(
        site="Inverurie", label="Don-2D", dim=2, columns=_DON,
        modes=6, degree=3,                 # POD modes and Kriging trend degree
        cost_lf=1 / 3, cost_hf=2 / 3,      # hours per 10 m / 5 m run
        ak_n=150,                          # selected AK training size (5 m)
        mfmc_n_lf=174, mfmc_n_hf=110,      # selected MFMC 10 m prefix and paired 5 m size
    ),
    "inverurie_3d": dict(
        site="Inverurie", label="Don-3D", dim=3, columns=_DON + ("lag_min",),
        modes=8, degree=3, cost_lf=0.75, cost_hf=1.5,
        ak_n=210, mfmc_n_lf=158, mfmc_n_hf=145,
    ),
    "glasgow_3d": dict(
        site="Glasgow", label="Clyde-3D", dim=3, columns=_CLYDE,
        modes=8, degree=1, cost_lf=0.5, cost_hf=1.0,
        ak_n=150, mfmc_n_lf=155, mfmc_n_hf=109,
    ),
    "glasgow_5d": dict(
        site="Glasgow", label="Clyde-5D", dim=5,
        columns=_CLYDE + ("NorthCalder_lag_min", "RottenCalder_lag_min"),
        modes=10, degree=1, cost_lf=1.0, cost_hf=2.0,
        ak_n=209, mfmc_n_lf=250, mfmc_n_hf=139,
    ),
}

# Folder of each case under DATA_ROOT (change if your data are organised differently).
for _key, _c in CASES.items():
    _c.setdefault("input_csv", f"{_key}/inputs.csv")
    _c.setdefault("hf_dir", f"{_key}/max_5m")
    _c.setdefault("lf_dir", f"{_key}/max_10m")
    _c.setdefault("fmc_dir", f"{_key}/fmc_npy")

# Active learning
AL_MAX_HF_AK = 400          # observation range of AK (5 m samples)
AL_MAX_LF_MFMC = 400        # observation range of MFMC (10 m samples)
AL_MAX_HF_MFMC = 200        # observation range of MFMC (5 m samples)

# MLMC
MLMC_EPSILON = 0.02         # target sampling RMSE of water depth (m)
MLMC_WARMUP = (20, 20)      # warm-up samples at level 0 and level 1
