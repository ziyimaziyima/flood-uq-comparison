# Surrogate-based, multilevel or multifidelity Monte Carlo for flood uncertainty quantification

Code for the paper *Surrogate-Based, Multi-level, or Multi-fidelity Monte Carlo Approach for
Uncertainty Quantification?* (Ma, Siripatana and Beevers, submitted to Stochastic Environmental
Research and Risk Assessment).

Three methods are compared with a full Monte Carlo (FMC) reference of 10,000 LISFLOOD-FP
simulations at 5 m:

- **AK**: active learning Kriging of the 5 m maximum depth maps (POD + universal Kriging)
- **MFMC**: multifidelity Monte Carlo, 10 m surrogate + surrogate of the 5 m - 10 m residual
- **MLMC**: two-level multilevel Monte Carlo (10 m level, 5 m correction)

for four scenarios:

| Case | Label | Uncertain inputs |
|---|---|---|
| `inverurie_2d` | Don-2D | Don and Urie peak discharges |
| `inverurie_3d` | Don-3D | + Urie-Don timing lag |
| `glasgow_3d` | Clyde-3D | Clyde, North Calder and Rotten Calder peak discharges |
| `glasgow_5d` | Clyde-5D | + North Calder-Clyde and Rotten Calder-Clyde lags |

## Layout

```
config.py            data paths and case settings
flooduq/             methods
    grid_io.py       reading of LISFLOOD-FP grids
    pod.py           POD by the method of snapshots, convergence curves
    kriging.py       universal Kriging with cross-validated covariance
    sampling.py      warm-up design and batch selection
    ak.py            AK active learning
    mfmc.py          MFMC active learning
    predict.py       final surrogates and prediction of all samples
    evaluate.py      comparison with FMC (MAE, JS, PFM, mean, STD)
    mlmc.py          MLMC sampling and estimators
cases/<case>/        ak.py, mfmc.py, mlmc.py for each scenario
figures/             figures and statistics of the paper
```

## Requirements

Python 3.10 or later and the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

## Data

This repository contains the analysis code only. The LISFLOOD-FP simulation outputs and
full Monte Carlo (FMC) datasets are not included because of their size. To run the workflows,
supply the corresponding local model outputs and input samples. Set the data and output
folders using environment variables, or edit `config.py`:

```
export FLOOD_DATA=/path/to/data
export FLOOD_OUTPUT=/path/to/results
```

On Windows PowerShell, use:

```powershell
$env:FLOOD_DATA = "C:\path\to\data"
$env:FLOOD_OUTPUT = "C:\path\to\results"
```

Each case folder in `FLOOD_DATA` is expected to contain

```
<case>/inputs.csv    column ID (1..10000) and the input columns listed in config.py
<case>/max_5m/       maximum depth grids at 5 m (ESRI ASCII), e.g. MC_Inverurie_00001.max
<case>/max_10m/      the same events at 10 m
<case>/fmc_npy/      5 m maps as sparse .npy (index, depth) + .json header
```

For the full paper comparison, supply all 10,000 events with IDs 1–10,000 for each case.
Invalid or missing files are logged or skipped by the original workflows; check the
reported event counts and ensure the same FMC event IDs are represented in each method
before comparing the results.

## Running

AK and MFMC have four stages, run in order by default:

```
python cases/inverurie_2d/ak.py                  # all stages
python cases/inverurie_2d/ak.py --stage active   # active learning to 400 samples
python cases/inverurie_2d/ak.py --stage fit      # final surrogate on the selected samples
python cases/inverurie_2d/ak.py --stage predict  # 5 m maps of all 10,000 samples
python cases/inverurie_2d/ak.py --stage evaluate # comparison with FMC
```

`cases/<case>/mfmc.py` works in the same way (active learning to 400 samples at 10 m and 200 at
5 m). After the `active` stage, `active_learning/model/pod_convergence*.png` and
`pod_prefix_convergence*.csv` show the POD convergence; the training-set sizes used in the paper
are set in `config.py` (`ak_n`, `mfmc_n_lf`, `mfmc_n_hf`).

MLMC:

```
python cases/inverurie_2d/mlmc.py                # FMC reference, adaptive sampling, estimates
python cases/inverurie_2d/mlmc.py --stage scan   # sample sizes for several tolerances
```

The tolerance and the warm-up sizes are `MLMC_EPSILON = 0.02` m and `MLMC_WARMUP = (20, 20)` in
`config.py`.

Figures and the statistics quoted in the paper, after all cases have been run:

```
python figures/run_all.py
```

## Outputs

For each case in `FLOOD_OUTPUT/<case>/`:

```
ak/active_learning/model/   sample order, POD convergence, covariance parameters
ak/model/                   final POD modes, Kriging parameters, predicted coefficients
ak/predictions/             predicted 5 m maps (sparse .npy)
ak/evaluation/              AK_maps.npz, summary.csv, per-event errors
mfmc/...                    the same for MFMC (model/lf and model/residual)
mlmc/eps0.02_.../           MLMC samples and convergence history
mlmc/evaluation/            MLMC_maps.npz, cost_summary.csv
fmc_reference/              FMC statistics used by MLMC
```

The sampling algorithms use fixed random seeds by default. Exact numerical reproduction
also depends on the supplied data and software versions.

## Settings used in the paper

| Case | POD modes | Trend degree | AK (5 m) | MFMC 10 m prefix / 5 m | Cost 10 m / 5 m (h) |
|---|---|---|---|---|---|
| Don-2D | 6 | 3 | 150 | 174 / 110 | 1/3 / 2/3 |
| Don-3D | 8 | 3 | 210 | 158 / 145 | 0.75 / 1.5 |
| Clyde-3D | 8 | 1 | 150 | 155 / 109 | 0.5 / 1.0 |
| Clyde-5D | 10 | 1 | 209 | 250 / 139 | 1.0 / 2.0 |
