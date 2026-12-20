"""Final AK and MFMC surrogates and prediction of the 5 m maps of all input samples.

The training set is the first n samples of the active-learning sequence. POD
and the Kriging models are refitted on this set (covariance parameters chosen
again by cross-validation), the POD coefficients are predicted for every input
sample, and the reconstructed 5 m maps are written as sparse .npy files.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .grid_io import find_grid, read_grid, upsample
from .kriging import fit_uk, minmax_box, prediction_vector
from .pod import center_gram, gram_matrix_raw, gram_pod

POD_CHUNK = 16384
BATCH = 100
GEOMETRY = ("nrows", "ncols", "cell", "xll", "yll")


# --------------------------------------------------------------------- output
def write_prediction(path, grid, meta):
    """Positive depths of one map as a structured (index, depth) array, plus a .json header."""
    flat = np.asarray(grid, np.float32).ravel()
    if not np.isfinite(flat).all():
        raise RuntimeError(f"non-finite reconstructed map: {path}")
    idx = np.flatnonzero(flat > 0)
    idx_dtype = np.uint32 if flat.size <= np.iinfo(np.uint32).max else np.uint64
    sparse = np.empty(len(idx), dtype=[("index", idx_dtype), ("depth", np.float32)])
    sparse["index"] = idx
    sparse["depth"] = flat[idx]
    md = dict(meta)
    md.update(storage="per_event_positive_sparse_v1", full_shape=list(np.shape(grid)), threshold_m=0.0)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.save(f, sparse, allow_pickle=False)
    os.replace(tmp, path)
    path.with_name(path.name + ".json").write_text(json.dumps(md, indent=2), encoding="utf-8")


def _done(path):
    return path.is_file() and path.with_name(path.name + ".json").is_file()


# ----------------------------------------------------------------- components
def _read(path, label, event, shape=None, meta=None):
    a, m = read_grid(path)
    if a is None:
        raise RuntimeError(f"{label} map of event {event} is unreadable: {path}")
    if shape is not None and a.shape != shape:
        raise RuntimeError(f"{label} map of event {event} has shape {a.shape}, expected {shape}")
    if meta is not None:
        for k in GEOMETRY:
            if not np.isclose(float(m[k]), float(meta[k]), atol=.001, rtol=0):
                raise RuntimeError(f"{label} map of event {event}: grid {k} differs")
    return a, m


def fit_component(case, X, ids, S, out_dir):
    """POD of the snapshots S (rows = ids, 1-based), Kriging of the coefficients, and
    predicted coefficients for all rows of X."""
    U, Y, mean, energy, _ = gram_pod(S, case.modes, center=True, chunk=POD_CHUNK)
    lo, rg = minmax_box(X)
    kg = fit_uk((X[np.asarray(ids) - 1] - lo) / rg, Y, case.dim, case.degree)
    coef = np.empty((len(X), case.modes))
    for j in range(0, len(X), BATCH):
        xs = (X[j:j + BATCH] - lo) / rg
        z = np.column_stack([prediction_vector(m, xs) for m in kg["models"]])
        coef[j:j + BATCH] = z * kg["sd"] + kg["mu"]
    if not np.isfinite(coef).all():
        raise RuntimeError("non-finite predicted POD coefficients")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(kg["params"]).to_csv(out_dir / "covariance_parameters.csv", index=False)
    np.savetxt(out_dir / "train_ids_1based.txt", ids, fmt="%d")
    np.savez(out_dir / "surrogate.npz", modes=U, mean=mean, energy=energy, train_coefficients=Y,
             coefficients=coef)
    retained = float(energy[case.modes - 1])
    print(f"POD with {case.modes} modes on {len(ids)} samples: energy {retained:.6f}", flush=True)
    return dict(U=U, mean=mean, coefficients=coef), retained


def _load_component(d):
    with np.load(d / "surrogate.npz") as z:
        return dict(U=z["modes"].astype(np.float64), mean=z["mean"].astype(np.float64),
                    coefficients=z["coefficients"])


def _ordered_ids(path, n):
    ids = np.loadtxt(path, dtype=np.int64).reshape(-1)
    if len(ids) < n:
        raise RuntimeError(f"{path} holds {len(ids)} samples, {n} requested")
    return [int(i) for i in ids[:n]]


# ------------------------------------------------------------------- AK / MFMC
def fit_ak(case, X, al_dir, out_dir):
    ids = _ordered_ids(Path(al_dir) / "model" / "train_ids_all_ordered_1based.txt", case.ak_n)
    paths = [find_grid(case.hf_root, i) for i in ids]
    first, meta = _read(paths[0], "5 m", ids[0])
    shape = first.shape
    tmp = out_dir / "_snapshots.dat"
    out_dir.mkdir(parents=True, exist_ok=True)
    S = np.memmap(tmp, mode="w+", dtype=np.float32, shape=(len(ids), first.size))
    try:
        for j, (i, p) in enumerate(zip(ids, paths)):
            S[j] = _read(p, "5 m", i, shape, meta)[0].ravel()
        S.flush()
        comp, retained = fit_component(case, X, ids, S, out_dir / "model")
    finally:
        S._mmap.close()
        del S
        tmp.unlink(missing_ok=True)
    pd.DataFrame([dict(n_5m=len(ids), retained_energy=retained)]).to_csv(
        out_dir / "model" / "selected_sample_size.csv", index=False)
    (out_dir / "model" / "grid.json").write_text(json.dumps(dict(shape=list(shape), meta=meta)))


def fit_mfmc(case, X, al_dir, out_dir):
    src = Path(al_dir) / "model"
    lf_prefix = _ordered_ids(src / "train_ids_10m_all_ordered_1based.txt", case.mfmc_n_lf)
    hf_ids = _ordered_ids(src / "train_ids_5m_all_ordered_1based.txt", case.mfmc_n_hf)
    lf_ids = list(dict.fromkeys(lf_prefix + hf_ids))    # 10 m partners of the paired samples added
    first, meta = _read(find_grid(case.hf_root, hf_ids[0]), "5 m", hf_ids[0])
    shape = first.shape
    P = first.size
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_l, tmp_r = out_dir / "_lf.dat", out_dir / "_res.dat"
    L = R = None
    try:
        L = np.memmap(tmp_l, mode="w+", dtype=np.float32, shape=(len(lf_ids), P))
        pos, lf_shape, lf_meta = {}, None, None
        for j, i in enumerate(lf_ids):
            a, m = _read(find_grid(case.lf_root, i), "10 m", i, lf_shape, lf_meta)
            if lf_shape is None:
                lf_shape, lf_meta = a.shape, m
            L[j].reshape(shape)[:] = upsample(a, shape)
            pos[i] = j
        L.flush()
        w = np.clip(np.linalg.eigvalsh(center_gram(gram_matrix_raw(L[:len(lf_prefix)], POD_CHUNK)))[::-1], 0, None)
        prefix_energy = float(w[:case.modes].sum() / max(w.sum(), np.finfo(float).eps))
        lf, lf_energy = fit_component(case, X, lf_ids, L, out_dir / "model" / "lf")
        R = np.memmap(tmp_r, mode="w+", dtype=np.float32, shape=(len(hf_ids), P))
        for j, i in enumerate(hf_ids):
            h, _ = _read(find_grid(case.hf_root, i), "5 m", i, shape, meta)
            np.subtract(h, L[pos[i]].reshape(shape), out=R[j].reshape(shape))
        R.flush()
        res, res_energy = fit_component(case, X, hf_ids, R, out_dir / "model" / "residual")
    finally:
        for mm, p in ((L, tmp_l), (R, tmp_r)):
            if mm is not None:
                mm._mmap.close()
            p.unlink(missing_ok=True)
    pd.DataFrame([dict(n_10m_prefix=len(lf_prefix), n_10m=len(lf_ids), n_5m=len(hf_ids),
                       retained_energy_10m_prefix=prefix_energy, retained_energy_10m=lf_energy,
                       retained_energy_residual=res_energy)]).to_csv(
        out_dir / "model" / "selected_sample_size.csv", index=False)
    (out_dir / "model" / "grid.json").write_text(json.dumps(dict(shape=list(shape), meta=meta)))


def predict(method, out_dir, n_pred=None, progress=500):
    """Reconstruct the 5 m maps from the fitted surrogate(s); negative depths are set to zero."""
    d = out_dir / "model"
    grid = json.loads((d / "grid.json").read_text())
    shape, meta = tuple(grid["shape"]), grid["meta"]
    comps = [_load_component(d)] if method == "ak" else [_load_component(d / "lf"), _load_component(d / "residual")]
    n = len(comps[0]["coefficients"]) if n_pred is None else n_pred
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i in range(n):
        path = pred_dir / f"predicted_{i + 1:05d}.npy"
        if not _done(path):
            g = np.zeros(int(np.prod(shape)))
            for c in comps:
                g += c["U"] @ c["coefficients"][i]
                g += c["mean"]
            np.maximum(g, 0, out=g)
            write_prediction(path, g.reshape(shape), meta)
        if (i + 1) % progress == 0 or i + 1 == n:
            print(f"predicted {i + 1}/{n} ({time.time() - t0:.0f} s)", flush=True)
    return pred_dir
