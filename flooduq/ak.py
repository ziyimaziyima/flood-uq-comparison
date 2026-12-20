"""Active learning Kriging (AK): active learning of the 5 m POD-Kriging surrogate.

The training set is grown to a fixed observation range (default 400 samples).
The POD convergence curves of all prefixes of the selected sequence are then
written, from which the training-set size is chosen (see config.py).
"""
import json
import os

import numpy as np
import pandas as pd

from .grid_io import find_grid, read_grid
from .kriging import fit_uk
from .pod import (gram_matrix_raw, gram_pod, plot_pod_convergence, prefix_curves, prefix_sizes,
                  select_stable_n)
from .sampling import TUNE_MIN_N, candidate_subset, diverse, make_rng, stratified_ids

N_INIT = 40          # warm-up design
MAX_CANDIDATES = 500
TOP_M = 200
BATCH = 10
PIXEL_CHUNK = 1000
POD_CHUNK = 16384
POD_EVAL_STEP = 20
TAIL_FRAC = .25
STABLE_CHECKS = 2


def _scale(X, lo, hi):
    rg = (hi - lo).copy()
    rg[rg == 0] = 1.0
    return (X - lo) / rg


def _subspace_distance(U_new, U_old, k):
    k = min(k, U_new.shape[1], U_old.shape[1])
    if k < 1:
        return np.nan
    q1 = np.linalg.qr(U_new[:, :k])[0]
    q2 = np.linalg.qr(U_old[:, :k])[0]
    s = np.linalg.svd(q1.T @ q2, compute_uv=False)
    return float(np.sqrt(max(0.0, 1.0 - float(np.min(s)) ** 2)))


def max_pixel_variance(U, kg, Xc):
    """Maximum pixel-wise predictive variance, max_p sum_m U_pm^2 Var(a_m), of each candidate."""
    P, K = U.shape
    v = np.zeros((K, len(Xc)))
    for m, model in enumerate(kg["models"]):
        v[m] = model(Xc.T, return_var=True)[1] * kg["sd"][m] ** 2
    out = np.full(len(Xc), -np.inf)
    for s in range(0, P, PIXEL_CHUNK):
        block = (U[s:s + PIXEL_CHUNK].astype(np.float64) ** 2) @ v
        out = np.maximum(out, block.max(axis=0))
    return out


def run(case, X, max_hf, out_dir):
    if max_hf < N_INIT:
        raise ValueError(f"the observation range must be at least {N_INIT}")
    model_dir = os.path.join(out_dir, "model")
    os.makedirs(model_dir, exist_ok=True)
    rng = make_rng()
    n_all = len(X)
    lo, hi = X.min(axis=0), X.max(axis=0)
    Xu = _scale(X, lo, hi)

    def read(i):
        a, meta = read_grid(find_grid(case.hf_root, i + 1))
        return (None, None) if a is None else (a.reshape(-1), a.shape)

    # warm-up design
    valid = np.asarray([i for i in range(n_all) if find_grid(case.hf_root, i + 1)], dtype=int)
    design = stratified_ids(valid, Xu, N_INIT, rng).tolist()
    tried = set(design)
    store_path = os.path.join(model_dir, "_snapshots.dat")
    S, shape, ids = None, None, []
    for i in design:
        vec, sh = read(i)
        if vec is None:
            continue
        if S is None:
            shape = sh
            S = np.memmap(store_path, dtype=np.float32, mode="w+", shape=(max_hf, vec.size))
        elif sh != shape:
            continue
        S[len(ids)] = vec
        ids.append(i)
    while len(ids) < N_INIT and S is not None:      # replace unreadable maps
        extra = stratified_ids(valid, Xu, N_INIT - len(ids), rng, exclude=tried)
        if len(extra) == 0:
            break
        for i in extra.tolist():
            tried.add(i)
            vec, sh = read(i)
            if vec is not None and sh == shape:
                S[len(ids)] = vec
                ids.append(i)
    if len(ids) < N_INIT:
        raise RuntimeError(f"only {len(ids)} readable maps for the warm-up design")

    used = np.zeros(n_all, dtype=bool)
    used[ids] = True
    U, Y, _, energy, _ = gram_pod(S[:len(ids)], case.modes, center=True, chunk=POD_CHUNK)
    print(f"AK warm-up: {len(ids)} samples, grid {shape}, "
          f"energy of {case.modes} modes {energy[case.modes - 1]:.6f}", flush=True)
    kg = fit_uk(_scale(X[ids], lo, hi), Y, case.dim, case.degree)
    best, tuned_n = kg["params"], len(ids)
    pd.DataFrame(best).to_csv(os.path.join(model_dir, "best_cov_params_per_mode.csv"), index=False)

    history = []
    records = [dict(round=0, n_train=len(ids), delta_energy=np.nan, delta_subspace=np.nan,
                    retained_energy=float(energy[case.modes - 1]))]
    rounds = [dict(round=0, hf_ids_1based=[i + 1 for i in ids])]
    U_prev, e_prev = U.copy(), energy.copy()

    def save_records():
        pd.DataFrame(records).to_csv(os.path.join(model_dir, "pod_sample_convergence.csv"), index=False)
        with open(os.path.join(model_dir, "sample_ids_by_round.json"), "w", encoding="utf-8") as f:
            json.dump(rounds, f)

    save_records()
    r = 0
    while len(ids) < max_hf:
        r += 1
        n_before = len(ids)
        available = np.asarray([i for i in np.where(~used)[0] if find_grid(case.hf_root, int(i) + 1)], dtype=int)
        if available.size == 0:
            print("no unused candidates left", flush=True)
            break
        cand = candidate_subset(available, MAX_CANDIDATES, rng)
        score = max_pixel_variance(U, kg, _scale(X[cand], lo, hi))
        added = 0
        for i in (int(j) for j in diverse(cand, score, Xu, BATCH, TOP_M)):
            if len(ids) >= max_hf or used[i]:
                continue
            vec, sh = read(i)
            if vec is None or sh != shape:
                continue
            S[len(ids)] = vec
            ids.append(i)
            used[i] = True
            added += 1
        history.append(dict(round=r, n_train_before=n_before, max_uncertainty=float(score.max()),
                            p95_uncertainty=float(np.quantile(score, .95)),
                            mean_uncertainty=float(score.mean()), added=added))
        if added == 0:
            print("no readable new maps; stopping", flush=True)
            break

        U, Y, _, energy, _ = gram_pod(S[:len(ids)], case.modes, center=True, chunk=POD_CHUNK)
        Xs = _scale(X[ids], lo, hi)
        if tuned_n < TUNE_MIN_N <= len(ids):
            kg = fit_uk(Xs, Y, case.dim, case.degree)
            best, tuned_n = kg["params"], len(ids)
            pd.DataFrame(best).to_csv(os.path.join(model_dir, "best_cov_params_per_mode.csv"), index=False)
        else:
            kg = fit_uk(Xs, Y, case.dim, case.degree, best=best)
        k = min(case.modes, len(energy), len(e_prev))
        d_e = float(np.linalg.norm(energy[:k] - e_prev[:k]))
        d_s = _subspace_distance(U, U_prev, k)
        records.append(dict(round=r, n_train=len(ids), delta_energy=d_e, delta_subspace=d_s,
                            retained_energy=float(energy[case.modes - 1])))
        rounds.append(dict(round=r, hf_ids_1based=[i + 1 for i in ids]))
        U_prev, e_prev = U.copy(), energy.copy()
        save_records()
        print(f"AK round {r}: n={len(ids)}  max var={score.max():.4g}  dE={d_e:.3g}  dSub={d_s:.3g}", flush=True)

    # convergence curves of all prefixes
    n = len(ids)
    G = gram_matrix_raw(S[:n], chunk=POD_CHUNK)
    np.save(os.path.join(model_dir, "gram_raw_all.npy"), G)
    np.savetxt(os.path.join(model_dir, "train_ids_all_ordered_1based.txt"), np.asarray(ids) + 1, fmt="%d")
    curves = prefix_curves(G, prefix_sizes(records[0]["n_train"], n, POD_EVAL_STEP), case.modes, center=True)
    n_sel, info = select_stable_n(curves, TAIL_FRAC, STABLE_CHECKS)
    curves.to_csv(os.path.join(model_dir, "pod_prefix_convergence.csv"), index=False)
    pd.DataFrame([{**info, "n_selected": n_sel, "n_total": n}]).to_csv(
        os.path.join(model_dir, "selected_sample_size.csv"), index=False)
    plot_pod_convergence(curves, n_sel, G, case.modes, True, os.path.join(model_dir, "pod_convergence.png"),
                         f"{case.label} AK: plateau at n = {n_sel} of {n}")
    pd.DataFrame(history).to_csv(os.path.join(model_dir, "active_learning_history.csv"), index=False)
    S.flush()
    S._mmap.close()
    del S
    try:
        os.remove(store_path)
    except OSError:
        pass
    print(f"AK active learning finished: {n} samples; POD plateau at n = {n_sel}", flush=True)
    return curves
