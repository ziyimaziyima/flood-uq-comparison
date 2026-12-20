"""Proper orthogonal decomposition by the method of snapshots.

The n x n Gram matrix of the (mean-centred) snapshots is eigen-decomposed and the
spatial modes are built chunk by chunk, which avoids an SVD of the full
(pixels x n) snapshot matrix:

    M = U S V^T  <=>  G = M^T M = V S^2 V^T,  U = M V S^-1,  Y = V S

prefix_curves() uses one Gram matrix of all snapshots, in the order in which
they were added, to compute the POD convergence indicators for every prefix
of the training sequence without reading the maps again.
"""
import numpy as np
import pandas as pd

_EPS = np.finfo(float).eps


def _chunks(P, chunk):
    for s in range(0, P, chunk):
        yield s, min(P, s + chunk)


def gram_matrix_raw(S, chunk=16_384):
    """Uncentered Gram matrix G = S S^T (n x n, float64) of an (n, P) array/memmap."""
    S_n, P = S.shape
    G = np.zeros((S_n, S_n), dtype=np.float64)
    for s, e in _chunks(P, chunk):
        B = np.array(S[:, s:e], dtype=np.float64, copy=True)
        if not np.isfinite(B).all():
            B = np.nan_to_num(B, nan=0.0, posinf=0.0, neginf=0.0)
        G += B @ B.T
    return G


def center_gram(G):
    """Gram matrix of the mean-centred snapshots, from the uncentered one."""
    r = G.mean(axis=1)
    return G - r[:, None] - r[None, :] + G.mean()


def _centered_cross(Gab):
    """(X_a - mean_a)^T (X_b - mean_b) from the uncentered cross Gram X_a^T X_b."""
    return Gab - Gab.mean(axis=1)[:, None] - Gab.mean(axis=0)[None, :] + Gab.mean()


def _eig_desc(G):
    w, V = np.linalg.eigh(G)
    o = np.argsort(w)[::-1]
    w = np.clip(w[o], 0.0, None)
    return w, V[:, o]


def gram_pod(S, k, center=True, chunk=16_384):
    """
    POD of the snapshots in S (n, P) without an SVD of S.

    Returns U (P, k) float32, Y (n, k) float32 (POD coefficients),
    mean (P,) float32 or None, cumulative energy (n,), singular values (n,).
    Same quantities as  svd((S - mean).T, full_matrices=False).
    """
    n, P = S.shape
    if n < 2:
        raise RuntimeError(f"POD needs >= 2 snapshots, got {n}")
    mean = None
    if center:
        mean = np.zeros(P, dtype=np.float64)
        for s, e in _chunks(P, chunk):
            mean[s:e] = np.asarray(S[:, s:e], dtype=np.float64).mean(axis=0)
    G = np.zeros((n, n), dtype=np.float64)
    for s, e in _chunks(P, chunk):
        B = np.array(S[:, s:e], dtype=np.float64, copy=True)
        if center:
            B -= mean[s:e]
        G += B @ B.T
    w, V = _eig_desc(G)
    sv = np.sqrt(w)
    cum = np.cumsum(w) / max(w.sum(), _EPS)
    rank = int((w > max(w[0], _EPS) * 1e-12).sum())
    if rank < int(k):
        raise RuntimeError(f"{k} POD modes requested but the numerical rank is {rank}")
    kk = int(k)
    Vk = V[:, :kk]
    inv = 1.0 / np.maximum(sv[:kk], _EPS)
    U = np.empty((P, kk), dtype=np.float32)
    for s, e in _chunks(P, chunk):
        B = np.array(S[:, s:e], dtype=np.float64, copy=True)
        if center:
            B -= mean[s:e]
        U[s:e] = (B.T @ Vk) * inv
    Y = (Vk * sv[:kk]).astype(np.float32)
    return U, Y, (None if mean is None else mean.astype(np.float32)), cum, sv


def _subspace_from_cross(C):
    """sqrt(1 - sigma_min^2) for the k x k matrix C = U_a^T U_b."""
    s = np.linalg.svd(C, compute_uv=False)
    smin = float(np.clip(s.min(), 0.0, 1.0)) if s.size else 0.0
    return float(np.sqrt(max(0.0, 1.0 - smin ** 2)))


def prefix_curves(G_raw, ns, k, center=True):
    """
    Exact POD convergence curves for prefixes of the snapshot sequence.

    G_raw : uncentered Gram matrix of ALL snapshots, rows in the order the
            samples were added.
    ns    : increasing prefix sizes.
    k     : number of leading modes compared.

    Columns: n, delta_energy (norm of change of the first-k cumulative energy
    from the previous n), delta_subspace (principal-angle distance of the
    first-k mode subspaces from the previous n), ref_energy / ref_subspace
    (the same against the largest n), cum_energy_k.
    """
    ns = [int(n) for n in ns]
    packs = []
    for n in ns:
        Gn = G_raw[:n, :n]
        Gc = center_gram(Gn) if center else Gn
        w, V = _eig_desc(Gc)
        rank = int((w > max(w[0], _EPS) * 1e-12).sum())
        if rank < int(k):
            raise RuntimeError(f"Prefix n={n}: requested {k} modes but numerical rank is {rank}")
        kk = int(k)
        cum = np.cumsum(w) / max(w.sum(), _EPS)
        A = V[:, :kk] / np.sqrt(np.maximum(w[:kk], _EPS))   # U_n = M_n A
        packs.append((n, cum, A, kk))

    def cross(pa, pb):
        na, _, Aa, ka = pa
        nb, _, Ab, kb = pb
        Gab = G_raw[:na, :nb]
        C = _centered_cross(Gab) if center else Gab
        kk = min(ka, kb)
        return _subspace_from_cross(Aa[:, :kk].T @ C @ Ab[:, :kk])

    def de(pa, pb):
        kk = min(k, len(pa[1]), len(pb[1]))
        return float(np.linalg.norm(pa[1][:kk] - pb[1][:kk]))

    last = packs[-1]
    rows = []
    for i, p in enumerate(packs):
        prev = packs[i - 1] if i > 0 else None
        rows.append({
            "n": p[0],
            "delta_energy": np.nan if prev is None else de(p, prev),
            "delta_subspace": np.nan if prev is None else cross(prev, p),
            "ref_energy": de(p, last),
            "ref_subspace": cross(p, last),
            "cum_energy_k": float(p[1][min(k, len(p[1])) - 1]),
        })
    return pd.DataFrame(rows)


def select_stable_n(curves, tail_frac=0.25, stable_checks=2, override=None):
    """
    Smallest n at which the curves have reached their final plateau.

    No fixed tolerance: the plateau level of each curve is the largest value it
    takes over the last `tail_frac` of the sample range.  n is the first sample
    size from which both the variance change and the subspace error stay at or
    below their plateau levels for `stable_checks` consecutive evaluations.
    `override` (an int) skips the rule and uses that n.
    """
    d = curves.dropna(subset=["delta_energy", "delta_subspace"]).reset_index(drop=True)
    if override is not None and not (int(curves["n"].min()) <= int(override) <= int(curves["n"].max())):
        raise ValueError("Suggested sample override is outside the tested sample range")
    if d.empty:
        return (int(override) if override is not None else int(curves["n"].max())), {"rule":"insufficient convergence observations","tail_frac":tail_frac,"stable_checks":stable_checks}
    n = d["n"].to_numpy(float)
    lo = n.max() - tail_frac * (n.max() - n.min())
    tail = n >= lo
    band_e = float(d.loc[tail, "delta_energy"].max())
    band_s = float(d.loc[tail, "delta_subspace"].max())
    info = {"plateau_delta_energy": band_e, "plateau_delta_subspace": band_s,
            "tail_frac": tail_frac, "stable_checks": stable_checks}
    if override is not None:
        info["rule"] = "manual override"
        return int(override), info
    ok = ((d["delta_energy"] <= band_e) & (d["delta_subspace"] <= band_s)).to_numpy()
    for i in range(len(ok)):
        if ok[i:i + stable_checks].all() and i + stable_checks <= len(ok):
            info["rule"] = "plateau"
            return int(n[i]), info
    info["rule"] = "no plateau found, using all samples"
    return int(n.max()), info


def plot_pod_convergence(curves, n_sel, G_raw, k_show, center, path, title):
    """Convergence figure: (a) variance change, (b) subspace error, (c) variance retained."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Gn = G_raw[:n_sel, :n_sel]
    w, _ = _eig_desc(center_gram(Gn) if center else Gn)
    cum = np.cumsum(w) / max(w.sum(), _EPS)
    m = min(len(cum), max(15, k_show))

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].plot(curves["n"], curves["delta_energy"], "o-")
    ax[0].set_title("(a) POD variance convergence")
    ax[0].set_xlabel("Snapshots"); ax[0].set_ylabel("Variance difference (k modes)")
    ax[1].plot(curves["n"], curves["delta_subspace"], "s-", color="orange")
    ax[1].set_title("(b) POD mode shape convergence")
    ax[1].set_xlabel("Snapshots"); ax[1].set_ylabel("Subspace error")
    for a in ax[:2]:
        a.axvline(n_sel, color="k", ls="--", lw=1)
        a.text(n_sel, a.get_ylim()[1], f" n={n_sel}", va="top", ha="left")
    ax[2].plot(np.arange(1, m + 1), cum[:m], "o-")
    kk = min(k_show, len(cum))
    ax[2].axhline(cum[kk - 1], color="g", ls="--", label=f"{kk} modes: {100 * cum[kk - 1]:.2f}%")
    ax[2].set_title(f"(c) Variance retained ({n_sel} snapshots)")
    ax[2].set_xlabel("Number of POD modes"); ax[2].set_ylabel("Cumulative variance explained")
    ax[2].legend(loc="lower right")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def prefix_sizes(n_first, n_total, step):
    ns = list(range(int(n_first), int(n_total) + 1, int(step)))
    if ns[-1] != n_total:
        ns.append(int(n_total))
    return ns
