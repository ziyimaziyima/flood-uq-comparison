"""Universal Kriging of POD coefficients (used by AK and by both MFMC components)."""
from itertools import combinations_with_replacement

import gstools as gs
import numpy as np

FAMILIES = ("matern", "gaussian")
NUS = (0.5, 1.5, 2.5)
LEN_SCALES = (0.12, 0.18, 0.25, 0.35, 0.50)
NUGGETS = (1e-8, 1e-6, 1e-4)
CV_SEED = 0
CV_FOLDS = 5


class PolynomialDrift:
    """Monomial drift term, e.g. term=(0, 0, 1) -> x0^2 * x1."""

    def __init__(self, term):
        self.term = tuple(term)

    def __call__(self, *coords):
        out = np.ones_like(coords[0])
        for j in self.term:
            out = out * coords[j]
        return out


def minmax_box(X):
    lo = X.min(axis=0)
    rg = X.max(axis=0) - lo
    rg[rg == 0] = 1.
    return lo, rg


def fold_indices(n, n_folds=CV_FOLDS):
    if n < n_folds:
        raise ValueError(f"{n} samples cannot support {n_folds}-fold CV")
    idx = np.arange(n)
    np.random.default_rng(CV_SEED).shuffle(idx)
    return [(np.setdiff1d(idx, v), v) for v in np.array_split(idx, n_folds)]


def prediction_vector(kg, Xv):
    ph = np.asarray(kg(Xv.T, return_var=False), dtype=float).reshape(-1)
    if ph.shape != (len(Xv),) or not np.isfinite(ph).all():
        raise ValueError(f"invalid predictions: shape {ph.shape}, expected ({len(Xv)},)")
    return ph


def covariance_model(dim, family, nu, len_scale, var, nugget):
    if family == "gaussian":
        return gs.Gaussian(dim=dim, var=var, len_scale=len_scale, nugget=nugget)
    if family == "matern":
        return gs.Matern(dim=dim, var=var, len_scale=len_scale, nugget=nugget, nu=nu)
    raise ValueError(family)


def fit_uk(Xs, Y, dim, degree, best=None, n_folds=CV_FOLDS):
    """Fit one universal Kriging model per column of Y.

    Xs are inputs scaled to [0, 1] with the bounds of the full input pool. Each
    coefficient is standardised. If `best` is None the covariance model, length
    scale and nugget are chosen per coefficient by n-fold cross-validation
    (mean validation RMSE); otherwise the given parameters are reused.
    The drift is a complete polynomial of total degree `degree`.
    """
    Xs = np.asarray(Xs, dtype=float)
    Y = np.asarray(Y)
    if Xs.shape != (len(Y), dim) or Y.ndim != 2 or not np.isfinite(Xs).all() or not np.isfinite(Y).all():
        raise ValueError("invalid Kriging arrays")
    mu = Y.mean(axis=0)
    sd = Y.std(axis=0)
    sd[sd == 0] = 1.
    Z = (Y - mu) / sd
    terms = [t for d in range(degree + 1) for t in combinations_with_replacement(range(dim), d)]
    drift = [PolynomialDrift(t) for t in terms]
    folds = fold_indices(len(Y), n_folds) if best is None else []
    if best is None:
        D = np.column_stack([f(*Xs.T) for f in drift])
        ranks = [np.linalg.matrix_rank(D[tr]) for tr, _ in folds]
        print(f"cross-validation: degree {degree}, {len(terms)} drift terms, n={len(Y)}", flush=True)
        if min(ranks) < len(terms):
            print(f"note: drift matrix rank {min(ranks)} < {len(terms)} in some folds "
                  "(pseudo-inverse is used)", flush=True)
    elif len(best) != Y.shape[1]:
        raise ValueError("number of covariance parameter sets differs from number of modes")

    models, params = [], []
    for m in range(Y.shape[1]):
        z = Z[:, m].astype(float)
        v = float(np.var(z))
        v = v if v > 0 else 1.

        def build(bp, xx, zz):
            cov = covariance_model(dim, bp["family"], bp.get("nu"), bp["len_scale"], v, bp["nugget"])
            return gs.krige.Universal(model=cov, cond_pos=xx.T, cond_val=zz,
                                      drift_functions=drift, exact=False, pseudo_inv=True)

        if best is None:
            bp, bs, last_error = None, float("inf"), None
            for fam in FAMILIES:
                for nu in (NUS if fam == "matern" else (None,)):
                    for ls in LEN_SCALES:
                        for nug in NUGGETS:
                            cand = dict(mode=m + 1, family=fam, nu=nu, len_scale=ls, nugget=nug, var=v)
                            try:
                                scores = []
                                for tr, va in folds:
                                    ph = prediction_vector(build(cand, Xs[tr], z[tr]), Xs[va])
                                    scores.append(float(np.sqrt(np.mean((ph - z[va]) ** 2))))
                            except Exception as e:
                                last_error = e
                                continue
                            score = float(np.mean(scores))
                            if np.isfinite(score) and score < bs:
                                bs, bp = score, dict(cand, score=score)
            if bp is None:
                raise RuntimeError(f"no valid covariance model for mode {m + 1}: {last_error}")
            print(f"  mode {m + 1}: {bp['family']} nu={bp['nu']} len={bp['len_scale']} "
                  f"nugget={bp['nugget']:g} cv_rmse={bp['score']:.4f}", flush=True)
        else:
            bp = dict(best[m])
        models.append(build(bp, Xs, z))
        params.append(bp)
    return dict(models=models, mu=mu, sd=sd, params=params)
