"""Sample selection shared by AK and MFMC.

Inputs are scaled to [0, 1] with the bounds of the full input pool.
Initial (warm-up) design: stratified, Latin-hypercube-like target points; each
target takes the nearest unused valid sample.
Active-learning batch: a random subset of at most `max_candidates` unused
samples is scored, the `top_m` highest scores form a pool, the highest score
is taken first and the rest by the max-min distance criterion.
One generator, numpy default_rng(SEED), drives all random choices.
Covariance parameters are tuned once a component has TUNE_MIN_N samples and
are then kept fixed during active learning.
"""
import numpy as np

SEED = 0
TUNE_MIN_N = 40


def make_rng():
    return np.random.default_rng(SEED)


def stratified_ids(valid, Xunit, n, rng, exclude=()):
    valid = np.asarray(valid, dtype=int)
    used = set(int(i) for i in exclude)
    if len(set(valid.tolist()) - used) < n:
        raise RuntimeError(f"Only {len(set(valid.tolist()) - used)} valid samples for a design of {n}")
    d = Xunit.shape[1]
    u = np.empty((n, d))
    for j in range(d):
        u[:, j] = (rng.permutation(n) + rng.random(n)) / n
    V = Xunit[valid]
    chosen = []
    for q in u:
        for z in np.argsort(np.linalg.norm(V - q, axis=1)):
            sid = int(valid[z])
            if sid not in used:
                chosen.append(sid)
                used.add(sid)
                break
    return np.asarray(chosen, dtype=int)


def candidate_subset(available, max_candidates, rng):
    available = np.asarray(available, dtype=int)
    if len(available) > max_candidates:
        return rng.choice(available, max_candidates, replace=False)
    return available


def diverse(ids, scores, Xunit, k, top_m):
    ids = np.asarray(ids, dtype=int)
    scores = np.asarray(scores, dtype=float)
    top = np.argsort(scores)[-min(top_m, len(scores)):]
    pool = ids[top]
    ps = Xunit[pool]
    chosen = [int(np.argmax(scores[top]))]
    while len(chosen) < min(k, len(pool)):
        rem = np.asarray([i for i in range(len(pool)) if i not in chosen])
        A = ps[rem]
        B = ps[chosen]
        d2 = np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * A @ B.T, 0)
        chosen.append(int(rem[np.argmax(np.sqrt(d2).min(1))]))
    return pool[chosen]
