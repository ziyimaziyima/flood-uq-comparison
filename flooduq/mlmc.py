"""Two-level multilevel Monte Carlo (MLMC): 10 m level and 5 m correction.

Stages (run in this order; each is resumable and can be run on its own):
  fmc      read the 10,000 FMC (5 m) sparse NPY once and save the reference
           statistics (mean, STD, PFM, ranges) used by every later comparison.
  scan     warm-up only, then report N0, N1 and cost for several epsilon values
           (helps to choose epsilon; does not change any later result).
  mlmc     adaptive two-level MLMC (Giles 2015): warm-up -> level variances ->
           optimal N_l -> add samples -> check; stop the first time the
           water-depth criterion  V0/N0 + V1/N1 <= eps^2  is met.
  maps     MLMC estimates (mean, STD, PFM, per-pixel depth distribution),
           JS divergence against FMC and the cost table.

Levels:   Y0 = P h10  (10 m map copied onto the 5 m grid, as in MFMC)
          Y1 = h5 - P h10 (same input event for the HF and LF run)
S0 and S1 are drawn independently, each by proportional stratified random
sampling from the same input pool (same target input distribution).

Convergence (traditional MLMC, water depth only):
  V_l = pixel-averaged sample variance of Y_l (ddof=1) over the variance domain
  (default: flood domain = pixels >0.01 m in any MLMC sample; 'full' = whole grid)
  N_l = ceil( eps^-2 sqrt(V_l/C_l) (sqrt(V0 C0) + sqrt(V1 C1)) ),
  C0 = C_LF, C1 = C_LF + C_HF (theoretical MLMC cost, used for allocation only).
Second moment (STD) and PFM sampling errors are only monitored and recorded.

Cost: N_LF = |S0 U S1|, N_HF = |S1|,
  C_total = N_LF C_LF + N_HF C_HF + C_estimation.

For FMC and every MLMC sample: depth <= 0.01 m -> 0, then rounded to 1 mm;
a pixel is flooded if its depth exceeds 0.01 m.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, time, uuid
from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd

THR = 0.01
BINS = 80
VERSION = "mlmc"

from .case import load_inputs as _load_inputs
from .grid_io import find_grid, read_grid, upsample


# ---------------------------------------------------------------- utilities
def atomic_bytes(path: Path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with tmp.open("wb") as f:
        write(f)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_json(path: Path, data):
    atomic_bytes(path, lambda f: f.write(json.dumps(data, indent=2, allow_nan=False).encode("utf-8")))


def atomic_npz(path: Path, compressed=True, **arrays):
    atomic_bytes(path, lambda f: (np.savez_compressed if compressed else np.savez)(f, **arrays))


def save_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["stage", "ID", "reason"])
        w.writeheader(); w.writerows(rows)


def geometry(h):
    return dict(nrows=int(float(h["nrows"])), ncols=int(float(h["ncols"])),
                cell=float(h["cell"]), xll=float(h["xll"]), yll=float(h["yll"]))


def same_geometry(a, b):
    return all(np.isclose(float(a[k]), float(b[k]), rtol=0, atol=.001) for k in ("nrows", "ncols", "cell", "xll", "yll"))


# ----------------------------------------------------------------- readers
def read_sparse(path, meta):
    """5 m sparse NPY with the 0.01 m threshold and 1 mm rounding."""
    a = np.load(path, allow_pickle=False)
    with open(str(path) + ".json", encoding="utf-8") as f:
        h = json.load(f)
    if h.get("storage") not in (None, "per_event_positive_sparse_v1"):
        raise ValueError(f"Unsupported FMC storage: {path}")
    if h.get("threshold_m") is not None and float(h["threshold_m"]) != 0:
        raise ValueError(f"FMC must be raw-positive, not thresholded: {path}")
    if not same_geometry(h, meta):
        raise ValueError("Grid geometry mismatch: " + str(path))
    if a.dtype.names != ("index", "depth"):
        raise ValueError("Expected per-event index/depth sparse NPY")
    idx = a["index"].astype(np.intp)
    v = a["depth"].astype(np.float64)
    n = int(meta["nrows"]) * int(meta["ncols"])
    if idx.size and (idx[0] < 0 or idx[-1] >= n or np.any(np.diff(idx) <= 0)):
        raise ValueError("Invalid/duplicate/unsorted sparse pixel indices")
    if np.any(~np.isfinite(v)) or np.any(v < 0):
        raise ValueError("Invalid sparse depth")
    v[v <= THR] = 0
    keep = v > 0
    v = np.round(v, 3)
    return idx[keep], v[keep]


def fmc_path(case, sid: int):
    name = f"MC_{case.site}_{sid:05d}.npy"
    for d in (case.fmc_dir,):
        p = Path(d) / name
        if p.is_file() and Path(str(p) + ".json").is_file():
            return p
    return None


def first_fmc_meta(case, limit: int):
    for sid in range(1, limit + 1):
        p = fmc_path(case, sid)
        if p is None:
            continue
        try:
            h = json.loads(Path(str(p) + ".json").read_text(encoding="utf-8"))
            if int(h["nrows"]) > 0 and int(h["ncols"]) > 0:
                return geometry(h)
        except (OSError, ValueError, KeyError):
            continue
    raise RuntimeError(f"No usable FMC NPY+JSON in {case.fmc_dir}")


def rule_dense(raw):
    raw = np.asarray(raw, np.float64)
    flood = raw > THR
    v = np.where(flood, raw, 0.0)
    return np.round(v, 3), flood


def read_lf(case, sid: int, meta):
    path = find_grid(case.lf_root, sid)
    if not path:
        raise FileNotFoundError(f"LF map missing for ID {sid} in {case.lf_root}")
    a, m = read_grid(path)
    if a is None:
        raise ValueError(f"Unreadable LF map: {path}")
    if not np.isclose(float(m["cell"]), 2 * float(meta["cell"]), rtol=1e-6, atol=1e-6):
        raise ValueError(f"LF cell size is not twice the 5 m cell: {path}")
    for k in ("xll", "yll"):
        if not np.isclose(float(m[k]), float(meta[k]), rtol=0, atol=.001):
            raise ValueError(f"LF/HF origin mismatch ({k}): {path}")
    shape = (int(meta["nrows"]), int(meta["ncols"]))
    if a.shape[0] * 2 < shape[0] or a.shape[1] * 2 < shape[1] or a.shape[0] * 2 - shape[0] > 1 or a.shape[1] * 2 - shape[1] > 1:
        raise ValueError(f"LF grid {a.shape} does not cover the 5 m grid {shape}: {path}")
    h, flood = rule_dense(upsample(a, shape))
    return h.ravel(), flood.ravel()


def read_hf(case, sid: int, meta):
    size = int(meta["nrows"]) * int(meta["ncols"])
    p = fmc_path(case, sid)
    if p is not None:
        idx, v = read_sparse(p, meta)
        h = np.zeros(size); h[idx] = v
        flood = np.zeros(size, bool); flood[idx] = True
        return h, flood
    path = find_grid(case.hf_root, sid)
    if not path:
        raise FileNotFoundError(f"HF map missing for ID {sid}")
    a, m = read_grid(path)
    if a is None or not same_geometry(m, meta):
        raise ValueError(f"Unreadable or misaligned HF map: {path}")
    h, flood = rule_dense(a)
    return h.ravel(), flood.ravel()


def sparse_of(h):
    idx = np.flatnonzero(h > 0)
    return idx, h[idx]


# ------------------------------------------------------- stage 1: FMC cache
def fmc_folder(case, limit: int):
    base = case.out("fmc_reference")
    return base if limit == 10000 else base / f"TEST_{limit}"


def build_fmc_reference(case, limit: int = 10000, force: bool = False):
    folder = fmc_folder(case, limit)
    done = folder / "fmc_reference.json"
    if not force:
        ok, why = fmc_reference_valid(case, folder, limit)
        if ok:
            print(f"[FMC REFERENCE] already complete and verified: {folder}", flush=True)
            return folder
        if done.is_file() or (folder / "fmc_reference.npz").is_file():
            print(f"[FMC REFERENCE] existing cache rejected ({why}); rebuilding.", flush=True)
    done.unlink(missing_ok=True)   # completion marker is written last, after every data file
    meta = first_fmc_meta(case, limit)
    size = int(meta["nrows"]) * int(meta["ncols"])
    s = dict(sum=np.zeros(size), sq=np.zeros(size), flood=np.zeros(size, np.int32),
             positive=np.zeros(size, np.int32), low=np.full(size, np.inf), high=np.zeros(size))
    ids, paths, skipped = [], {}, []
    t0 = time.time()
    for sid in range(1, limit + 1):
        p = fmc_path(case, sid)
        try:
            if p is None:
                raise FileNotFoundError("missing FMC NPY+JSON")
            idx, v = read_sparse(p, meta)
        except (OSError, ValueError, RuntimeError, KeyError, EOFError, TypeError) as e:
            skipped.append(dict(stage="FMC", ID=sid, reason=str(e))); print(f"[FMC SKIP] {sid}: {e}", flush=True); continue
        s["sum"][idx] += v; s["sq"][idx] += v * v; s["positive"][idx] += 1; s["flood"][idx] += 1
        s["low"][idx] = np.minimum(s["low"][idx], v); s["high"][idx] = np.maximum(s["high"][idx], v)
        ids.append(sid); paths[sid] = str(p)
        if sid == 1 or sid % 500 == 0:
            print(f"[FMC] {sid}/{limit}; valid={len(ids)}; {time.time()-t0:.0f}s", flush=True)
    if not ids:
        raise RuntimeError("No usable FMC events.")
    atomic_npz(folder / "fmc_reference.npz", **s)
    save_csv(folder / "fmc_skipped.csv", skipped)
    atomic_json(folder / "fmc_paths.json", paths)
    atomic_json(done, dict(version=VERSION, requested=limit, N=len(ids), ids=ids, meta=meta,
                           shape=[int(meta["nrows"]), int(meta["ncols"])], fmc_dirs=[str(case.fmc_dir)],
                           rule="raw<=0.01 m -> 0, then ROUND3; flood raw>0.01 m", seconds=time.time() - t0))
    print(f"[FMC REFERENCE DONE] N={len(ids)}; {folder}", flush=True)
    return folder


FMC_KEYS = ("sum", "sq", "flood", "positive", "low", "high")


def fmc_reference_valid(case, folder: Path, limit: int):
    """A cache is used only if every file exists, loads, and agrees with the others."""
    try:
        doc = json.loads((folder / "fmc_reference.json").read_text(encoding="utf-8"))
        if doc.get("version") != VERSION or doc.get("requested") != limit:
            return False, "other version or limit"
        if doc.get("fmc_dirs") != [str(case.fmc_dir)]:
            return False, "other FMC folders"
        size = int(doc["shape"][0]) * int(doc["shape"][1]); n = int(doc["N"])
        if len(doc["ids"]) != n or len(set(doc["ids"])) != n or n < 1:
            return False, "ID list inconsistent"
        with np.load(folder / "fmc_reference.npz", allow_pickle=False) as z:
            if set(z.files) != set(FMC_KEYS) or any(z[k].shape != (size,) for k in FMC_KEYS):
                return False, "array set or shape mismatch"
            if int(z["flood"].max()) > n or int(z["positive"].max()) > n:
                return False, "counts exceed N"
        paths = json.loads((folder / "fmc_paths.json").read_text(encoding="utf-8"))
        if sorted(int(k) for k in paths) != sorted(doc["ids"]):
            return False, "path list does not match IDs"
        return True, ""
    except (OSError, ValueError, KeyError, TypeError, EOFError) as e:
        return False, f"unreadable: {e}"


def load_fmc_reference(case, limit: int):
    folder = fmc_folder(case, limit)
    ok, why = fmc_reference_valid(case, folder, limit)
    if not ok:
        raise RuntimeError(f"FMC reference in {folder} is missing or incomplete ({why}); run --stage fmc.")
    doc = json.loads((folder / "fmc_reference.json").read_text(encoding="utf-8"))
    with np.load(folder / "fmc_reference.npz", allow_pickle=False) as z:
        s = {k: z[k] for k in z.files}
    paths = {int(k): v for k, v in json.loads((folder / "fmc_paths.json").read_text(encoding="utf-8")).items()}
    return folder, doc, s, paths


# ------------------------------------------------------------ sampling
def stratified_sample(X, candidate_idx, n_strata, target_n, rng):
    """Proportional stratified random sampling (three strata per input by default)."""
    pool = np.asarray(candidate_idx, int); n = int(target_n)
    if n < 0 or n > len(pool):
        raise ValueError("Requested count exceeds candidate pool")
    if n == 0:
        return np.array([], int)
    v = X[pool]; strata = np.zeros(v.shape, int)
    for j in range(v.shape[1]):
        edges = np.percentile(v[:, j], np.linspace(0, 100, n_strata + 1))
        strata[:, j] = np.digitize(v[:, j], edges[1:-1])
    labels = np.ravel_multi_index(strata.T, (n_strata,) * v.shape[1])
    unique, counts = np.unique(labels, return_counts=True); order = rng.permutation(len(unique))
    unique = unique[order]; counts = counts[order]
    cumulative = np.cumsum(counts, dtype=np.float64) * n / len(pool); cumulative[-1] = n
    boundaries = np.floor(np.r_[0, cumulative] + rng.random()).astype(int)
    quotas = np.diff(boundaries); selected = []
    for label, q in zip(unique, quotas):
        if q:
            selected.extend(rng.choice(pool[labels == label], int(q), replace=False).tolist())
    result = np.asarray(selected, int); rng.shuffle(result)
    if len(result) != n or len(np.unique(result)) != n:
        raise RuntimeError("Invalid stratified selection")
    return result


def load_inputs(case):
    return _load_inputs(case, None)


# ------------------------------------------------- stage 2: adaptive MLMC
class Accumulators:
    """Running sums on both levels (full 5 m grid): depth (criterion) and,
    for monitoring only, second moment and flood indicator."""
    F64 = ("s0_h", "s0_h2", "s0_h4", "s1_d", "s1_dd", "s1_e", "s1_ee")
    I32 = ("c0_I", "s1_di", "s1_adi")

    def __init__(self, size):
        for k in self.F64:
            setattr(self, k, np.zeros(size))
        for k in self.I32:
            setattr(self, k, np.zeros(size, np.int32))
        self.domain = np.zeros(size, bool)

    def add0(self, h, I):
        self.s0_h += h; h2 = h * h; self.s0_h2 += h2; self.s0_h4 += h2 * h2; self.c0_I += I; self.domain |= I

    def add1(self, h5, I5, h10, I10):
        d = h5 - h10; self.s1_d += d; self.s1_dd += d * d
        e = h5 * h5 - h10 * h10; self.s1_e += e; self.s1_ee += e * e
        di = I5.astype(np.int32) - I10.astype(np.int32); self.s1_di += di; self.s1_adi += np.abs(di)
        self.domain |= I5 | I10

    def arrays(self):
        return {k: getattr(self, k) for k in self.F64 + self.I32 + ("domain",)}

    def load(self, z):
        for k in self.F64 + self.I32 + ("domain",):
            setattr(self, k, np.array(z[k]))


def level_statistics(acc: Accumulators, n0: int, n1: int, domain: str):
    """Pixel-averaged level variances. 'h' drives convergence; 'h2' and 'flood' are monitored."""
    if n0 < 2 or n1 < 2:
        raise RuntimeError("Need >=2 samples per level")
    D = np.flatnonzero(acc.domain) if domain == "flood" else np.arange(acc.domain.size)
    if D.size == 0:
        raise RuntimeError("Empty variance domain")
    g = lambda a: a[D].astype(np.float64)
    var = lambda s, ss, n: np.maximum(ss - s * s / n, 0) / (n - 1)
    s0h, s0h2, s0h4, c0 = g(acc.s0_h), g(acc.s0_h2), g(acc.s0_h4), g(acc.c0_I)
    s1d, s1dd, s1e, s1ee, s1di, s1adi = g(acc.s1_d), g(acc.s1_dd), g(acc.s1_e), g(acc.s1_ee), g(acc.s1_di), g(acc.s1_adi)
    V = {"h": (var(s0h, s0h2, n0), var(s1d, s1dd, n1)),
         "h2": (var(s0h2, s0h4, n0), var(s1e, s1ee, n1)),
         "flood": (var(c0, c0, n0), var(s1di, s1adi, n1))}      # I^2 = I and |dI|^2 = |dI|
    out = {}
    for q in ("h", "h2", "flood"):
        v0, v1 = float(V[q][0].mean()), float(V[q][1].mean())
        out[q] = dict(V0=v0, V1=v1, rmse=float(np.sqrt(v0 / n0 + v1 / n1)))
    out["mean_depth_m"] = float((s0h / n0 + s1d / n1).mean())
    return out, int(D.size)


def required_counts(v0, v1, c0, c1, eps):
    tot = np.sqrt(v0 * c0) + np.sqrt(v1 * c1)
    return (int(np.ceil(tot * np.sqrt(v0 / c0) / eps ** 2)),
            int(np.ceil(tot * np.sqrt(v1 / c1) / eps ** 2)))


def settings_tag(case, args):
    return f"eps{args.epsilon:g}_{args.domain}_w{args.warmup_lf}-{args.warmup_hf}_seed{args.seed}"


def mlmc_folder(case, args):
    base = case.out("mlmc", settings_tag(case, args))
    return base if args.limit == 10000 else base / f"TEST_{args.limit}"


class Sampler:
    """Independent stratified sampling of S0 (10 m only) and S1 (10 m + 5 m pairs)."""

    def __init__(self, case, args, warm_folder: Path):
        self.case, self.args = case, args
        fmc_dir, doc, _, _ = load_fmc_reference(case, args.limit)
        self.meta = doc["meta"]; size = int(self.meta["nrows"]) * int(self.meta["ncols"])
        self.X = load_inputs(case)
        self.c0, self.c1 = case.cost_lf, case.cost_lf + case.cost_hf
        self.folder = warm_folder; self.folder.mkdir(parents=True, exist_ok=True)
        self.signature = dict(version=VERSION, city=case.site, dim=case.dim,
                              X_sha256=hashlib.sha256(self.X.tobytes()).hexdigest(),
                              lf_root=str(case.lf_root), hf_root=str(case.hf_root), fmc_dirs=[str(case.fmc_dir)],
                              meta=self.meta, cost_lf=case.cost_lf, cost_hf=case.cost_hf, epsilon=args.epsilon,
                              domain=args.domain, warmup_lf=args.warmup_lf, warmup_hf=args.warmup_hf, seed=args.seed, strata=3)
        self.state_path = self.folder / "mlmc_state.json"; self.acc_path = self.folder / "mlmc_accumulators.npz"
        self.acc = Accumulators(size)
        self.rng = np.random.default_rng(args.seed)
        self.sel, self.bad, self.history, self.seconds = [[], []], [[], []], [], 0.0
        self.complete = False
        if self.state_path.is_file() and not args.restart:
            st = json.loads(self.state_path.read_text(encoding="utf-8"))
            if st["signature"] != self.signature:
                raise RuntimeError(f"{self.folder} holds another MLMC configuration; use --restart or other settings.")
            with np.load(self.acc_path, allow_pickle=False) as z:
                self.acc.load(z)
            self.sel, self.bad, self.history = st["selected"], st["bad"], st["history"]
            self.seconds = st.get("sampling_compute_seconds", 0.0); self.complete = st.get("complete", False)
            self.rng.bit_generator.state = st["rng"]
            print(f"[MLMC RESUME] S0={len(self.sel[0])}, S1={len(self.sel[1])}", flush=True)
        lf_ok = np.array([bool(find_grid(case.lf_root, i + 1)) for i in range(len(self.X))])
        hf_ok = np.array([fmc_path(case, i + 1) is not None or bool(find_grid(case.hf_root, i + 1)) for i in range(len(self.X))])
        self.pools = [np.flatnonzero(lf_ok), np.flatnonzero(lf_ok & hf_ok)]
        print(f"[POOLS] S0 candidates (10 m)={len(self.pools[0])}; S1 candidates (10 m + 5 m)={len(self.pools[1])}", flush=True)

    def checkpoint(self, complete=False, extra=None):
        atomic_npz(self.acc_path, compressed=False, **self.acc.arrays())
        doc = dict(signature=self.signature, selected=self.sel, bad=self.bad, history=self.history,
                   rng=self.rng.bit_generator.state, complete=complete, sampling_compute_seconds=self.seconds)
        if extra: doc.update(extra)
        atomic_json(self.state_path, doc)

    def append(self, level, target):
        """Add stratified samples until level has `target` valid samples; corrupt maps are skipped and replaced."""
        need = int(target) - len(self.sel[level])
        if need <= 0:
            return True
        pool = np.setdiff1d(self.pools[level], np.array(self.sel[level] + [b["ID"] - 1 for b in self.bad[level]], int))
        added = 0
        while need > 0:
            if len(pool) == 0:
                print(f"[POOL EXHAUSTED] level {level}: {len(self.sel[level])} valid events used.", flush=True)
                self.checkpoint(); return False
            batch = stratified_sample(self.X, pool, 3, min(need, len(pool)), self.rng)
            for i in batch:
                sid = int(i) + 1; t = time.time()
                try:
                    h10, I10 = read_lf(self.case, sid, self.meta)
                    if level == 0:
                        self.acc.add0(h10, I10)
                    else:
                        h5, I5 = read_hf(self.case, sid, self.meta); self.acc.add1(h5, I5, h10, I10)
                    self.sel[level].append(int(i)); added += 1
                except (OSError, ValueError, RuntimeError, KeyError, EOFError) as e:
                    self.bad[level].append(dict(stage=f"level{level}", ID=sid, reason=str(e)))
                    print(f"[SAMPLE SKIP] level {level} ID {sid}: {e}", flush=True)
                self.seconds += time.time() - t
                if added and added % self.args.checkpoint_every == 0:
                    self.checkpoint(); print(f"[APPEND] level {level}: {len(self.sel[level])}/{target}", flush=True)
            pool = np.setdiff1d(pool, batch); need = int(target) - len(self.sel[level])
        self.checkpoint(); print(f"[APPEND] level {level}: N={len(self.sel[level])}", flush=True)
        return True


def actual_counts(sel):
    s0, s1 = set(sel[0]), set(sel[1])
    return len(s0 | s1), len(s1), len(s0 & s1)


def scan_epsilon(case, args):
    """Warm-up only (shared with the real run), then report what each epsilon would need."""
    smp = Sampler(case, args, mlmc_folder(case, args))
    smp.append(0, args.warmup_lf); smp.append(1, args.warmup_hf)
    n0, n1 = len(smp.sel[0]), len(smp.sel[1])
    st, dpix = level_statistics(smp.acc, n0, n1, args.domain)
    rows = []
    for eps in args.scan:
        r0, r1 = required_counts(st["h"]["V0"], st["h"]["V1"], smp.c0, smp.c1, eps)
        r0, r1 = max(r0, n0), max(r1, n1)
        rows.append(dict(epsilon_m=eps, domain=args.domain, N0=r0, N1=r1, theoretical_cost_h=r0 * smp.c0 + r1 * smp.c1,
                         HF_runs_max=r1, LF_runs_max=r0 + r1, V0_h=st["h"]["V0"], V1_h=st["h"]["V1"], domain_pixels=dpix,
                         warmup_N0=n0, warmup_N1=n1))
        print(f"[SCAN] eps={eps:g} m: N0={r0}, N1={r1}, theoretical cost={r0*smp.c0+r1*smp.c1:.1f} h", flush=True)
    save_csv(smp.folder / "epsilon_scan.csv", rows)
    print(f"[SCAN DONE] {smp.folder/'epsilon_scan.csv'}  (warm-up is reused by --stage mlmc with the same settings)", flush=True)


def run_mlmc(case, args):
    smp = Sampler(case, args, mlmc_folder(case, args))
    if smp.complete:
        print(f"[MLMC] already complete: S0={len(smp.sel[0])}, S1={len(smp.sel[1])}; {smp.folder}", flush=True)
        return smp.folder
    ok = smp.append(0, args.warmup_lf) and smp.append(1, args.warmup_hf)
    converged, reason = False, ""
    for it in range(len(smp.history) + 1, args.max_iter + 1):
        n = [len(smp.sel[0]), len(smp.sel[1])]
        t = time.time(); st, dpix = level_statistics(smp.acc, n[0], n[1], args.domain); smp.seconds += time.time() - t
        target = list(required_counts(st["h"]["V0"], st["h"]["V1"], smp.c0, smp.c1, args.epsilon))
        met = st["h"]["rmse"] <= args.epsilon
        nlf, nhf, overlap = actual_counts(smp.sel)
        row = dict(iteration=it, N0=n[0], N1=n[1], N_LF_unique=nlf, N_HF=nhf, overlap_S0_S1=overlap,
                   theoretical_cost_h=n[0] * smp.c0 + n[1] * smp.c1, actual_run_cost_h=nlf * case.cost_lf + nhf * case.cost_hf,
                   domain=args.domain, domain_pixels=dpix, epsilon_m=args.epsilon,
                   V0_h=st["h"]["V0"], V1_h=st["h"]["V1"], depth_rmse_m=st["h"]["rmse"], target_N0=target[0], target_N1=target[1],
                   converged=met, monitor_second_moment_rmse=st["h2"]["rmse"], monitor_pfm_rmse=st["flood"]["rmse"],
                   V0_flood=st["flood"]["V0"], V1_flood=st["flood"]["V1"], mean_depth_m=st["mean_depth_m"])
        smp.history.append(row); smp.checkpoint()
        print("[MLMC CHECK] " + json.dumps(row), flush=True)
        if met:
            converged, reason = True, "depth MSE criterion met"
            break
        if not ok:
            reason = "candidate pool exhausted before the criterion was met"; break
        if target[0] <= n[0] and target[1] <= n[1]:
            target = [n[0] + 1, n[1] + 1]          # rounding guard
        ok = smp.append(0, max(n[0], target[0])) and smp.append(1, max(n[1], target[1]))
    else:
        reason = f"--max-iter={args.max_iter} reached"
    if not converged:
        print(f"[NOT CONVERGED] {reason}. Results are kept but marked converged=false.", flush=True)
    nlf, nhf, overlap = actual_counts(smp.sel)
    smp.checkpoint(complete=True, extra=dict(converged=converged, stop_reason=reason))
    save_csv(smp.folder / "mlmc_history.csv", smp.history)
    save_csv(smp.folder / "mlmc_skipped.csv", smp.bad[0] + smp.bad[1])
    np.savetxt(smp.folder / "S0_level0_LF_ids_1based.txt", np.array(smp.sel[0], int) + 1, fmt="%d")
    np.savetxt(smp.folder / "S1_level1_pair_ids_1based.txt", np.array(smp.sel[1], int) + 1, fmt="%d")
    print(f"[MLMC DONE] converged={converged}; S0={len(smp.sel[0])}, S1={len(smp.sel[1])}; "
          f"N_LF=|S0 U S1|={nlf}, N_HF={nhf}; {smp.folder}", flush=True)
    return smp.folder


# ---------------------------------------------- stage 3: estimates and JS
def compute_maps(case, args):
    fmc_dir, doc, s, fpaths = load_fmc_reference(case, args.limit)
    meta = doc["meta"]; shape = tuple(doc["shape"]); size = int(np.prod(shape)); n = int(doc["N"])
    folder = mlmc_folder(case, args)
    st = json.loads((folder / "mlmc_state.json").read_text(encoding="utf-8"))
    if not st.get("complete"):
        raise RuntimeError("MLMC sampling not complete; run --stage mlmc first.")
    sel0 = [i + 1 for i in st["selected"][0]]; sel1 = [i + 1 for i in st["selected"][1]]
    n0, n1 = len(sel0), len(sel1)
    t_est = time.time()
    wet = s["flood"] > 0; widx = np.flatnonzero(wet); lookup = np.full(size, -1, np.int64); lookup[widx] = np.arange(widx.size)
    m = dict(h0=np.zeros(size), h20=np.zeros(size), I0=np.zeros(size), d=np.zeros(size), e=np.zeros(size), dI=np.zeros(size))
    pos = np.zeros(size, np.int64); low = np.full(size, np.inf); high = np.zeros(size)
    def track(h):
        idx, v = sparse_of(h); pos[idx] += 1; low[idx] = np.minimum(low[idx], v); high[idx] = np.maximum(high[idx], v)
    lf_cache = {}
    for k, sid in enumerate(sel0, 1):
        h, I = read_lf(case, sid, meta); m["h0"] += h; m["h20"] += h * h; m["I0"] += I; track(h); lf_cache[sid] = sparse_of(h)
        if k % 100 == 0: print(f"[ESTIMATE S0] {k}/{n0}", flush=True)
    pair_cache = {}
    for k, sid in enumerate(sel1, 1):
        h10, I10 = read_lf(case, sid, meta); h5, I5 = read_hf(case, sid, meta)
        m["d"] += h5 - h10; m["e"] += h5 * h5 - h10 * h10; m["dI"] += I5.astype(float) - I10; track(h5); track(h10)
        pair_cache[sid] = (sparse_of(h5), sparse_of(h10))
        if k % 100 == 0: print(f"[ESTIMATE S1] {k}/{n1}", flush=True)
    total_samples = n0 + 2 * n1
    mean_raw = m["h0"] / n0 + m["d"] / n1
    second = m["h20"] / n0 + m["e"] / n1
    std_pred = np.sqrt(np.maximum(second - mean_raw ** 2, 0))
    mean_pred = np.maximum(mean_raw, 0)
    pfm_pred = np.clip(m["I0"] / n0 + m["dI"] / n1, 0, 1)
    tlo = np.where(s["positive"] < n, 0, s["low"]); plo = np.where(pos < total_samples, 0, low)
    lo = np.minimum(tlo, plo)[widx]; hi = np.maximum(s["high"], high)[widx]; span = hi - lo
    def binned(idx, v):
        col = lookup[idx]; keep = col >= 0; col = col[keep]; v = v[keep]
        var = span[col] > 0; col = col[var]; v = v[var]
        return col, np.clip(((v - lo[col]) / span[col] * BINS).astype(np.int64), 0, BINS - 1)
    H0 = np.zeros((BINS, widx.size), np.int16); H0[0] = n0
    H1 = np.zeros((BINS, widx.size), np.int16)
    for sid in sel0:
        col, b = binned(*lf_cache[sid]); np.subtract.at(H0, (0, col), 1); np.add.at(H0, (b, col), 1)
    for sid in sel1:
        hf_sp, lf_sp = pair_cache[sid]
        col, b = binned(*hf_sp); np.subtract.at(H1, (0, col), 1); np.add.at(H1, (b, col), 1)
        col, b = binned(*lf_sp); np.add.at(H1, (0, col), 1); np.subtract.at(H1, (b, col), 1)
    del lf_cache, pair_cache
    estimation_seconds = st.get("sampling_compute_seconds", 0.0) + (time.time() - t_est)
    # FMC histogram on the same bins (evaluation only, not counted as MLMC cost); cached.
    key = hashlib.sha256(lo.tobytes() + hi.tobytes() + json.dumps(doc["ids"]).encode()).hexdigest()[:16]
    hpath = folder / f"fmc_hist_{key}.npz"
    Ht = None
    if hpath.is_file():
        try:
            with np.load(hpath) as z: Ht = z["H"]
            if Ht.shape != (BINS, widx.size) or not np.all(Ht.sum(0) == n): Ht = None
        except (OSError, ValueError, KeyError): Ht = None
    if Ht is None:
        Ht = np.zeros((BINS, widx.size), np.int16); Ht[0] = n; t0 = time.time()
        for j, sid in enumerate(doc["ids"], 1):
            idx, v = read_sparse(Path(fpaths[sid]), meta); col, b = binned(idx, v)
            np.subtract.at(Ht, (0, col), 1); np.add.at(Ht, (b, col), 1)
            if j == 1 or j % 500 == 0: print(f"[FMC JS HISTOGRAM] {j}/{n}; {time.time()-t0:.0f}s", flush=True)
        if not np.all(Ht.sum(0) == n): raise RuntimeError("FMC histogram count mismatch")
        atomic_npz(hpath, H=Ht)
    else:
        print("[FMC JS HISTOGRAM] cached", flush=True)
    js = np.full(size, np.nan)
    for b0 in range(0, widx.size, 20000):
        b1 = min(b0 + 20000, widx.size)
        p = np.maximum(H0[:, b0:b1] / n0 + H1[:, b0:b1] / n1, 0); p = p / p.sum(0, keepdims=True)
        q = Ht[:, b0:b1] / n; mix = (p + q) / 2
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(p > 0, p * np.log(p / np.where(mix > 0, mix, 1)), 0) + np.where(q > 0, q * np.log(q / np.where(mix > 0, mix, 1)), 0)
        js[widx[b0:b1]] = .5 * terms.sum(0)
    mean_true = s["sum"] / n; std_true = np.sqrt(np.maximum(0, s["sq"] / n - mean_true ** 2)); pfm_true = s["flood"] / n
    nanmap = np.full(size, np.nan)
    maps = dict(mae=nanmap, r2=nanmap, js=js, wet=wet, pfm_true=pfm_true, pfm_pred=pfm_pred, pfm_bias=(pfm_pred - pfm_true) * 100,
                std_true=std_true, std_pred=std_pred, std_bias=std_pred - std_true,
                mean_true=mean_true, mean_pred=mean_pred, mean_bias=mean_pred - mean_true)
    out = case.out("mlmc", "evaluation"); out.mkdir(parents=True, exist_ok=True)
    atomic_npz(out / "MLMC_maps.npz", **{k: np.asarray(v).reshape(shape) for k, v in maps.items()})
    # cost table
    nlf, nhf, overlap = actual_counts(st["selected"])
    run_h = nlf * case.cost_lf + nhf * case.cost_hf; est_h = estimation_seconds / 3600; total_h = run_h + est_h
    fmc_h = n * case.cost_hf
    cost = dict(case=case.label, converged=st.get("converged"), stop_reason=st.get("stop_reason"),
                epsilon_m=args.epsilon, variance_domain=args.domain,
                N0_S0=n0, N1_S1=n1, N_LF_unique=nlf, N_HF=nhf, overlap_S0_S1=overlap,
                C_LF_h=case.cost_lf, C_HF_h=case.cost_hf,
                theoretical_MLMC_cost_h=n0 * case.cost_lf + n1 * (case.cost_lf + case.cost_hf),
                model_run_time_h=run_h, estimation_time_h=est_h, total_time_h=total_h,
                FMC_cost_h=fmc_h, N_FMC=n, speed_up=fmc_h / total_h if total_h > 0 else float("nan"))
    save_csv(out / "cost_summary.csv", [cost])
    settings = dict(version=VERSION, threshold_m=THR, decimals=3,
                    js_bins=BINS, js_log="natural", js_range="common range of FMC and all MLMC sample values",
                    N=n, requested=args.limit, shape=list(shape), meta=meta, cost=cost,
                    convergence="V0/N0+V1/N1 <= eps^2 on water depth; second moment and PFM monitored only",
                    estimation_time_definition="sample reading + accumulation + variance/allocation + MLMC estimators and MLMC histograms; excludes FMC reference, FMC histogram and plotting",
                    estimators=dict(mean="mean(Y0)+mean(h5-h10), clipped >=0", std="sqrt(max(E2-mean^2,0)), E2 from h^2 on both levels",
                                    pfm="mean(1{h10>0.01})+mean(1{h5>0.01}-1{h10>0.01}), clipped to [0,1]",
                                    js="signed multilevel histogram clipped >=0 and renormalised, vs FMC histogram on the same 80 bins"),
                    evaluation="wet mask = FMC raw depth >0.01 in any event; MAE and R2 are per-event metrics and are not defined for MLMC")
    atomic_json(out / "settings.json", settings)
    rows = []
    for k in ("js", "pfm_bias", "std_bias", "mean_bias"):
        v = maps[k][wet]; v = v[np.isfinite(v)]
        rows.append(dict(method="MLMC", dimension=f"{case.dim}D", N_FMC=n, N0=n0, N1=n1, metric=k, pixels=int(v.size),
                         mean=float(v.mean()), median=float(np.median(v)), p95=float(np.percentile(v, 95)), min=float(v.min()), max=float(v.max())))
    save_csv(out / "summary.csv", rows)
    print(f"[MAPS DONE] converged={cost['converged']}; N_LF={nlf}, N_HF={nhf}; total={total_h:.2f} h; speed-up={cost['speed_up']:.1f}; {out}", flush=True)
    return out


# ---------------------------------------------------------------- CLI
def main(case, epsilon, warmup, argv=None):
    p = argparse.ArgumentParser(description=f"{case.label}: two-level MLMC")
    p.add_argument("--stage", choices=["fmc", "scan", "mlmc", "maps", "all"], default="all",
                   help="all = fmc + mlmc + maps (scan is run separately)")
    p.add_argument("--limit", type=int, default=10000, help="number of FMC events in the reference")
    p.add_argument("--epsilon", type=float, default=epsilon, help="target sampling RMSE of depth (m)")
    p.add_argument("--domain", choices=["flood", "full"], default="flood",
                   help="pixels averaged in V_l: flood = wet in any MLMC sample; full = whole grid")
    p.add_argument("--warmup-lf", type=int, default=warmup[0], help="warm-up size of level 0")
    p.add_argument("--warmup-hf", type=int, default=warmup[1], help="warm-up size of level 1")
    p.add_argument("--scan", type=float, nargs="+", default=[0.005, 0.01, 0.02, 0.05],
                   help="epsilon values for --stage scan")
    p.add_argument("--max-iter", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoint-every", type=int, default=25)
    p.add_argument("--restart", action="store_true", help="discard the saved sampling state")
    p.add_argument("--force-fmc", action="store_true", help="rebuild the FMC reference")
    a = p.parse_args(argv)
    if not 1 <= a.limit <= 10000 or a.warmup_lf < 2 or a.warmup_hf < 2 or a.epsilon <= 0:
        p.error("invalid limit, warm-up or epsilon")
    print(f"{case.label} MLMC: C_LF={case.cost_lf:g} h, C_HF={case.cost_hf:g} h, eps={a.epsilon:g} m, "
          f"warm-up {a.warmup_lf}/{a.warmup_hf}", flush=True)
    if a.stage in ("fmc", "all", "scan", "mlmc"):
        build_fmc_reference(case, a.limit, a.force_fmc)
    if a.stage == "scan":
        scan_epsilon(case, a)
        return
    if a.stage in ("mlmc", "all"):
        run_mlmc(case, a)
    if a.stage in ("maps", "all"):
        compute_maps(case, a)
