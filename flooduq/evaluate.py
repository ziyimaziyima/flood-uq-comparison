"""Comparison of predicted 5 m maps with the FMC reference.

For both the FMC maps and the predictions, depths <= 0.01 m are set to zero and
depths are rounded to 1 mm. Pixel-wise statistics are accumulated over the
paired events and written to <METHOD>_maps.npz:
  mae, r2                        event-wise accuracy
  mean_true/pred/bias            mean depth
  std_true/pred/bias             standard deviation of depth (population)
  pfm_true/pred/bias             inundation probability (bias in percentage points)
  js                             Jensen-Shannon divergence of the depth
                                 distributions (80 bins, natural logarithm)
  wet                            pixels inundated in at least one FMC event
"""
import csv
import json
import time
from pathlib import Path

import numpy as np

THR = 0.01
BINS = 80
GEOMETRY = ("nrows", "ncols", "cell", "xll", "yll")
READ_ERRORS = (OSError, ValueError, RuntimeError, KeyError, EOFError, TypeError)


def same_geometry(h, meta):
    return all(np.isclose(float(h[k]), float(meta[k]), atol=.001, rtol=0) for k in GEOMETRY)


def read_sparse(path, meta):
    """Sparse (index, depth) map with the 0.01 m threshold and 1 mm rounding applied."""
    a = np.load(path, allow_pickle=False)
    h = json.loads(Path(str(path) + '.json').read_text(encoding='utf-8'))
    if h.get('threshold_m') is not None and float(h['threshold_m']) != 0:
        raise ValueError(f'map is already thresholded: {path}')
    if not same_geometry(h, meta):
        raise ValueError(f'grid geometry differs: {path}')
    if a.dtype.names != ('index', 'depth'):
        raise ValueError(f'expected an (index, depth) array: {path}')
    idx = a['index'].astype(np.intp)
    v = a['depth'].astype(np.float64)
    if idx.size and (idx[0] < 0 or idx[-1] >= meta['nrows'] * meta['ncols'] or np.any(np.diff(idx) <= 0)):
        raise ValueError(f'invalid pixel indices: {path}')
    if np.any(~np.isfinite(v)) or np.any(v < 0):
        raise ValueError(f'invalid depths: {path}')
    v[v <= THR] = 0
    keep = v > 0
    return idx[keep], np.round(v[keep], 3)


def _first_meta(pred_dir, limit):
    for sid in range(1, limit + 1):
        p = pred_dir / f'predicted_{sid:05d}.npy'
        try:
            h = json.loads(Path(str(p) + '.json').read_text(encoding='utf-8'))
            meta = {k: (int(h[k]) if k in ('nrows', 'ncols') else float(h[k])) for k in GEOMETRY}
            read_sparse(p, meta)
            return meta
        except READ_ERRORS:
            continue
    raise RuntimeError(f'no usable predictions in {pred_dir}')


def _fresh(size):
    return dict(sum=np.zeros(size), sq=np.zeros(size), flood=np.zeros(size, np.int32),
                positive=np.zeros(size, np.int32), low=np.full(size, np.inf), high=np.zeros(size))


def _add(s, idx, v):
    s['sum'][idx] += v
    s['sq'][idx] += v * v
    s['positive'][idx] += v > 0
    s['flood'][idx] += 1
    s['low'][idx] = np.minimum(s['low'][idx], v)
    s['high'][idx] = np.maximum(s['high'][idx], v)


def _save_csv(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ['ID', 'reason'])
        w.writeheader()
        w.writerows(rows)


def evaluate(case, method, pred_dir, out_dir, limit=10000):
    pred_dir, out_dir = Path(pred_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fmc_dir = Path(case.fmc_dir)
    t0 = time.time()
    meta = _first_meta(pred_dir, limit)
    shape = (meta['nrows'], meta['ncols'])
    size = int(np.prod(shape))
    truth, pred = _fresh(size), _fresh(size)
    cross, minimum = np.zeros(size), np.zeros(size)
    scratch = np.zeros(size)
    valid, skipped, events = [], [], []

    def fmc_path(sid):
        return fmc_dir / f'MC_{case.site}_{sid:05d}.npy'

    def pred_path(sid):
        return pred_dir / f'predicted_{sid:05d}.npy'

    # pass 1: moments, inundation counts and event-wise errors
    for sid in range(1, limit + 1):
        try:
            pi, pv = read_sparse(pred_path(sid), meta)
            ti, tv = read_sparse(fmc_path(sid), meta)
        except READ_ERRORS as e:
            skipped.append(dict(ID=sid, reason=str(e)))
            continue
        _add(truth, ti, tv)
        _add(pred, pi, pv)
        scratch.fill(0)
        scratch[pi] = pv
        pt = scratch[ti]
        cross[ti] += tv * pt
        mn = np.minimum(tv, pt)
        minimum[ti] += mn
        abs_err = pv.sum() + tv.sum() - 2 * mn.sum()
        events.append(dict(ID=sid, MAE_FMC_wet_m=float(np.mean(np.abs(pt - tv))) if tv.size else np.nan,
                           MAE_full_grid_m=float(abs_err / size), FMC_wet_pixels=int(tv.size)))
        valid.append(sid)
        if sid % 1000 == 0:
            print(f'{method} evaluation, pass 1: {sid}/{limit} ({time.time() - t0:.0f} s)', flush=True)
    if not valid:
        raise RuntimeError('no paired events; see skipped_files.csv')
    n = len(valid)
    wet = truth['flood'] > 0
    widx = np.flatnonzero(wet)
    lookup = np.full(size, -1, np.int32)
    lookup[widx] = np.arange(len(widx))

    t_std = np.sqrt(np.maximum(0, truth['sq'] / n - (truth['sum'] / n) ** 2))
    p_std = np.sqrt(np.maximum(0, pred['sq'] / n - (pred['sum'] / n) ** 2))
    t_pfm, p_pfm = truth['flood'] / n, pred['flood'] / n
    mae = np.maximum(0, (pred['sum'] + truth['sum'] - 2 * minimum) / n)
    sse = np.maximum(0, pred['sq'] + truth['sq'] - 2 * cross)
    sst = truth['sq'] - truth['sum'] ** 2 / n
    r2 = np.full(size, np.nan)
    ok = wet & (sst > 1e-12)
    r2[ok] = 1 - sse[ok] / sst[ok]
    maps = dict(mae=mae, r2=r2, wet=wet,
                pfm_true=t_pfm, pfm_pred=p_pfm, pfm_bias=(p_pfm - t_pfm) * 100,
                std_true=t_std, std_pred=p_std, std_bias=p_std - t_std,
                mean_true=truth['sum'] / n, mean_pred=pred['sum'] / n, mean_bias=(pred['sum'] - truth['sum']) / n)

    # pass 2: histograms on the common depth range of each wet pixel
    t_low = np.where(truth['positive'] < n, 0, truth['low'])
    p_low = np.where(pred['positive'] < n, 0, pred['low'])
    lo = np.minimum(t_low, p_low)[widx]
    span = np.maximum(truth['high'], pred['high'])[widx] - lo
    hist = [np.zeros((BINS, len(widx)), np.int32) for _ in range(2)]
    for h in hist:
        h[0] = n            # all events start in bin 0 (dry); positive depths are moved below
    for j, sid in enumerate(valid, 1):
        for h, (idx, v) in ((hist[0], read_sparse(fmc_path(sid), meta)), (hist[1], read_sparse(pred_path(sid), meta))):
            col = lookup[idx]
            keep = col >= 0
            col, v = col[keep], v[keep]
            var = span[col] > 0
            col, v = col[var], v[var]
            b = np.clip(((v - lo[col]) / span[col] * BINS).astype(np.int32), 0, BINS - 1)
            h[0, col] -= 1
            h[b, col] += 1
        if j % 1000 == 0:
            print(f'{method} evaluation, pass 2: {j}/{n} ({time.time() - t0:.0f} s)', flush=True)
    js = np.full(size, np.nan)
    for b0 in range(0, len(widx), 10000):
        b1 = min(b0 + 10000, len(widx))
        q = hist[0][:, b0:b1] / n
        p = hist[1][:, b0:b1] / n
        mix = (p + q) / 2
        with np.errstate(divide='ignore', invalid='ignore'):
            terms = (np.where(p > 0, p * np.log(p / np.where(mix > 0, mix, 1)), 0)
                     + np.where(q > 0, q * np.log(q / np.where(mix > 0, mix, 1)), 0))
        js[widx[b0:b1]] = .5 * terms.sum(axis=0)
    maps['js'] = js

    np.savez_compressed(out_dir / f'{method.upper()}_maps.npz', **{k: v.reshape(shape) for k, v in maps.items()})
    rows = []
    for key in ('mae', 'js', 'r2', 'pfm_bias', 'std_bias', 'mean_bias'):
        v = maps[key][wet]
        v = v[np.isfinite(v)]
        if v.size:
            rows.append(dict(method=method.upper(), metric=key, pixels=v.size, mean=float(v.mean()),
                             median=float(np.median(v)), p95=float(np.percentile(v, 95)),
                             min=float(v.min()), max=float(v.max())))
    _save_csv(out_dir / 'summary.csv', rows)
    _save_csv(out_dir / f'{method.upper()}_per_event_metrics.csv', events)
    _save_csv(out_dir / 'skipped_files.csv', skipped)
    (out_dir / 'paired_ids.json').write_text(json.dumps(valid))
    (out_dir / 'settings.json').write_text(json.dumps(dict(
        N=n, shape=list(shape), meta=meta, threshold_m=THR, decimals=3, js_bins=BINS,
        prediction_folder=str(pred_dir), fmc_folder=str(fmc_dir)), indent=2))
    print(f'{method} evaluation finished: {n} events, {len(widx)} wet pixels ({time.time() - t0:.0f} s)', flush=True)
    return out_dir
