"""Statistics quoted in the paper (fractions 0-1, PFM bias in pp).

Usage: python figures/paper_stats.py

Positive-bias bins use all positive pixels, including dry FMC pixels.
Transition counts use the whole region. Empty subsets yield blank statistics.
"""
import csv
import numpy as np
import data
import local

KEYS = ('pfm_true', 'pfm_pred', 'pfm_bias', 'std_bias')
CASES = [('Inverurie', '2D'), ('Inverurie', '3D'),
         ('Glasgow', '3D'), ('Glasgow', '5D')]


def cls(p):
    return np.where(p <= 1e-6, 0, np.where(p >= 1-1e-6, 2, 1)).astype(np.int8)


def fraction(a, b):
    return a / b if b else None


def measure(a, fn, *args):
    return fn(a, *args) if a.size else None


def statistics(city, dim, method):
    a, settings, path = data.load(city, dim, method, KEYS)
    grid = 'Inver' if city == 'Inverurie' else 'Glas'
    meta = settings['meta']
    local.HDR[grid] = dict(meta, xllcorner=meta['xll'], yllcorner=meta['yll'],
                           cellsize=meta['cell'])
    p, q, bias, std = (a[k] for k in KEYS)
    if any(x.shape != (meta['nrows'], meta['ncols']) for x in a.values()):
        raise ValueError(f'Unexpected map dimensions in {path}')
    wet = p > 0
    n = np.count_nonzero(wet)
    valid = np.isfinite(p) & np.isfinite(q)
    F, M = cls(p), cls(q)
    sn = valid & (F == 1) & (M == 0)
    ns = valid & (F == 0) & (M == 1)
    prob = p[sn]
    positive = bias[bias > 0]
    wet_bias = bias[wet]
    yield 'domain', {
        'wet_count': n,
        'frac_over': measure(wet_bias > 0, np.mean),
        'frac_under': measure(wet_bias < 0, np.mean),
        'positive_count': positive.size,
        'frac_positive_0_20_pp': measure(positive <= 20, np.mean),
        'frac_positive_20_40_pp': measure((positive > 20) & (positive <= 40), np.mean),
        'frac_positive_gt40_pp': measure(positive > 40, np.mean),
        'pfm_bias_min_pp': measure(wet_bias, np.min),
        'pfm_bias_max_pp': measure(wet_bias, np.max),
        'frac_std_under': measure(std[wet] < 0, np.mean),
        'sn_count': prob.size,
        'sn_pfm_true_median': measure(prob, np.median),
        'sn_pfm_true_p90': measure(prob, np.percentile, 90),
        'sn_frac_pfm_true_lt_0.01': measure(prob < 0.01, np.mean),
        'ns_count': np.count_nonzero(ns),
        'ns_count_over_wet': fraction(np.count_nonzero(ns), n),
        'always_to_never_count': np.count_nonzero(valid & (F == 2) & (M == 0)),
    }
    for region, (site, _, _, bounds) in local.WINDOWS.items():
        if site != grid:
            continue
        r0, r1, c0, c1 = local.win_slice(grid, bounds)
        if not (0 <= r0 < r1 <= p.shape[0] and 0 <= c0 < c1 <= p.shape[1]):
            raise ValueError(f'{region} outside {path}')
        win = np.s_[r0:r1, c0:c1]
        nw = np.count_nonzero(wet[win])
        sw = (F[win] == 1) & np.isfinite(p[win])
        sn_prob = p[win][sn[win]]
        result = {
            'wet_count': nw,
            'frac_domain_wet': fraction(nw, n),
            'fmc_sometimes_count': np.count_nonzero(sw),
            'sn_count': sn_prob.size,
            'ns_count': np.count_nonzero(ns[win]),
            'sn_frac_fmc_sometimes': fraction(sn_prob.size, np.count_nonzero(sw)),
            'sn_pfm_true_median': measure(sn_prob, np.median),
        }
        if region == 'W3':
            b = bias[win][sw]
            result.update(sometimes_mean_pfm_bias_pp=measure(b, np.mean),
                          sometimes_frac_pfm_bias_gt10_pp=measure(b > 10, np.mean),
                          sometimes_max_pfm_bias_pp=measure(b, np.max))
        yield region, result


def main():
    output = data.OUT / 'paper_stats.csv'
    rows = []
    for city, dim in CASES:
        for method in ('AK', 'MFMC', 'MLMC'):
            for region, metrics in statistics(city, dim, method):
                for metric, value in metrics.items():
                    if isinstance(value, (int, np.integer)):
                        text = str(value)
                    else:
                        text = '' if value is None else f'{value:.4f}'
                    rows.append((f'{city}_{dim}', method, region, metric, text))
    with output.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['case', 'method', 'region', 'metric', 'value'])
        writer.writerows(rows)
    print(f'Saved {len(rows)} rows to {output}')


if __name__ == '__main__':
    main()
