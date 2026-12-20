"""Local windows W1-W3: location map, mean depth, PFM (pp), STD bias and misclassification.

Usage: python figures/local.py
"""
from data import OUT, load
from functools import lru_cache
import os, json, csv
import numpy as np, pandas as pd
from scipy.ndimage import uniform_filter
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm, TwoSlopeNorm, ListedColormap
from matplotlib.patches import Rectangle, Patch
from matplotlib.ticker import MultipleLocator, FuncFormatter

# ------------------------------------------------------------------ settings
OUT_DIR = OUT/'local'
METHODS   = ['AK', 'MFMC', 'MLMC']
# window: (grid, low-dim case, high-dim case, (xmin, xmax, ymin, ymax) in m)
WINDOWS = {
    'W1': ('Inver', 'Inver-2d', 'Inver-3d', (377650, 378700, 820050, 821400)),
    'W2': ('Glas',  'Glas-3d',  'Glas-5d',  (267000, 269200, 660100, 662300)),
    'W3': ('Glas',  'Glas-3d',  'Glas-5d',  (262250, 263100, 661900, 662750)),
}
RIVER_LABELS = {'Inver': [('R. Don', 375500, 820650), ('R. Urie', 376350, 822650)],
                'Glas':  [('R. Clyde', 260700, 661750), ('R. North Calder', 267700, 663900),
                          ('R. Rotten Calder', 266200, 658300)]}
SHOW_PIXELS = False          # set True to draw the representative pixels P1-P4 on the maps
SMOOTH = 11                  # smoothing window for pixel selection (cells; 11 x 5 m = 55 m)
EDGE = 10                    # ignore cells closer than EDGE cells to window border
os.makedirs(OUT_DIR, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})

# ------------------------------------------------------------------ I/O
HDR = {}
@lru_cache(maxsize=12)
def read_maps(case, method):
    site, dim = case.split('-')
    city = {'Inver':'Inverurie','Glas':'Glasgow'}[site]
    keys = ('pfm_true','pfm_pred','mean_true','std_true','mean_bias','std_bias','pfm_bias')
    return load(city, dim.upper(), method, keys)

def init_headers():
    for g,c in [('Inver','Inver-2d'),('Glas','Glas-3d')]:
        h=read_maps(c,'AK')[1]['meta']
        HDR[g]=dict(h,xllcorner=h['xll'],yllcorner=h['yll'],cellsize=h['cell'])
def L(case,method,name):
    return read_maps(case,method)[0][name]

def extent(g):
    h = HDR[g]; return [h['xllcorner'], h['xllcorner'] + h['ncols'] * h['cellsize'],
                        h['yllcorner'], h['yllcorner'] + h['nrows'] * h['cellsize']]
def xy2rc(g, x, y):
    h = HDR[g]; top = h['yllcorner'] + h['nrows'] * h['cellsize']
    return int((top - y) // h['cellsize']), int((x - h['xllcorner']) // h['cellsize'])
def rc2xy(g, r, c):
    h = HDR[g]; top = h['yllcorner'] + h['nrows'] * h['cellsize']
    return h['xllcorner'] + (c + 0.5) * h['cellsize'], top - (r + 0.5) * h['cellsize']
def win_slice(g, win):
    x0, x1, y0, y1 = win; r0, c0 = xy2rc(g, x0, y1); r1, c1 = xy2rc(g, x1, y0); return r0, r1, c0, c1

def f_pfm_fmc(m): return 'pfm_true'
def f_pfm_m(m): return 'pfm_pred'
def f_bias(m,kind): return {'depth':'mean_bias','pfm':'pfm_bias','std':'std_bias'}[kind]

def nansmooth(a, k=SMOOTH):
    v = np.where(np.isnan(a), 0, a); w = (~np.isnan(a)).astype(float)
    s, n = uniform_filter(v, k), uniform_filter(w, k)
    return np.where(n > 0.5, s / np.maximum(n, 1e-9), np.nan)

def select_pixels():
    out = {}
    for W, (g, lo, hi, win) in WINDOWS.items():
        r0, r1, c0, c1 = win_slice(g, win); cut = lambda a: a[r0:r1, c0:c1]
        pF = cut(L(hi, 'AK', 'pfm_true')); dF = cut(L(hi, 'AK', 'mean_true'))
        jb = nansmooth(cut((L(hi, 'AK', f_bias('AK', 'depth')) + L(hi, 'MFMC', f_bias('MFMC', 'depth'))) / 2))
        jp = nansmooth(cut((L(hi, 'AK', f_bias('AK', 'pfm')) + L(hi, 'MFMC', f_bias('MFMC', 'pfm'))) / 2))
        nr, nc = pF.shape; rr, cc = np.mgrid[0:nr, 0:nc]
        inner = np.zeros_like(pF, bool); inner[EDGE:-EDGE, EDGE:-EDGE] = True
        pick = {}
        thr = np.nanpercentile(dF[pF == 1], 90)                       # main channel depth threshold
        m = (pF == 1) & (dF >= thr) & inner
        pick['P1'] = (np.nanargmin(np.where(m, np.hypot(rr - nr / 2, cc - nc / 2), np.nan)),
                      'channel: FMC Always, depth in top 10% of window, closest to window centre')
        m = (pF > 0) & (dF < thr) & (dF > 0.05) & np.isfinite(jb) & inner
        i2 = np.nanargmax(np.where(m, jb, np.nan)); p2 = np.unravel_index(i2, pF.shape)
        pick['P2'] = (i2, 'floodplain: largest positive smoothed AK/MFMC mean-depth bias')
        if W == 'W1':
            pick['P4'] = (np.nanargmin(np.where(m, jb, np.nan)),
                          'floodplain: most negative smoothed AK/MFMC mean-depth bias')
        m = (pF < 0.2) & np.isfinite(jp) & (jp != 0) & inner & (np.hypot(rr - p2[0], cc - p2[1]) >= 20)
        pick['P3'] = (np.nanargmax(np.where(m, jp, np.nan)),
                      'margin: FMC PFM<0.2, >=100 m from P2, largest smoothed AK/MFMC PFM overestimation')
        out[W] = {'grid': g, 'cases': [lo, hi], 'window': win, 'pixels': {}}
        for pn in sorted(pick):
            i, rule = pick[pn]; r, c = np.unravel_index(i, pF.shape); R, C = int(r + r0), int(c + c0)
            x, y = rc2xy(g, R, C)
            out[W]['pixels'][pn] = {'row': R, 'col': C, 'x': round(x, 2), 'y': round(y, 2), 'rule': rule}
    return out

def write_pixels_csv(sel):
    rows = []
    for W, v in sel.items():
        x0, x1, y0, y1 = v['window']; r0, r1, c0, c1 = win_slice(v['grid'], v['window'])
        rows.append({'window': W, 'item': 'WINDOW', 'x': f'{x0}-{x1}', 'y': f'{y0}-{y1}',
                     'row': f'{r0}-{r1}', 'col': f'{c0}-{c1}', 'case': '', 'rule': ''})
        for pn, p in v['pixels'].items():
            for case in v['cases']:
                R, C = p['row'], p['col']
                d = {'window': W, 'item': pn, 'x': p['x'], 'y': p['y'], 'row': R, 'col': C, 'case': case, 'rule': p['rule'],
                     'FMC_mean': L(case, 'AK', 'mean_true')[R, C], 'FMC_PFM': L(case, 'AK', 'pfm_true')[R, C],
                     'FMC_STD': L(case, 'AK', 'std_true')[R, C]}
                for m in METHODS:
                    d[f'{m}_depth_bias'] = L(case, m, f_bias(m, 'depth'))[R, C]
                    d[f'{m}_PFM'] = L(case, m, f_pfm_m(m))[R, C]
                    d[f'{m}_STD_bias'] = L(case, m, f_bias(m, 'std'))[R, C]
                rows.append(d)
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, 'local_windows_and_pixels.csv'), index=False, float_format='%.4f')

# ------------------------------------------------------------------ statistics + LaTeX table
def cls3(p): return np.where(p <= 0, 0, np.where(p >= 1, 2, 1))       # 0 Never, 1 Sometimes, 2 Always

def window_stats():
    rows = []
    for W, (g, lo, hi, win) in WINDOWS.items():
        r0, r1, c0, c1 = win_slice(g, win)
        for case in [lo, hi]:
            for m in METHODS:
                pF, pM = L(case, m, f_pfm_fmc(m)), L(case, m, f_pfm_m(m))
                # statistics mask: all valid pixels with valid-event FMC PFM > 0 (same mask for all methods/metrics)
                B = {k: L(case, m, f_bias(m, k)) for k in ['depth', 'pfm', 'std']}
                wet = L(case, 'AK', 'pfm_true') > 0
                for b in B.values(): wet &= np.isfinite(b)
                inW = np.zeros_like(wet); inW[r0:r1, c0:c1] = True
                # misclassification counts use the method's own FMC reference over all pixels
                F, M = cls3(pF), cls3(pM); anyw = (pF > 0) | (pM > 0)
                NS, SN = anyw & (F == 0) & (M == 1), anyw & (F == 1) & (M == 0)
                d = {'window': W, 'case': case, 'dim': case.split('-')[1].upper(), 'method': m}
                for kind in ['depth', 'pfm', 'std']:
                    b = np.abs(B[kind])  # PFM bias is already in percentage points
                    d[f'{kind}_window'] = np.mean(b[wet & inW]); d[f'{kind}_domain'] = np.mean(b[wet])
                d['NS_window'] = int((NS & inW).sum()); d['SN_window'] = int((SN & inW).sum())
                d['NS_share_domain_pct'] = 100 * (NS & inW).sum() / max(NS.sum(), 1)
                d['SN_share_domain_pct'] = 100 * (SN & inW).sum() / max(SN.sum(), 1)
                rows.append(d)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, 'local_window_statistics.csv'), index=False, float_format='%.4f')
    return df

def latex_table(df):
    """Writes Table 6 (domain, wet area) and Table 7 (windows) as LaTeX; PFM in pp."""
    dim = lambda c: c.split('-')[1].upper()
    T = [r'\begin{table}[htbp]', r'\centering',
         r'\caption{Absolute mean depth bias, PFM bias and STD bias averaged over the wet area for the Inverurie and '
         r'Glasgow case studies. The wet area is defined as all valid pixels with a non-zero FMC inundation probability '
         r'(PFM $>0$), and the same mask is used for all methods and metrics. PFM bias is given in percentage points (pp).}',
         r'\label{tab:bias_metrics}', r'\begin{tabular}{lllccc}', r'\hline',
         r'Case study & Dimension & Method & Mean depth bias (m) & PFM bias (pp) & STD bias (m) \\', r'\hline']
    dd = df.drop_duplicates(['case', 'method'])
    for cs, cases in [('Inverurie', ['Inver-2d', 'Inver-3d']), ('Glasgow', ['Glas-3d', 'Glas-5d'])]:
        for k, c in enumerate(cases):
            for j, m in enumerate(METHODS):
                r = dd[(dd.case == c) & (dd.method == m)].iloc[0]
                c1 = rf'\multirow{{6}}{{*}}{{{cs}}}' if k == 0 and j == 0 else ''
                c2 = rf'\multirow{{3}}{{*}}{{{dim(c)}}}' if j == 0 else ''
                T.append(f'{c1} & {c2} & {m} & {r.depth_domain:.4f} & {r.pfm_domain:.2f} & {r.std_domain:.4f} \\\\')
        T.append(r'\hline')
    T += [r'\end{tabular}', r'\end{table}', '']
    T += [r'\begin{table}[htbp]', r'\centering', r'\footnotesize',
          r'\caption{Absolute mean depth bias, PFM bias and STD bias averaged over the wet area within each local window, '
          r'together with the number of Never$\rightarrow$Sometimes (N$\rightarrow$S) and Sometimes$\rightarrow$Never '
          r'(S$\rightarrow$N) misclassified pixels within each window. The wet area is defined as all valid pixels with a '
          r'non-zero FMC inundation probability (PFM $>0$). PFM bias is given in percentage points (pp). The corresponding '
          r'domain averages are given in Table~\ref{tab:bias_metrics}.}',
          r'\label{tab:local_metrics}', r'\begin{tabular}{lllccccc}', r'\hline',
          r'Window & Dimension & Method & Mean depth bias (m) & PFM bias (pp) & STD bias (m) & N$\rightarrow$S & S$\rightarrow$N \\',
          r'\hline']
    for W in WINDOWS:
        sub = df[df.window == W]
        for k, dm in enumerate(dict.fromkeys(sub.dim)):
            for j, (_, r) in enumerate(sub[sub.dim == dm].iterrows()):
                c1 = rf'\multirow{{6}}{{*}}{{{W}}}' if k == 0 and j == 0 else ''
                c2 = rf'\multirow{{3}}{{*}}{{{dm}}}' if j == 0 else ''
                T.append(f'{c1} & {c2} & {r.method} & {r.depth_window:.4f} & {r.pfm_window:.2f} & '
                         f'{r.std_window:.4f} & {r.NS_window} & {r.SN_window} \\\\')
            T.append(r'\cline{2-8}' if k == 0 else r'\hline')
    T += [r'\end{tabular}', r'\end{table}']
    open(os.path.join(OUT_DIR, 'local_metrics_table.tex'), 'w').write('\n'.join(T))

# ------------------------------------------------------------------ figures
def save(fig, name):
    for ext in ['pdf', 'png']:
        fig.savefig(os.path.join(OUT_DIR, f'{name}.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)

def fig_study_area():
    cases = {'Inver': 'Inver-3d', 'Glas': 'Glas-5d'}; E = {g: extent(g) for g in cases}
    ratio = lambda e: (e[1] - e[0]) / (e[3] - e[2])
    fig = plt.figure(figsize=(12, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[ratio(E['Inver']), ratio(E['Glas']), 0.06], wspace=0.12)
    axes = [fig.add_subplot(gs[0]), fig.add_subplot(gs[1])]; cax = fig.add_subplot(gs[2])
    km = FuncFormatter(lambda v, p: f'{v / 1000:g}')
    for ax, g, tag in [(axes[0], 'Inver', '(a) River Don'), (axes[1], 'Glas', '(b) River Clyde')]:
        p = L(cases[g], 'AK', 'pfm_true')
        im = ax.imshow(np.where(p > 0, p, np.nan), extent=E[g], cmap='Blues', vmin=0, vmax=1, interpolation='nearest')
        for W, (gg, _, _, (x0, x1, y0, y1)) in WINDOWS.items():
            if gg != g: continue
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec='#d62728', lw=1.6))
            ax.text(x0 + 40, y1 - 40, W, color='#d62728', fontsize=10, weight='bold', va='top',
                    bbox=dict(fc='white', ec='none', alpha=.85, pad=1))
        for t, x, y in RIVER_LABELS[g]: ax.text(x, y, t, fontsize=8, style='italic', color='0.25')
        ax.text(0.02, 0.98, tag, transform=ax.transAxes, va='top', fontsize=10, weight='bold',
                bbox=dict(fc='white', ec='none', alpha=.85, pad=1.5))
        ax.xaxis.set_major_formatter(km); ax.yaxis.set_major_formatter(km)
        ax.set_xlabel('Easting (km)'); ax.tick_params(labelsize=8)
        e = E[g]; sx, sy = e[0] + 0.05 * (e[1] - e[0]), e[2] + 0.05 * (e[3] - e[2])
        ax.plot([sx, sx + 1000], [sy, sy], color='k', lw=2.5)
        ax.text(sx + 500, sy + 0.015 * (e[3] - e[2]), '1 km', ha='center', va='bottom', fontsize=8)
        tip, tail = ((0.93, 0.2), (0.93, 0.07)) if g == 'Inver' else ((0.97, 0.97), (0.97, 0.85))
        ax.annotate('N', xy=tip, xytext=tail, xycoords='axes fraction', ha='center', va='center',
                    fontsize=10, weight='bold', arrowprops=dict(arrowstyle='-|>', color='k', lw=1.4))
    axes[0].set_ylabel('Northing (km)')
    cb = fig.colorbar(im, cax=cax); cb.set_label('FMC inundation probability (-)')
    save(fig, 'local_windows_study_area')

def _markers(ax, sel, W):
    for pn, p in sel[W]['pixels'].items():
        ax.plot(p['x'], p['y'], 'o', ms=6, mfc='yellow', mec='k', mew=1)
        ax.annotate(pn, (p['x'], p['y']), xytext=(4, 4), textcoords='offset points', fontsize=8, weight='bold',
                    bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=.8))

def _axes_fmt(ax, first_col, last_row, win):
    step = 500 if (win[1] - win[0]) > 1500 else 200
    ax.xaxis.set_major_locator(MultipleLocator(step)); ax.yaxis.set_major_locator(MultipleLocator(step))
    f = FuncFormatter(lambda v, p: f'{v / 1000:.1f}'); ax.xaxis.set_major_formatter(f); ax.yaxis.set_major_formatter(f)
    ax.tick_params(labelsize=7)
    if last_row: ax.set_xlabel('Easting (km)', fontsize=8)
    if first_col: ax.set_ylabel('Northing (km)', fontsize=8)

BIAS = {'depth': ('Mean depth bias (m)', lambda: SymLogNorm(1e-3, vmin=-0.1, vmax=0.1)),
        'pfm':   ('PFM bias (pp)',       lambda: TwoSlopeNorm(0, -50, 50)),
        'std':   ('STD bias (m)',        lambda: SymLogNorm(1e-3, vmin=-0.1, vmax=0.1))}
TITLE = {'depth': 'Mean depth bias', 'pfm': 'PFM bias', 'std': 'STD bias', 'misclass': 'Misclassification'}
MIS_COL = ['white', '#cfe2f3', '#fff2a8', '#e6e6e6', '#7b3294', '#d01c8b', '#d7191c', '#fdae61', '#2c7bb6', '#1a9641']
MIS_LAB = {1: 'Always (correct)', 2: 'Sometimes (correct)', 4: 'Never→Sometimes', 5: 'Never→Always',
           6: 'Sometimes→Never', 7: 'Sometimes→Always', 8: 'Always→Sometimes', 9: 'Always→Never'}
MIS_SHORT = {4: 'N→S', 5: 'N→A', 6: 'S→N', 7: 'S→A', 8: 'A→S', 9: 'A→N'}

def fig_windows(sel):
    for W, (g, lo, hi, win) in WINDOWS.items():
        r0, r1, c0, c1 = win_slice(g, win); cut = lambda a: a[r0:r1, c0:c1]
        figsize = (10.5, 2 * 2.95 * (win[3] - win[2]) / (win[1] - win[0]) + 0.9)
        for kind in ['depth', 'pfm', 'std', 'misclass']:
            fig, ax = plt.subplots(2, 3, figsize=figsize, constrained_layout=True)
            for i, case in enumerate([lo, hi]):
                for j, m in enumerate(METHODS):
                    a_ = ax[i, j]
                    pF, pM = cut(L(case, m, f_pfm_fmc(m))), cut(L(case, m, f_pfm_m(m)))
                    wet = (pF > 0) | (pM > 0)
                    if kind != 'misclass':
                        b = cut(L(case, m, f_bias(m, kind)))
                        im = a_.imshow(np.where(wet, b, np.nan), extent=win, cmap='RdBu_r',
                                       norm=BIAS[kind][1](), interpolation='nearest')
                    else:
                        F, M = cls3(pF), cls3(pM); code = np.zeros(F.shape, int); ok = wet & (F == M)
                        code[ok & (F == 2)] = 1; code[ok & (F == 1)] = 2
                        for (f, mm), k in {(0, 1): 4, (0, 2): 5, (1, 0): 6, (1, 2): 7, (2, 1): 8, (2, 0): 9}.items():
                            code[wet & (F == f) & (M == mm)] = k
                        a_.imshow(code, extent=win, cmap=ListedColormap(MIS_COL), vmin=-0.5, vmax=9.5,
                                  interpolation='nearest')
                        txt = '\n'.join(f'{MIS_SHORT[k]}: {(code == k).sum()}' for k in range(4, 10) if (code == k).sum())
                        a_.text(0.02, 0.02, txt or 'none', transform=a_.transAxes, fontsize=7.5, va='bottom',
                                bbox=dict(fc='white', ec='0.6', alpha=.9, pad=2))
                    river = 'Don' if g == 'Inver' else 'Clyde'
                    a_.set_title(f"{river}-{case.split('-')[1].upper()} {m}: {TITLE[kind]}", fontsize=10)
                    a_.text(0.02, 0.98, f"({'abcdef'[3 * i + j]})", transform=a_.transAxes, va='top', ha='left',
                            fontsize=10, bbox=dict(boxstyle='square,pad=0.2', fc='white', ec='k', lw=0.6), zorder=5)
                    if SHOW_PIXELS: _markers(a_, sel, W)
                    _axes_fmt(a_, j == 0, i == 1, win)
            if kind != 'misclass':
                cb = fig.colorbar(im, ax=ax, shrink=.8); cb.set_label(BIAS[kind][0])
                if kind == 'pfm': cb.set_ticks([-50, -25, 0, 25, 50])
            else:
                fig.legend(handles=[Patch(fc=MIS_COL[k], ec='k', lw=.3, label=v) for k, v in MIS_LAB.items()],
                           loc='outside lower center', ncol=4, fontsize=8, frameon=False)
            save(fig, f'{W}_{kind}')

# ------------------------------------------------------------------ main
if __name__ == '__main__':
    init_headers()
    sel = select_pixels()
    json.dump(sel, open(os.path.join(OUT_DIR, 'local_selection.json'), 'w'), indent=1, default=float)
    write_pixels_csv(sel)
    df = window_stats(); latex_table(df)
    fig_study_area(); fig_windows(sel)
    print('Done. Outputs in', OUT_DIR)
