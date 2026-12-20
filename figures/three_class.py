"""Three-class (Never / Sometimes / Always) PFM maps and confusion matrices for one site.

Usage: python figures/three_class.py --site inverurie|glasgow
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch


# =============================================================================
# SETTINGS
# =============================================================================
from data import OUT, load
SITES = {"inverurie": ("Inverurie", "Don", ("2D", "3D")),
         "glasgow": ("Glasgow", "Clyde", ("3D", "5D"))}
SITE_NAME, RIVER, DIMS = SITES["inverurie"]
OUTDIR = OUT / SITE_NAME
REFERENCE_SOURCES = {}
REFERENCE_MAPS = {}
REFERENCE_MASKS = {}
REFERENCE_META = {}
DPI = 230

METHODS = ("AK", "MFMC", "MLMC")

# PFM classification:
# Never       = PFM <= EPS
# Sometimes   = EPS < PFM < 1-EPS
# Always      = PFM >= 1-EPS
EPS = 1e-6
CROP_MARGIN = 20


# =============================================================================
# COLOURS
# =============================================================================
MATRICES = {}
SOURCES = {}
GEOMETRIES = {}
BASE_CLASS_COLORS = {
    0: "#d9d9d9",  # Never
    1: "#FFB000",  # Sometimes
    2: "#79B6FF",  # Always
}
BASE_CMAP = ListedColormap([
    BASE_CLASS_COLORS[0],
    BASE_CLASS_COLORS[1],
    BASE_CLASS_COLORS[2],
])
BASE_NORM = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], BASE_CMAP.N)

# Error types. Internal classes:
# 0=N, 1=S, 2=A
ERROR_PAIRS = [
    (0, 1),  # N -> S
    (0, 2),  # N -> A
    (1, 0),  # S -> N
    (1, 2),  # S -> A
    (2, 1),  # A -> S
    (2, 0),  # A -> N
]
ERROR_LABELS = {
    (0, 1): "Never → Sometimes",
    (0, 2): "Never → Always",
    (1, 0): "Sometimes → Never",
    (1, 2): "Sometimes → Always",
    (2, 1): "Always → Sometimes",
    (2, 0): "Always → Never",
}
ERROR_COLORS = {
    (0, 1): "#7b3294",
    (0, 2): "#c51b7d",
    (1, 0): "#d73027",
    (1, 2): "#f46d43",
    (2, 1): "#00a6ca",
    (2, 0): "#006837",
}
ERROR_CODE = {pair: i for i, pair in enumerate(ERROR_PAIRS)}
ERROR_CMAP = ListedColormap([ERROR_COLORS[p] for p in ERROR_PAIRS])
ERROR_NORM = BoundaryNorm(
    np.arange(-0.5, len(ERROR_PAIRS) + 0.5, 1),
    ERROR_CMAP.N
)

# confusion-matrix cells coloured by row percentage (0-100 %)
MATRIX_CMAP = plt.get_cmap("turbo")


# =============================================================================
# FILE IO
# =============================================================================
def classify_pfm(pfm: np.ndarray) -> np.ndarray:
    """0=Never, 1=Sometimes, 2=Always, -1=NoData."""
    out = np.full(pfm.shape, -1, dtype=np.int16)
    finite = np.isfinite(pfm)

    out[finite & (pfm <= EPS)] = 0
    out[finite & (pfm > EPS) & (pfm < 1.0 - EPS)] = 1
    out[finite & (pfm >= 1.0 - EPS)] = 2
    return out



def load_spatial_classes(dim,method):
    a,s,source=load(SITE_NAME,dim,method,['pfm_true','pfm_pred'])
    meta=s['meta']
    pred_pfm=a['pfm_pred']
    valid_extra=None
    if method=="MFMC":
        REFERENCE_MAPS[dim]=a['pfm_true']
        REFERENCE_MASKS[dim]=np.isfinite(a['pfm_true'])
        REFERENCE_SOURCES[dim]=source
    assert np.allclose(a['pfm_true'],REFERENCE_MAPS[dim],equal_nan=True)
    ref_pfm = REFERENCE_MAPS[dim]
    valid = REFERENCE_MASKS[dim]
    if ref_pfm.shape != pred_pfm.shape:
        raise ValueError(f"PFM shape mismatch: {dim} {method}")
    if valid_extra is not None and (valid_extra.shape != valid.shape or np.any(valid & ~valid_extra)):
        raise ValueError(f"Prediction domain does not cover common MFMC reference: {dim} {method}")
    if not valid.any() or not np.all(np.isfinite(pred_pfm[valid])):
        raise ValueError(f"Missing prediction pixels in common reference: {dim} {method}")
    for arr in (ref_pfm, pred_pfm):
        if np.any((arr[valid] < 0) | (arr[valid] > 1)):
            raise ValueError(f"Invalid PFM probabilities: {source}")
    t = classify_pfm(np.where(valid, ref_pfm, np.nan))
    q = classify_pfm(np.where(valid, pred_pfm, np.nan))
    cm = np.bincount(t[valid]*3+q[valid], minlength=9).reshape(3,3)[::-1,::-1]
    MATRICES[dim, method] = cm
    SOURCES[dim, method] = source
    GEOMETRIES[dim, method] = meta
    print(f"{dim} {method}: {source}\n{cm}", flush=True)
    return t, q


# =============================================================================
# CLASSIFICATION METRICS
# =============================================================================
def matrix_metrics(cm: np.ndarray):
    """cm order = [Always, Sometimes, Never] for rows and columns."""
    cm = cm.astype(float)
    total = cm.sum()
    diag = np.diag(cm)

    row_sum = cm.sum(axis=1)  # actual/reference totals
    col_sum = cm.sum(axis=0)  # predicted totals

    recall = np.divide(
        diag, row_sum,
        out=np.full(3, np.nan),
        where=row_sum != 0
    )
    precision = np.divide(
        diag, col_sum,
        out=np.full(3, np.nan),
        where=col_sum != 0
    )

    oa = diag.sum() / total
    ba = np.nanmean(recall)

    return {
        "oa": oa,
        "ba": ba,
        "precision": precision,  # A,S,N
        "recall": recall,        # A,S,N
        "n": int(total),
    }


# =============================================================================
# SPATIAL PLOT HELPERS
# =============================================================================
def make_error_overlay(
    ref_class: np.ndarray,
    pred_class: np.ndarray
) -> np.ndarray:
    overlay = np.full(ref_class.shape, np.nan, dtype=float)
    valid = (ref_class >= 0) & (pred_class >= 0)

    for pair, code in ERROR_CODE.items():
        src, dst = pair
        mask = valid & (ref_class == src) & (pred_class == dst)
        overlay[mask] = code

    return overlay


def crop_bounds(
    ref_class: np.ndarray,
    pred_class: np.ndarray
):
    # Crop to all non-Never FMC or prediction pixels.
    active = (
        ((ref_class >= 0) & (ref_class > 0))
        | ((pred_class >= 0) & (pred_class > 0))
    )

    if not np.any(active):
        active = (ref_class >= 0)

    rows, cols = np.where(active)
    r0 = max(int(rows.min()) - CROP_MARGIN, 0)
    r1 = min(int(rows.max()) + CROP_MARGIN + 1, ref_class.shape[0])
    c0 = max(int(cols.min()) - CROP_MARGIN, 0)
    c1 = min(int(cols.max()) + CROP_MARGIN + 1, ref_class.shape[1])
    return r0, r1, c0, c1



# =============================================================================
# MAP AND CONFUSION MATRIX
# =============================================================================

def combined_crop(spatial):
    """Common pixel extent of all six maps (all rasters share one grid)."""
    shapes = {arr.shape for pair in spatial.values() for arr in pair}
    if len(shapes) != 1:
        raise ValueError(
            f"Panels need a common grid; grids differ: {shapes}. "
            "Align the rasters first."
        )
    bounds = [crop_bounds(*spatial[(dim, method)])
              for dim in DIMS for method in METHODS]
    return (min(b[0] for b in bounds), max(b[1] for b in bounds),
            min(b[2] for b in bounds), max(b[3] for b in bounds))


def draw_spatial(ax, ref_class, pred_class, crop, dim, method, letter):
    r0, r1, c0, c1 = crop
    # FMC classes as background, misclassified pixels on top
    background = np.ma.masked_where(ref_class[r0:r1, c0:c1] < 0,
                                    ref_class[r0:r1, c0:c1])
    ax.imshow(background, cmap=BASE_CMAP, norm=BASE_NORM,
              interpolation="nearest", aspect="equal")
    overlay = make_error_overlay(ref_class, pred_class)
    ax.imshow(overlay[r0:r1, c0:c1], cmap=ERROR_CMAP, norm=ERROR_NORM,
              interpolation="nearest", aspect="equal")
    ax.set_title(f"{RIVER}-{dim} {method}", fontsize=18, pad=5)
    ax.text(0.016, 0.98, f"({letter})", transform=ax.transAxes,
            fontsize=15, ha="left", va="top", zorder=100,
            bbox=dict(boxstyle="square,pad=0.13", facecolor="white",
                      edgecolor="black", linewidth=.6))
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_matrix(ax, cm, dim, method):
    """Pixel counts and percentages within each FMC class."""
    row_sum = cm.sum(axis=1, keepdims=True).astype(float)
    pct = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=float),
                    where=row_sum != 0) * 100.0
    ax.imshow(pct, cmap=MATRIX_CMAP, vmin=0, vmax=100,
              interpolation="nearest", aspect="equal")
    # rows = FMC Always / Sometimes / Never; columns = predicted A/S/N
    ax.set_xticks([0, 1, 2], labels=["Always", "Sometimes", "Never"], fontsize=16)
    ax.set_yticks([0, 1, 2], labels=["Always", "Sometimes", "Never"], fontsize=16)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Predicted class", fontsize=16, labelpad=4)
    ax.set_ylabel("FMC class", fontsize=16)
    ax.tick_params(length=0, pad=4)
    for i in range(3):
        for j in range(3):
            val = pct[i, j]
            fg = "white" if (val <= 15.0 or val >= 75.0) else "black"
            ax.text(j, i, f"{int(cm[i,j]):,}\n{val:.2f}%",
                    ha="center", va="center", fontsize=16, color=fg)
    ax.set_xticks(np.arange(-.5, 3, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 3, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False, top=False)
    for s in ax.spines.values():
        s.set_linewidth(.8)
    metrics = matrix_metrics(cm)
    precision = metrics["precision"] * 100
    recall = metrics["recall"] * 100
    stats = (
        f"OA {metrics['oa']*100:.2f}%    BA {metrics['ba']*100:.2f}%\n"
        f"Precision A:{precision[0]:.1f}%  S:{precision[1]:.1f}%  N:{precision[2]:.1f}%\n"
        f"Recall A:{recall[0]:.1f}%  S:{recall[1]:.1f}%  N:{recall[2]:.1f}%"
    )
    return stats



def main():
    spatial = {}
    print("\nLoading current PFM and validating spatial errors...\n")
    for dim in DIMS:
        for method in ("MFMC", "AK", "MLMC"):
            ref_class, pred_class = load_spatial_classes(dim, method)
            spatial[(dim, method)] = (ref_class, pred_class)

    for dim in DIMS:
        totals = MATRICES[dim, "MFMC"].sum(axis=1)
        for method in METHODS:
            if not np.array_equal(MATRICES[dim, method].sum(axis=1), totals):
                raise RuntimeError(f"FMC class totals differ: {dim} {method}")
        print(f"FMC classes {dim}: A/S/N={totals.tolist()}")
    # common extent and pixel scale for all six maps
    first = next(iter(GEOMETRIES.values()))
    for key, meta in GEOMETRIES.items():
        if any(not np.isclose(first[k], meta[k], rtol=0, atol=.001) for k in ("nrows", "ncols", "cell", "xll", "yll")):
            raise ValueError(f"Grid geometry mismatch: {key}")
    crop = combined_crop(spatial)
    r0, r1, c0, c1 = crop
    ratio = (r1 - r0) / (c1 - c0)
    print(f"map extent (rows, cols): {crop}")

    # layout in inches
    fig_w = 21.5
    map_w = 5.35
    map_h = map_w * ratio     # preserve square 5m raster cells
    mat_w = 4.35             # 3x3 confusion matrix is square
    gap_map_mat = 0.68       # space for 'Predicted class' above the matrix
    gap_mat_stats = 0.30
    stats_h = 0.83
    group_gap = 0.56         # between previous metrics and next map title
    margin_top = 0.55
    footer_h = 2.35          # legends below the statistics
    fig_h = (margin_top + 2*(map_h + gap_map_mat + mat_w
             + gap_mat_stats + stats_h) + group_gap + footer_h)
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    centers = [3.72, 10.75, 17.78]  # horizontal physical inches

    def axes_inch(cx, bottom, width, height):
        return fig.add_axes([(cx-width/2)/fig_w, bottom/fig_h,
                             width/fig_w, height/fig_h])

    group_top = fig_h - margin_top
    for row, dim in enumerate(DIMS):
        map_bottom = group_top - map_h
        mat_top = map_bottom - gap_map_mat
        mat_bottom = mat_top - mat_w
        stats_top = mat_bottom - gap_mat_stats

        for col, method in enumerate(METHODS):
            ref_class, pred_class = spatial[(dim, method)]
            cx = centers[col]
            ax_map = axes_inch(cx, map_bottom, map_w, map_h)
            draw_spatial(ax_map, ref_class, pred_class, crop, dim, method,
                         chr(ord('a') + row*3 + col))
            ax_cm = axes_inch(cx, mat_bottom, mat_w, mat_w)
            stats = draw_matrix(ax_cm, MATRICES[(dim, method)], dim, method)
            fig.text(cx/fig_w, stats_top/fig_h, stats, ha='center',
                     va='top', fontsize=15, linespacing=1.20)
        group_top = stats_top - stats_h - group_gap

    class_handles = [
        Patch(facecolor=BASE_CLASS_COLORS[k], edgecolor='black',
              label=f'FMC {name}')
        for k, name in [(2,'Always'), (1,'Sometimes'), (0,'Never')]
    ]
    error_handles = [Patch(facecolor=ERROR_COLORS[p], edgecolor='black',
                           label=ERROR_LABELS[p]) for p in ERROR_PAIRS]
    legend_bottom = 0.69
    legend_height = 1.55
    legend_left = fig.add_axes([0.015, legend_bottom / fig_h,
                                0.455, legend_height / fig_h])
    legend_right = fig.add_axes([0.495, legend_bottom / fig_h,
                                 0.49, legend_height / fig_h])
    for legend_ax in (legend_left, legend_right):
        legend_ax.axis('off')
    legend_left.legend(handles=class_handles, loc='center', ncol=3,
                       frameon=True, title='FMC class background',
                       fontsize=17, title_fontsize=17,
                       columnspacing=0.85, handletextpad=0.35, labelspacing=0.6)
    legend_right.legend(handles=error_handles, loc='center', ncol=3,
                        frameon=True, title='Misclassification type',
                        fontsize=17, title_fontsize=17,
                        columnspacing=0.7, handletextpad=0.3, labelspacing=0.65)

    stem = OUTDIR / f"{SITE_NAME}_{'_'.join(DIMS)}_spatial_matrix"
    fig.savefig(str(stem)+'.png', dpi=DPI, bbox_inches='tight',
                pad_inches=0.18, facecolor='white')
    fig.savefig(str(stem)+'.pdf', bbox_inches='tight',
                pad_inches=0.18, facecolor='white')
    plt.close(fig)
    print(f"saved {stem}.png")



if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument("--site", choices=list(SITES), required=True)
    SITE_NAME, RIVER, DIMS = SITES[p.parse_args().site]
    OUTDIR = OUT / SITE_NAME
    OUTDIR.mkdir(parents=True, exist_ok=True)
    main()
    (OUTDIR/'three_class.json').write_text(json.dumps([dict(dim=d,method=m,source=SOURCES[d,m],order=['Always','Sometimes','Never'],matrix=MATRICES[d,m].tolist()) for d in DIMS for m in METHODS],indent=2))

