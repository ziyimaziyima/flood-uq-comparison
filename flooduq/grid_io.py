"""Reading LISFLOOD-FP maximum-depth grids (ESRI ASCII .max/.asc) and sparse .npy maps."""
import json
import os
from pathlib import Path

import numpy as np

_ESRI_KEYS = {'ncols', 'nrows', 'xllcorner', 'yllcorner', 'xllcenter', 'yllcenter',
              'cellsize', 'nodata_value'}
_REFERENCE_HEADERS = {}
_BAD = {}

# File names tried for event i, in order.
NAME_PATTERNS = ("MC_Glasgow_{i:05d}.max", "MC_Inverurie_{i:05d}.max",
                 "Glasgow_test_{i}.max", "Inverurie_test_{i}.max", "{i}.max", "AK{i}.max",
                 "Glasgow_test_{i}.asc", "Inverurie_test_{i}.asc", "{i}.asc",
                 "MC_Glasgow_{i:05d}.npy", "MC_Inverurie_{i:05d}.npy")


def _complete_header(h):
    return ({'ncols', 'nrows', 'cellsize'}.issubset(h)
            and ('xllcorner' in h or 'xllcenter' in h)
            and ('yllcorner' in h or 'yllcenter' in h))


def _read_header_lines(f):
    h = {}
    for _ in range(80):
        line = f.readline()
        if not line:
            break
        parts = line.decode('ascii').lstrip('\ufeff').split()
        if not parts:
            continue
        if parts[0].lower() not in _ESRI_KEYS:
            break
        h[parts[0].lower()] = parts[-1]
    return h


def _reference_header(path):
    """Header of another complete grid in the same folder (some outputs lost their header)."""
    root = os.path.dirname(os.path.abspath(path))
    if root in _REFERENCE_HEADERS:
        return dict(_REFERENCE_HEADERS[root])
    primary = [os.path.join(root, f'MC_{name}_00001.max') for name in ('Glasgow', 'Inverurie')]
    candidates = primary + [str(p) for p in sorted(Path(root).glob('*.max')) if str(p) not in primary]
    for donor in candidates:
        if os.path.abspath(donor) == os.path.abspath(path):
            continue
        try:
            with open(donor, 'rb') as f:
                h = _read_header_lines(f)
            if _complete_header(h):
                _REFERENCE_HEADERS[root] = dict(h)
                return h
        except (OSError, UnicodeError):
            continue
    raise RuntimeError('Header missing and no complete header found in ' + root)


def _read_ascii_grid(path):
    h = {}
    first = b''
    with open(path, 'rb') as f:
        for _ in range(80):
            line = f.readline()
            if not line:
                break
            stripped = line.strip()
            if not stripped:
                continue
            token = stripped.split(None, 1)[0].decode('ascii').lstrip('\ufeff')
            if token.lower() in _ESRI_KEYS:
                h[token.lower()] = stripped.decode('ascii').split()[-1]
                continue
            float(token)  # first data row
            first = line
            break
        if not first:
            raise RuntimeError('Grid has no numeric data: ' + str(path))
        payload = first + f.read()
    if not _complete_header(h):
        reference = _reference_header(path)
        for key, value in h.items():
            if key in reference and float(value) != float(reference[key]):
                raise RuntimeError(f'Partial header disagrees with reference ({key}): {path}')
        reference.update(h)
        h = reference
    nr, nc = int(float(h['nrows'])), int(float(h['ncols']))
    if len(first.split()) != nc:
        raise RuntimeError('First data row does not match ncols: ' + str(path))
    a = np.fromstring(payload, sep=' ', dtype=np.float32)
    if a.size != nr * nc:
        raise RuntimeError(f'Incomplete grid {path}: {a.size} values, expected {nr * nc}')
    a = a.reshape(nr, nc)
    nodata = float(h.get('nodata_value', -9999))
    a[a == nodata] = np.nan
    a = np.nan_to_num(a, copy=False, nan=0, posinf=0, neginf=0)
    a[a < 0] = 0
    meta = dict(nrows=nr, ncols=nc,
                xll=float(h.get('xllcorner', h.get('xllcenter', 0))),
                yll=float(h.get('yllcorner', h.get('yllcenter', 0))),
                cell=float(h['cellsize']), nodata=nodata)
    return a, meta


def mark_bad(path, message):
    if path:
        try:
            st = os.stat(path)
            _BAD[path] = (st.st_size, st.st_mtime_ns)
        except OSError:
            pass
        print(f"skipping {path}: {message}", flush=True)


def find_grid(root, i):
    """Path of the map of event i (1-based) in root, or None."""
    for pattern in NAME_PATTERNS:
        path = os.path.join(root, pattern.format(i=i))
        try:
            st = os.stat(path)
        except OSError:
            continue
        if st.st_size > 0 and _BAD.get(path) != (st.st_size, st.st_mtime_ns):
            return path
    return None


def read_grid(path):
    """Return (depth array, metadata); (None, None) if the file is unusable."""
    if path is None:
        return None, None
    try:
        st = os.stat(path)
        if _BAD.get(path) == (st.st_size, st.st_mtime_ns):
            return None, None
        if path.lower().endswith('.npy'):
            with open(path + '.json', encoding='utf-8-sig') as f:
                meta = json.load(f)
            a = np.load(path, allow_pickle=False)
            if a.dtype.names == ('index', 'depth'):
                shape = tuple(meta['full_shape']) if 'full_shape' in meta else (int(meta['nrows']), int(meta['ncols']))
                full = np.zeros(shape, np.float32)
                full.ravel()[a['index'].astype(np.int64)] = a['depth']
                a = full
            if a.ndim != 2 or not a.size:
                raise ValueError("invalid NPY grid")
            a = np.asarray(a, dtype=np.float32)
            np.nan_to_num(a, copy=False, nan=0, posinf=0, neginf=0)
            a[a < 0] = 0
            return a, meta
        return _read_ascii_grid(path)
    except (OSError, ValueError, KeyError, RuntimeError, UnicodeError, EOFError, IndexError, TypeError) as exc:
        mark_bad(path, exc)
        return None, None


def upsample(a, target_shape):
    """Map a 10 m grid onto the 5 m grid by repeating each cell (2 x 2) and cropping."""
    rr = int(np.ceil(target_shape[0] / a.shape[0]))
    cc = int(np.ceil(target_shape[1] / a.shape[1]))
    return np.repeat(np.repeat(a, rr, 0), cc, 1)[:target_shape[0], :target_shape[1]]
