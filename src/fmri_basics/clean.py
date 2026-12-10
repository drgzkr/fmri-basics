"""Cleaning region or voxel time series: trends, slow drifts, confounds, filters and scrubbing.

Data are ``(n_features, T)``. Design matrices and confound tables are ``(T, n_regressors)``, with
time in the rows, as fMRIPrep writes them. Every step works within runs when given ``edges``, so
nothing is fitted or filtered across a run boundary. NaN rows stay NaN.

Ported from DynamicFC (``preprocessing/confounds.py``), which works on ``(T, N)`` arrays; here
the arrays are features by time and every function knows about runs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._check import features_by_time
from .runs import check_edges, single_run, valid_rows


def _edges(edges, T):
    return check_edges(single_run(T) if edges is None else edges, T)


def _design(confounds, T) -> np.ndarray:
    C = np.asarray(confounds, float)
    C = C[:, None] if C.ndim == 1 else C
    if C.shape[0] != T:
        hint = " Is it (n_regressors, T)? Pass confounds.T." if C.shape[-1] == T else ""
        raise ValueError(f"confounds have {C.shape[0]} rows but the data have {T} timepoints; "
                         f"confounds are (T, n_regressors).{hint}")
    if not np.isfinite(C).all():
        raise ValueError("confounds contain NaN. fMRIPrep leaves the first row of derivatives "
                         "and framewise displacement empty: fill it with confounds.fillna(0).")
    return C


def regress_out(data, confounds, edges=None, intercept: bool = True,
                keep_mean: bool = False) -> np.ndarray:
    """``(n_features, T)`` data minus what ordinary least squares fits from ``(T, k)``
    confounds, within each run. ``intercept`` adds a constant per run; ``keep_mean`` adds each
    row's run mean back afterwards (useful for raw BOLD). NaN rows stay NaN."""
    x = features_by_time(np.asarray(data, float))
    C = _design(confounds, x.shape[1])
    ok = valid_rows(x)
    out = np.full_like(x, np.nan)
    for a, b in _edges(edges, x.shape[1]):
        X = C[a:b]
        if intercept:
            X = np.column_stack([np.ones(b - a), X])
        Y = x[ok, a:b].T                                     # (T_run, n_features)
        beta = np.linalg.lstsq(X, Y, rcond=None)[0]
        res = Y - X @ beta
        if keep_mean:
            res += Y.mean(axis=0)
        out[ok, a:b] = res.T
    return out


def variance_explained(data, confounds, edges=None) -> np.ndarray:
    """``(n_features,)`` share of each row's variance (around its run means) that the confounds
    fit, as in ``regress_out``. NaN rows give NaN."""
    x = features_by_time(np.asarray(data, float))
    res = regress_out(x, confounds, edges)
    centred = regress_out(x, np.zeros((x.shape[1], 0)), edges)  # run means removed only
    with np.errstate(invalid="ignore", divide="ignore"):
        return 1 - (res ** 2).sum(axis=1) / (centred ** 2).sum(axis=1)


def cosine_basis(T: int, tr: float, cutoff_s: float = 128.0, edges=None) -> np.ndarray:
    """``(T, k)`` discrete cosine regressors for every drift slower than ``cutoff_s`` seconds
    (SPM's high-pass), without the constant. With ``edges`` each run gets its own columns, zero
    outside the run."""
    cols = []
    for a, b in _edges(edges, T):
        n = b - a
        k = int(np.floor(2 * n * tr / cutoff_s))
        t = np.arange(n)
        block = np.zeros((T, k))
        for j in range(1, k + 1):
            block[a:b, j - 1] = np.sqrt(2 / n) * np.cos(np.pi * (2 * t + 1) * j / (2 * n))
        cols.append(block)
    return np.concatenate(cols, axis=1) if cols else np.zeros((T, 0))


def polynomial_basis(T: int, order: int = 1, edges=None) -> np.ndarray:
    """``(T, order)`` Legendre polynomials of degree 1..``order`` over each run (linear,
    quadratic, ...), without the constant; zero outside the run when given ``edges``."""
    cols = []
    for a, b in _edges(edges, T):
        x = np.linspace(-1, 1, b - a)
        block = np.zeros((T, order))
        for d in range(1, order + 1):
            block[a:b, d - 1] = np.polynomial.legendre.Legendre.basis(d)(x)
        cols.append(block)
    return np.concatenate(cols, axis=1)


def detrend(data, edges=None, order: int = 1) -> np.ndarray:
    """``(n_features, T)`` with polynomial trends up to ``order`` removed within each run; the
    mean is kept."""
    x = features_by_time(np.asarray(data, float))
    return regress_out(x, polynomial_basis(x.shape[1], order, edges), edges, keep_mean=True)


def highpass(data, tr: float, cutoff_s: float = 128.0, edges=None) -> np.ndarray:
    """``(n_features, T)`` with drifts slower than ``cutoff_s`` seconds regressed out within each
    run (cosine basis, as SPM and fMRIPrep do); the mean is kept."""
    x = features_by_time(np.asarray(data, float))
    return regress_out(x, cosine_basis(x.shape[1], tr, cutoff_s, edges), edges, keep_mean=True)


def bandpass(data, tr: float, low: float | None = 0.01, high: float | None = 0.1, edges=None,
             order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth filter of every row within each run, keeping ``low``..``high`` Hz.
    ``low=None`` gives a low-pass, ``high=None`` a high-pass. NaN rows stay NaN."""
    from scipy.signal import butter, sosfiltfilt
    x = features_by_time(np.asarray(data, float))
    if low and high:
        sos = butter(order, [low, high], btype="bandpass", fs=1 / tr, output="sos")
    elif low:
        sos = butter(order, low, btype="highpass", fs=1 / tr, output="sos")
    elif high:
        sos = butter(order, high, btype="lowpass", fs=1 / tr, output="sos")
    else:
        return x.copy()
    ok = valid_rows(x)
    out = np.full_like(x, np.nan)
    for a, b in _edges(edges, x.shape[1]):
        out[ok, a:b] = sosfiltfilt(sos, x[ok, a:b], axis=-1)
    return out


def expand(confounds: pd.DataFrame, derivatives: bool = True, squares: bool = True) -> pd.DataFrame:
    """Add backward differences (``_derivative1``, first row 0) and squares (``_power2``) of
    every column, as in the 24-parameter motion model when given the six motion columns."""
    out = [confounds]
    if derivatives:
        d = confounds.diff().fillna(0)
        d.columns = [f"{c}_derivative1" for c in confounds.columns]
        out.append(d)
    base = pd.concat(out, axis=1)
    if squares:
        sq = base ** 2
        sq.columns = [f"{c}_power2" for c in base.columns]
        base = pd.concat([base, sq], axis=1)
    return base


MOTION = ["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z"]


def scrub_mask(fd, threshold: float = 0.5, before: int = 1, after: int = 2) -> np.ndarray:
    """``(T,)`` boolean, True for timepoints to keep: frames whose framewise displacement exceeds
    ``threshold`` mm are dropped with ``before`` frames before and ``after`` frames after them
    (Power et al., 2014). NaN in ``fd`` counts as 0."""
    bad = np.nan_to_num(np.asarray(fd, float)) > threshold
    out = bad.copy()
    for s in range(1, before + 1):
        out[:-s] |= bad[s:]
    for s in range(1, after + 1):
        out[s:] |= bad[:-s]
    return ~out
