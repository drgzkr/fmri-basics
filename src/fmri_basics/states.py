"""Neural states from boundaries: labels per timepoint, state edges and mean state patterns.

A segmentation is given as ``bounds``, a ``(T,)`` vector that is non-zero at the first timepoint
of every new state, as GSBS returns it (``GSBS.bounds`` or ``GSBS.get_bounds(k)``; its values
record the order in which the boundaries were found, which these functions ignore). A list of
boundary timepoints works too. Data are features by time, ``(n_features, T)``.

``fit_gsbs`` fits GSBS (``fast_GSBS`` from the ``statesegmentation`` package) within every run,
with the checks that a fit needs; ``gsbs_patterns`` and ``expand`` turn a fitted object's state
patterns into this package's features-by-time arrays.
"""
from __future__ import annotations

import numpy as np

from ._check import features_by_time


def as_vector(bounds, T: int | None = None) -> np.ndarray:
    """Boundaries as a boolean ``(T,)`` vector. ``bounds`` is either a ``(T,)`` vector, non-zero
    at a boundary (when ``T`` is not given, or matches its length), or a list of boundary
    timepoints (then ``T`` is needed). A boundary at timepoint 0 is ignored."""
    b = np.asarray(bounds)
    if b.ndim != 1:
        raise ValueError(f"bounds should be a (T,) vector or a list of timepoints, got shape {b.shape}.")
    if T is None or len(b) == T:
        out = b > 0
    else:
        out = np.zeros(T, bool)
        out[b.astype(int)] = True
    out[0] = False
    return out


def labels(bounds, T: int | None = None) -> np.ndarray:
    """State number of every timepoint, ``(T,)``, counting from 1."""
    return np.cumsum(as_vector(bounds, T)) + 1


def edges(bounds, T: int | None = None) -> np.ndarray:
    """``(n_states, 2)`` array of ``[start, stop)`` per state, like run edges."""
    b = as_vector(bounds, T)
    starts = np.flatnonzero(np.r_[True, b[1:]])
    return np.column_stack([starts, np.r_[starts[1:], len(b)]])


def patterns(data, bounds) -> np.ndarray:
    """Mean pattern of every state, ``(n_features, n_states)``. NaN rows stay NaN."""
    x = features_by_time(np.asarray(data, float))
    e = edges(bounds, x.shape[1])
    return np.column_stack([x[:, a:b].mean(axis=1) for a, b in e])


def strengths(data, bounds) -> np.ndarray:
    """Boundary strength, ``(T,)``: 1 minus the correlation between the mean patterns of the
    states before and after each boundary (0 where there is none), as GSBS defines it.
    NaN rows are left out of the correlation."""
    x = features_by_time(np.asarray(data, float))
    x = x[~np.isnan(x).any(axis=1)]
    p = patterns(x, bounds)
    out = np.zeros(x.shape[1])
    starts = edges(bounds, x.shape[1])[1:, 0]
    for i, t in enumerate(starts):
        out[t] = 1 - np.corrcoef(p[:, i], p[:, i + 1])[0, 1]
    return out


def expand(patterns, bounds) -> np.ndarray:
    """Every timepoint replaced by its state's pattern: ``(n_features, n_states)`` patterns and a
    ``(T,)`` boundary vector -> ``(n_features, T)``. This is what a segmentation keeps of the data."""
    p = np.asarray(patterns, float)
    lab = labels(bounds)
    if lab.max() != p.shape[1]:
        raise ValueError(f"{p.shape[1]} state patterns for {lab.max()} states; patterns are "
                         "(n_features, n_states), as gsbs_patterns returns them.")
    return p[:, lab - 1]


def at_limit(gsbs, margin: float = 0.9) -> bool:
    """True when a fitted GSBS chose a number of states close to ``kmax`` (at least ``margin``
    times it). The search never tries more than ``kmax`` states (``kmax + 1`` with statewise
    detection), so a best fit at the limit may only be the best of those tried; fit again with a
    larger ``kmax``."""
    return gsbs.nstates >= margin * gsbs.kmax


def fit_gsbs(data, kmax=None, edges=None, warn: bool = True, **kwargs) -> list:
    """GSBS within every run of ``(n_features, T)`` data: a list of fitted ``fast_GSBS`` objects,
    one per run (one item for a single run).

    Rows with NaN anywhere are left out, since GSBS cannot use them, and every object gets
    ``rows``, the boolean index of the rows it was fitted on, which ``gsbs_patterns`` uses to put
    the patterns back in place. ``kmax`` is an int or a function of the run length (default half
    the run, as the authors of GSBS suggest). Other keyword arguments go to ``fast_GSBS``
    (``statewise_detection``, ``finetune``, ``dmin``, ``y``, ...). With ``warn``, a fit that is at
    its limit (``at_limit``) raises a warning."""
    import warnings
    from statesegmentation import fast_GSBS
    from .runs import check_edges, single_run
    x = features_by_time(np.asarray(data, float))
    rows = np.isfinite(x).all(axis=1)
    edges = check_edges(single_run(x.shape[1]) if edges is None else edges, x.shape[1], x.shape)
    fits = []
    for i, (a, b) in enumerate(edges):
        n = b - a
        k = n // 2 if kmax is None else (kmax(n) if callable(kmax) else int(kmax))
        g = fast_GSBS(kmax=k, x=x[rows, a:b].T, **kwargs)
        g.fit(showProgressBar=False)
        g.rows = rows
        if warn and at_limit(g):
            warnings.warn(f"run {i}: GSBS chose {g.nstates} states with kmax = {k}; "
                          "fit again with a larger kmax.", stacklevel=2)
        fits.append(g)
    return fits


def gsbs_patterns(gsbs, k: int | None = None, n_features: int | None = None) -> np.ndarray:
    """State patterns of a fitted GSBS as ``(n_features, n_states)``, the transpose of
    ``gsbs.get_state_patterns(k)``, with the rows left out of the fit (``gsbs.rows``, set by
    ``fit_gsbs``) put back as NaN. ``k`` picks another number of states than the best."""
    p = np.asarray(gsbs.get_state_patterns(k), float).T
    rows = getattr(gsbs, "rows", None)
    if rows is None:
        return p
    out = np.full((len(rows) if n_features is None else n_features, p.shape[1]), np.nan)
    out[np.asarray(rows)] = p
    return out
