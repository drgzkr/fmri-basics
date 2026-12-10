"""Neural states from boundaries: labels per timepoint, state edges and mean state patterns.

A segmentation is given as ``bounds``, a ``(T,)`` vector that is non-zero at the first timepoint
of every new state, as GSBS returns it (``GSBS.bounds`` or ``GSBS.get_bounds(k)``; its values
record the order in which the boundaries were found, which these functions ignore). A list of
boundary timepoints works too. Data are features by time, ``(n_features, T)``.

GSBS itself, and the nulls for boundaries, come later in the series; these helpers are what the
segmentation figures in ``plotting`` need.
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
