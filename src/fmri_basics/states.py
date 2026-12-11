"""Neural states: GSBS fitted within runs, and states from boundaries that GSBS did not find.

``fit_gsbs`` fits GSBS (``fast_GSBS`` from the ``statesegmentation`` package) once per run and
returns the package's own objects. Use their attributes for everything a fit gives
(``states``, ``deltas``, ``bounds``, ``state_patterns``, ``strengths``, ``tdists`` and the
``get_`` methods for other numbers of states); nothing here replaces them.

The other functions work on any segmentation given as ``bounds``, a ``(T,)`` vector that is
non-zero at the first timepoint of every new state (as GSBS returns it) or a list of boundary
timepoints: annotated event boundaries, null boundaries from ``nulls``, or boundaries applied to
other data than they were found in. Data are features by time, ``(n_features, T)``.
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


def fit_gsbs(data, kmax=None, edges=None, warn: bool = True, **kwargs) -> list:
    """GSBS within every run of ``(n_features, T)`` data: a list of fitted ``fast_GSBS`` objects,
    one per run (one item for a single run), to be used through their own attributes.

    It solves what a plain loop over runs leaves to be remembered each time:

    - every run is fitted on its own, so no state spans the gap between two runs;
    - rows with NaN anywhere in ``data`` are left out of every run (GSBS cannot use them), so all
      runs are fitted on the same rows and their state patterns line up; each object gets
      ``rows``, the boolean index of those rows, so that ``state_patterns.T`` can be put back
      into the full ``(n_features, n_states)`` with NaN for the rest;
    - ``kmax`` is an int or a function of the run length (default half the run, as the authors of
      GSBS suggest), since runs differ in length;
    - with ``warn``, a fit that chose at least 90% of ``kmax`` states raises a warning, since the
      best number of states may then lie beyond what was tried;
    - the data stay features by time, like everything else here, and are transposed for GSBS.

    Other keyword arguments go to ``fast_GSBS`` (``statewise_detection``, ``finetune``, ``dmin``,
    ``y``, ...)."""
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
        if warn and g.nstates >= 0.9 * g.kmax:
            warnings.warn(f"run {i}: GSBS chose {g.nstates} states with kmax = {k}; "
                          "fit again with a larger kmax.", stacklevel=2)
        fits.append(g)
    return fits
