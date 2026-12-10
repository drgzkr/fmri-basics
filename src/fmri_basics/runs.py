"""Runs: moving between one concatenated array and a list of per-run arrays.

Every array in this package is features by time, ``(n_features, T)``: rows are voxels, parcels
or networks, columns are timepoints. A recording made of several runs is kept in one of two
equivalent forms, and the functions here convert between them:

- concatenated: one ``(n_features, T_total)`` array plus ``edges``, an ``(n_runs, 2)`` integer
  array of ``[start, stop)`` column ranges, one row per run;
- per run: a list of ``(n_features, T_run)`` arrays.

Anything that shifts, shuffles or filters along time takes ``edges`` so that it never mixes
timepoints from different runs.

NaN policy: a row that is NaN means "no data for this feature" (an empty parcel, a voxel outside
the brain). Functions keep such rows NaN rather than dropping them, so row ``i`` always refers to
the same feature.
"""
from __future__ import annotations

import numpy as np


def edges_from_lengths(lengths) -> np.ndarray:
    """``(n_runs, 2)`` array of ``[start, stop)`` for runs of the given lengths, in order."""
    lengths = np.asarray(lengths, int)
    if (lengths <= 0).any():
        raise ValueError("Every run needs at least one timepoint.")
    stops = np.cumsum(lengths)
    return np.stack([stops - lengths, stops], axis=1)


def single_run(T: int) -> np.ndarray:
    """``edges`` for data that is one run of ``T`` timepoints."""
    return edges_from_lengths([T])


def check_edges(edges, T: int) -> np.ndarray:
    """Return ``edges`` as an int array, after checking that the runs tile ``0..T`` in order."""
    edges = np.asarray(edges, int).reshape(-1, 2)
    if edges[0, 0] != 0 or edges[-1, 1] != T or (edges[1:, 0] != edges[:-1, 1]).any() \
            or (edges[:, 1] <= edges[:, 0]).any():
        raise ValueError(f"Run edges {edges.tolist()} do not tile 0..{T} in order.")
    return edges


def concat(runs) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate per-run ``(n_features, T_run)`` arrays: returns ``(data, edges)``."""
    runs = [np.asarray(r) for r in runs]
    if len({r.shape[:-1] for r in runs}) != 1:
        raise ValueError("All runs need the same number of features.")
    return np.concatenate(runs, axis=-1), edges_from_lengths([r.shape[-1] for r in runs])


def split(data, edges) -> list[np.ndarray]:
    """Per-run views of a concatenated ``(..., T)`` array."""
    edges = check_edges(edges, data.shape[-1])
    return [data[..., a:b] for a, b in edges]


def run_index(edges) -> np.ndarray:
    """Run number (0-based) of every timepoint."""
    edges = np.asarray(edges, int)
    return np.repeat(np.arange(len(edges)), edges[:, 1] - edges[:, 0])


def within_run(t, edges) -> np.ndarray:
    """True where timepoint indices ``t`` (any shape) fall inside the data; False elsewhere."""
    t = np.asarray(t)
    return (t >= 0) & (t < np.asarray(edges)[-1, 1])


def zscore(data, edges=None, ddof: int = 0) -> np.ndarray:
    """z-score every row over time; with ``edges``, separately within each run.

    ``ddof=0`` divides by the population SD, as ``scipy.stats.zscore`` does. Rows that are NaN
    anywhere, or constant within a run, come back NaN for that run: there is nothing to scale.
    How and when to z-score is a choice with consequences of its own (per run or across runs,
    before or after averaging voxels); the timeseries notebook sets the options side by side.
    """
    x = np.asarray(data, float)
    if edges is None:
        edges = single_run(x.shape[-1])
    out = np.empty_like(x)
    for a, b in check_edges(edges, x.shape[-1]):
        seg = x[..., a:b]
        sd = seg.std(axis=-1, ddof=ddof, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            z = (seg - seg.mean(axis=-1, keepdims=True)) / sd
        out[..., a:b] = np.where(sd > 0, z, np.nan)
    return out


def valid_rows(data) -> np.ndarray:
    """True for rows with finite values at every timepoint."""
    return np.isfinite(np.asarray(data)).all(axis=-1)
