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

from ._check import transposed_hint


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


def check_edges(edges, T: int, data_shape=None) -> np.ndarray:
    """``edges`` as an ``(n_runs, 2)`` int array, after checking that the runs tile ``0..T`` in
    order. ``data_shape`` only improves the error message."""
    edges = np.asarray(edges, int).reshape(-1, 2)
    if edges[0, 0] != 0 or edges[-1, 1] != T or (edges[1:, 0] != edges[:-1, 1]).any() \
            or (edges[:, 1] <= edges[:, 0]).any():
        hint = transposed_hint(data_shape, int(edges[-1, 1])) if data_shape is not None else ""
        raise ValueError(f"Run edges {edges.tolist()} do not tile 0..{T} in order.{hint}")
    return edges


def concat(runs) -> tuple[np.ndarray, np.ndarray]:
    """Per-run ``(n_features, T_run)`` arrays -> ``(data (n_features, T_total), edges)``.
    NaN rows stay NaN."""
    runs = [np.asarray(r) for r in runs]
    if len({r.shape[:-1] for r in runs}) != 1:
        raise ValueError(f"All runs need the same number of features (rows); got shapes "
                         f"{[r.shape for r in runs]}. Arrays here are (n_features, T): if the "
                         "rows are timepoints, pass each run as run.T.")
    return np.concatenate(runs, axis=-1), edges_from_lengths([r.shape[-1] for r in runs])


def split(data, edges) -> list[np.ndarray]:
    """Concatenated ``(n_features, T_total)`` data -> list of per-run ``(n_features, T_run)``
    views (no copies)."""
    data = np.asarray(data)
    edges = check_edges(edges, data.shape[-1], data.shape)
    return [data[..., a:b] for a, b in edges]


def run_index(edges) -> np.ndarray:
    """``(T_total,)`` run number (0-based) of every timepoint."""
    edges = np.asarray(edges, int)
    return np.repeat(np.arange(len(edges)), edges[:, 1] - edges[:, 0])


def within_run(t, origin, edges) -> np.ndarray:
    """True where timepoint indices ``t`` fall in the same run as ``origin`` (both broadcast,
    e.g. ``t = origin + lag``); False where ``t`` is in another run or outside the data. Use it
    to drop lagged or shifted samples that would cross a run boundary."""
    edges = np.asarray(edges, int)
    t, origin = np.broadcast_arrays(np.asarray(t), np.asarray(origin))
    idx = run_index(edges)
    inside = (t >= 0) & (t < edges[-1, 1])
    out = np.zeros(t.shape, bool)
    out[inside] = idx[t[inside]] == idx[origin[inside]]
    return out


def zscore(data, edges=None, ddof: int = 0) -> np.ndarray:
    """``(n_features, T)`` -> the same, each row z-scored over time; with ``edges``, separately
    within each run.

    ``ddof=0`` divides by the population SD, as ``scipy.stats.zscore`` does. Rows that are NaN
    anywhere, or constant within a run, come back NaN for that run: there is nothing to scale.
    How and when to z-score is a choice with consequences of its own (per run or across runs,
    before or after averaging voxels); the timeseries notebook sets the options side by side.
    """
    x = np.asarray(data, float)
    if edges is None:
        edges = single_run(x.shape[-1])
    out = np.empty_like(x)
    for a, b in check_edges(edges, x.shape[-1], x.shape):
        seg = x[..., a:b]
        sd = seg.std(axis=-1, ddof=ddof, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            z = (seg - seg.mean(axis=-1, keepdims=True)) / sd
        out[..., a:b] = np.where(sd > 0, z, np.nan)
    return out


def valid_rows(data) -> np.ndarray:
    """``(n_features, T)`` -> ``(n_features,)`` boolean, True for rows that are finite at every
    timepoint (the rows to keep for a correlation matrix)."""
    return np.isfinite(np.asarray(data)).all(axis=-1)


def select(data, edges, keep) -> tuple[np.ndarray, np.ndarray]:
    """Keep the timepoints where ``keep`` is True: ``(n_features, T)`` -> ``(data[:, keep],
    new edges)``. Runs left with no timepoints disappear from the edges. Use it after
    ``clean.scrub_mask``, and filter before selecting, never after."""
    data = np.asarray(data)
    keep = np.asarray(keep, bool)
    edges = check_edges(edges, data.shape[-1], data.shape)
    lengths = [int(keep[a:b].sum()) for a, b in edges]
    lengths = [n for n in lengths if n > 0]
    return data[..., keep], edges_from_lengths(lengths)
