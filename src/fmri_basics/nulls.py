"""Nulls: copies of the data, or of a segmentation, in which one thing has been destroyed and the
rest kept.

A null distribution answers "what would this measure look like if the thing I am asking about
were absent, and everything else about the data stayed as it is?". Each function here destroys
one thing and keeps a stated list of others, so the choice between them is a choice about which
part of the data the question is about. The docstrings say what each keeps and what it destroys;
the *Nulls* tutorial sets them side by side on the same data.

Two families:

- nulls of time series, ``(n_features, T)`` or ``(T,)``: ``circular_shift``,
  ``phase_randomise`` and, for comparison, ``shuffle_timepoints``;
- nulls of boundaries, a ``(T,)`` vector that is non-zero at the first timepoint of every state
  (as GSBS returns it) or a list of boundary timepoints: ``shift_bounds``, ``shuffle_states``
  and, for comparison, ``random_bounds``. They return a boolean ``(T,)`` vector.

Everything works within runs (``edges``, see ``runs``), so no null moves a timepoint or a
boundary into another run, and the first timepoint of a run is never made a boundary. Every
function takes ``rng``, a ``numpy.random.Generator`` or a seed.
"""
from __future__ import annotations

import numpy as np

from .runs import check_edges, single_run
from .states import as_vector


def _rng(rng):
    return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)


def _edges(edges, T):
    return check_edges(single_run(T) if edges is None else edges, T)


# --------------------------------------------------------------------------------------------------
# Time series
# --------------------------------------------------------------------------------------------------
def circular_shift(data, edges=None, rng=None, min_shift: float = 0.1) -> np.ndarray:
    """Every run rolled along time by its own random offset, the same offset for every row.

    Keeps: each row's values, its autocorrelation and spectrum (apart from one seam per run, where
    the end of the run now meets its start), the correlations between rows, and which run every
    timepoint belongs to. Destroys: the alignment in time between these data and anything they
    are compared with (a stimulus annotation, another region, another person).

    ``min_shift`` is the smallest offset as a fraction of the run (default 10%), so that a copy is
    never nearly the original; offsets are drawn uniformly between it and the run length minus
    it. Shifting the other series instead gives the same null for a correlation."""
    x = np.asarray(data, float)
    rng = _rng(rng)
    out = np.empty_like(x)
    for a, b in _edges(edges, x.shape[-1]):
        n = b - a
        lo = max(1, int(round(min_shift * n)))
        k = int(rng.integers(lo, n - lo + 1)) if n - lo >= lo else 0
        out[..., a:b] = np.roll(x[..., a:b], k, axis=-1)
    return out


def phase_randomise(data, edges=None, rng=None, shared: bool = True) -> np.ndarray:
    """Phase-randomised null: within every run, each row keeps its amplitude spectrum and gets new
    random Fourier phases.

    Keeps: each row's mean, variance, autocorrelation and spectrum, exactly and with no seam.
    With ``shared=True`` (the default) every row gets the same random phases (Prichard & Theiler,
    1994), which also keeps the correlations and lagged correlations between rows. Destroys: any
    structure that is not captured by those, such as changes over time in how the rows relate to
    each other (states, boundaries, bursts) and the alignment with anything outside the data. The
    values become closer to Gaussian.

    ``shared=False`` draws phases for every row separately, which destroys the correlations
    between rows as well: a much easier null to beat, and only the right one when those
    correlations are themselves the question. NaN rows stay NaN."""
    x = np.asarray(data, float)
    one = x.ndim == 1
    x2 = x[None] if one else x.reshape(-1, x.shape[-1])
    rng = _rng(rng)
    out = np.full_like(x2, np.nan)
    ok = np.isfinite(x2).all(axis=1)
    for a, b in _edges(edges, x2.shape[-1]):
        n = b - a
        F = np.fft.rfft(x2[ok, a:b], axis=1)
        ph = rng.uniform(0, 2 * np.pi, (1 if shared else int(ok.sum()), F.shape[1]))
        ph[:, 0] = 0                       # keep the mean
        if n % 2 == 0:
            ph[:, -1] = 0                  # the Nyquist term has to stay real
        out[ok, a:b] = np.fft.irfft(F * np.exp(1j * ph), n=n, axis=1)
    return out[0] if one else out.reshape(x.shape)


def shuffle_timepoints(data, edges=None, rng=None) -> np.ndarray:
    """The timepoints of every run put in a random order, the same order for every row.

    Keeps: each row's values and the correlations between rows at the same timepoint. Destroys:
    the order in time, including the autocorrelation. This is the right null only for
    observations that are exchangeable, such as trials in random order; for fMRI time series,
    in which every volume resembles its neighbours, it gives a null that is too narrow, and
    results that look stronger than they are. It is here to show that."""
    x = np.asarray(data, float)
    rng = _rng(rng)
    out = np.empty_like(x)
    for a, b in _edges(edges, x.shape[-1]):
        out[..., a:b] = x[..., a + rng.permutation(b - a)]
    return out


# --------------------------------------------------------------------------------------------------
# Boundaries
# --------------------------------------------------------------------------------------------------
def _per_run(bounds, T, edges):
    if T is None and edges is not None and np.asarray(bounds).dtype.kind in "iu" \
            and len(bounds) != np.asarray(edges)[-1][-1]:
        T = int(np.asarray(edges)[-1][-1])          # a list of timepoints: T from the edges
    b = as_vector(bounds, T)
    e = _edges(edges, len(b))
    b[e[:, 0]] = False
    return b, e


def shift_bounds(bounds, T: int | None = None, edges=None, rng=None) -> np.ndarray:
    """The boundaries of every run moved together by one random offset, wrapping around the end of
    the run.

    Keeps: the number of boundaries in each run and the durations of the states between them, in
    their order, so any rhythm or clustering of the boundaries survives. The two states at the
    ends of the run are joined into one where the run wraps, and the state the wrap falls in is
    split in two. Destroys: the timing of the boundaries relative to anything else. A run of
    ``n`` timepoints has fewer than ``n`` distinct shifts, which limits the null in short runs.
    Offsets that would put a boundary on the first timepoint of the run are not drawn."""
    b, e = _per_run(bounds, T, edges)
    rng = _rng(rng)
    out = np.zeros_like(b)
    for a, z in e:
        t = np.flatnonzero(b[a:z])
        n = z - a
        if t.size == 0:
            continue
        allowed = np.setdiff1d(np.arange(1, n), (n - t) % n)
        k = int(rng.choice(allowed)) if allowed.size else 0
        out[a + (t + k) % n] = True
    return out


def shuffle_states(bounds, T: int | None = None, edges=None, rng=None,
                   fix_first: bool = False, fix_last: bool = False) -> np.ndarray:
    """The states of every run put in a random order, each keeping its duration, and the
    boundaries placed where the reordered states meet.

    Keeps: the number of boundaries in each run and the set of state durations, so the
    boundaries are never closer together, or further apart, than states really are. Destroys:
    the timing of the boundaries relative to anything else, and the order of the durations (a
    run whose states lengthen over time loses that).

    ``fix_first`` and ``fix_last`` keep the first or last state of every run where it is, which
    suits runs whose opening or closing stretch is special (a title sequence, a fade to black).
    With ``fix_last=True`` this is the shuffle of the intervals before the last boundary, in which
    the last boundary never moves."""
    b, e = _per_run(bounds, T, edges)
    rng = _rng(rng)
    out = np.zeros_like(b)
    for a, z in e:
        cuts = np.r_[0, np.flatnonzero(b[a:z]), z - a]
        d = np.diff(cuts)
        lo, hi = int(fix_first), len(d) - int(fix_last)
        if hi - lo > 1:
            d = np.r_[d[:lo], rng.permutation(d[lo:hi]), d[hi:]]
        out[a + np.cumsum(d)[:-1]] = True
    return out


def random_bounds(bounds, T: int | None = None, edges=None, rng=None) -> np.ndarray:
    """The same number of boundaries in every run, at timepoints drawn uniformly at random.

    Keeps: the number of boundaries in each run, and nothing else. Destroys: their timing and
    the durations of the states, so two boundaries can fall on neighbouring timepoints, which a
    segmentation into states rarely produces. It is here to show what ignoring the durations
    does to a null."""
    b, e = _per_run(bounds, T, edges)
    rng = _rng(rng)
    out = np.zeros_like(b)
    for a, z in e:
        k = int(b[a:z].sum())
        if k:
            out[a + 1 + rng.choice(z - a - 1, size=k, replace=False)] = True
    return out


# --------------------------------------------------------------------------------------------------
# Distributions
# --------------------------------------------------------------------------------------------------
def distribution(statistic, make_null, n: int = 1000, seed=0) -> np.ndarray:
    """``statistic`` computed on ``n`` nulls: ``(n,)``, or ``(n, ...)`` when the statistic returns
    an array (one value per region, say). ``make_null(rng)`` returns one null copy, made with
    the generator it is given, so the whole distribution is reproducible from ``seed``."""
    rng = _rng(seed)
    return np.array([statistic(make_null(rng)) for _ in range(n)])
