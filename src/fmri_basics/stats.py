"""From a null distribution to a p-value, and from many p-values to a decision.

- ``p_value``: a permutation p-value with the +1, one- or two-sided, for one value or one per
  region;
- ``bonferroni``, ``holm`` and ``fdr_bh``: adjusted p-values over a family of tests;
- ``max_statistic``: family-wise error control across regions from the maximum over regions of
  every null draw, which keeps the dependence between regions;
- ``circular_xcorr`` and ``shift_test``: the correlation at every circular shift through the FFT,
  which gives the observed value, the lag profile and an exact circular-shift null in one pass;
- ``block_bootstrap``: a distribution of a statistic from timepoints resampled in blocks, for
  confidence intervals on time series.

Null distributions are arrays with draws along the first axis, ``(n_draws,)`` or ``(n_draws,
n_regions)``, as ``nulls.distribution`` returns them. NaN (an untested region, a draw that gave
no value) is never counted: a NaN observed value gives a NaN p-value, NaN draws are left out of
that region's count, and the corrections leave NaN p-values out of the family.
"""
from __future__ import annotations

import numpy as np

from .runs import check_edges, single_run

_TAILS = ("greater", "less", "two-sided", "abs")


def _rng(rng):
    return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)


# --------------------------------------------------------------------------------------------------
# p-values
# --------------------------------------------------------------------------------------------------
def p_value(observed, null, tail: str = "greater") -> np.ndarray:
    """Permutation p-value: ``(1 + draws at least as extreme as observed) / (1 + draws)``.

    The +1 counts the observed value as one more draw from the null, which it is if the null is
    true (Phipson & Smyth, 2010), so p is never 0 and its smallest value is ``1 / (n + 1)``.
    ``null`` is ``(n_draws,)`` or ``(n_draws, ...)`` with ``observed`` shaped like one draw.

    ``tail``: ``'greater'`` (is the observed value larger than chance?), ``'less'``, or for a
    two-sided test ``'two-sided'``, twice the smaller of the two one-sided p-values (capped at
    1), which makes no assumption about the shape of the null, or ``'abs'``, which compares
    absolute values and suits a null centred on zero, such as a correlation under a circular
    shift. NaN observed values give NaN; NaN draws are left out."""
    if tail not in _TAILS:
        raise ValueError(f"tail must be one of {_TAILS}, not {tail!r}")
    obs = np.asarray(observed, float)
    null = np.asarray(null, float)
    valid = np.isfinite(null)
    n = valid.sum(axis=0)
    with np.errstate(invalid="ignore"):
        def count(hit):
            return (1 + np.sum(hit & valid, axis=0)) / (1 + n)
        if tail == "greater":
            p = count(null >= obs)
        elif tail == "less":
            p = count(null <= obs)
        elif tail == "abs":
            p = count(np.abs(null) >= np.abs(obs))
        else:
            p = np.minimum(1, 2 * np.minimum(count(null >= obs), count(null <= obs)))
    return np.where(np.isfinite(obs), p, np.nan)


def _family(p):
    p = np.asarray(p, float)
    return p, np.isfinite(p)


def bonferroni(p) -> np.ndarray:
    """Bonferroni-adjusted p-values: each multiplied by the number of tests (NaN not counted),
    capped at 1. Controls the family-wise error rate whatever the dependence between tests."""
    p, ok = _family(p)
    return np.where(ok, np.minimum(1, p * ok.sum()), np.nan)


def holm(p) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (Holm, 1979). Controls the family-wise error rate as
    Bonferroni does, under any dependence, and rejects at least as much. NaN stays NaN and is not
    counted."""
    p, ok = _family(p)
    out = np.full_like(p, np.nan)
    pv = p[ok]
    m = pv.size
    if m:
        o = np.argsort(pv)
        adj = np.maximum.accumulate(pv[o] * (m - np.arange(m)))
        tmp = np.empty(m)
        tmp[o] = np.minimum(adj, 1)
        out[ok] = tmp
    return out


def fdr_bh(p) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values; Benjamini & Hochberg, 1995). Rejecting
    every test with q at or below a level controls the expected share of false discoveries among
    the rejections at that level, for independent or positively dependent tests. NaN stays NaN
    and is not counted."""
    p, ok = _family(p)
    out = np.full_like(p, np.nan)
    pv = p[ok]
    m = pv.size
    if m:
        o = np.argsort(pv)
        q = pv[o] * m / np.arange(1, m + 1)
        q = np.minimum.accumulate(q[::-1])[::-1]
        tmp = np.empty(m)
        tmp[o] = np.minimum(q, 1)
        out[ok] = tmp
    return out


def max_statistic(observed, null, tail: str = "greater", alpha: float = 0.05):
    """Family-wise error control from the maximum statistic (Nichols & Holmes, 2002):
    ``(p_fwe, threshold)``.

    ``null`` is ``(n_draws, n_regions)``, and every draw has to come from one null copy of the
    whole data (the same shift, the same phases) for every region, so that the null keeps the
    dependence between regions. Each region is compared with the largest value over all regions
    in every draw, and ``threshold`` is the ``1 - alpha`` quantile of those maxima, the value a
    region needs to pass. ``tail`` is ``'greater'``, ``'less'`` or ``'abs'`` (compare absolute
    values). NaN regions are left out of the maxima and get NaN."""
    if tail not in ("greater", "less", "abs"):
        raise ValueError("tail must be 'greater', 'less' or 'abs' for the maximum statistic")
    sign = {"greater": lambda x: x, "less": lambda x: -x, "abs": np.abs}[tail]
    obs = sign(np.asarray(observed, float))
    null = sign(np.asarray(null, float))
    with np.errstate(invalid="ignore"):
        mx = np.nanmax(np.where(np.isfinite(obs)[None], null, np.nan), axis=1)
    mx = mx[np.isfinite(mx)]
    p = (1 + (mx[:, None] >= obs[None]).sum(axis=0)) / (1 + mx.size)
    threshold = np.quantile(mx, 1 - alpha)
    if tail == "less":
        threshold = -threshold
    return np.where(np.isfinite(obs), p, np.nan), float(threshold)


# --------------------------------------------------------------------------------------------------
# Correlation at every circular shift
# --------------------------------------------------------------------------------------------------
def _standardise(x):
    x = np.asarray(x, float)
    x = x - x.mean(axis=-1, keepdims=True)
    sd = np.sqrt((x ** 2).sum(axis=-1, keepdims=True))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sd > 0, x / sd, np.nan)


def circular_xcorr(a, b) -> np.ndarray:
    """The correlation of ``a`` with ``b`` at every circular shift of ``b``: ``out[..., s]`` is
    ``corr(a, np.roll(b, s))``, for ``s`` from 0 to ``T - 1``.

    ``np.roll(b, s)`` delays ``b`` by ``s`` timepoints, so a peak at a small positive ``s`` means
    that ``a`` follows ``b`` (``b`` leads), and shifts near ``T`` are negative lags. ``a`` is
    ``(T,)`` or ``(n_features, T)``, ``b`` is ``(T,)`` or shaped like ``a``. Two FFTs give all
    ``T`` correlations at once, which is the observed value (``s = 0``), the lag profile (``s``
    near 0 or ``T``) and the circular-shift null (everything else). One run only: for several
    runs use ``shift_test``. Rows that are constant or contain NaN give NaN."""
    A, B = _standardise(a), _standardise(b)
    T = A.shape[-1]
    return np.fft.irfft(np.fft.rfft(A, axis=-1) * np.conj(np.fft.rfft(B, axis=-1)), n=T, axis=-1)


def shift_test(a, b, edges=None, n: int = 1000, seed=0, min_shift: float = 0.1):
    """The correlation of every row of ``a`` with ``b``, and its circular-shift null:
    ``(observed, null)``, ``(n_features,)`` and ``(n, n_features)``.

    Within every run the correlation is computed at every shift with ``circular_xcorr``. The
    observed value is the mean over runs of the unshifted correlation, weighted by run length,
    which is the correlation over the whole data once every run of both is z-scored. A null draw
    picks one shift per run, between ``min_shift`` and ``1 - min_shift`` of the run as in
    ``nulls.circular_shift``, the same for every row, and averages the correlations at those
    shifts in the same way. The draws are therefore exact circular shifts, and because a draw
    shifts every row together the null keeps the dependence between rows that ``max_statistic``
    needs."""
    a = np.asarray(a, float)
    one = a.ndim == 1
    a2 = a[None] if one else a
    b = np.asarray(b, float)
    T = a2.shape[-1]
    e = check_edges(single_run(T) if edges is None else edges, T)
    rng = _rng(seed)
    lengths = (e[:, 1] - e[:, 0]).astype(float)
    w = lengths / lengths.sum()
    observed = np.zeros(a2.shape[0])
    null = np.zeros((n, a2.shape[0]))
    for (start, stop), wr in zip(e, w):
        curve = circular_xcorr(a2[:, start:stop], b[..., start:stop])
        L = stop - start
        lo = max(1, int(round(min_shift * L)))
        shifts = rng.integers(lo, L - lo + 1, size=n) if L - lo >= lo else np.zeros(n, int)
        observed += wr * curve[:, 0]
        null += wr * curve[:, shifts].T
    return (observed[0], null[:, 0]) if one else (observed, null)


# --------------------------------------------------------------------------------------------------
# Bootstrap
# --------------------------------------------------------------------------------------------------
def block_bootstrap(statistic, data, block: int, edges=None, n: int = 1000, seed=0) -> np.ndarray:
    """``statistic`` on ``n`` copies of ``data`` resampled in blocks of timepoints: ``(n,)`` or
    ``(n, ...)``.

    A moving-block bootstrap (Künsch, 1989): within every run, blocks of ``block`` consecutive
    timepoints are drawn with replacement and laid end to end until the run is full, the same
    blocks for every row of ``data`` (``(T,)`` or ``(n_features, T)``; put two series to compare in
    two rows). No block crosses from one run into the next. Keeps: the autocorrelation within
    blocks and the relation between rows. Destroys: dependence over longer distances than a
    block, which is why the block has to be longer than the autocorrelation; ``block=1`` is the
    ordinary bootstrap of timepoints. Percentiles of the result give a confidence interval for
    the statistic over stretches of the same data, assuming the process is stationary."""
    x = np.asarray(data, float)
    T = x.shape[-1]
    e = check_edges(single_run(T) if edges is None else edges, T)
    rng = _rng(seed)
    out = []
    for _ in range(n):
        idx = []
        for start, stop in e:
            L = stop - start
            k = min(block, L)
            starts = rng.integers(0, L - k + 1, size=int(np.ceil(L / k)))
            idx.append(start + (starts[:, None] + np.arange(k)).ravel()[:L])
        out.append(statistic(x[..., np.concatenate(idx)]))
    return np.array(out)
