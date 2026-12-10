"""Quality checks over time: head motion, how much the signal changes from one volume to the
next, temporal SNR and power spectra.

Data are ``(n_features, T)``. Time courses are ``(T,)`` and follow fMRIPrep's convention for
framewise displacement: value ``t`` describes the change from volume ``t - 1`` to volume ``t``,
so the first value of every run is NaN (or 0 for displacement).
"""
from __future__ import annotations

import numpy as np

from ._check import features_by_time
from .runs import check_edges, single_run, valid_rows


def _edges(edges, T):
    return check_edges(single_run(T) if edges is None else edges, T)


def framewise_displacement(motion, radius_mm: float = 50.0, edges=None) -> np.ndarray:
    """``(T,)`` framewise displacement (Power et al., 2012) from ``(T, 6)`` motion parameters,
    translations in mm then rotations in radians (fMRIPrep's order: trans x, y, z, rot x, y, z).
    Rotations become arc lengths on a sphere of ``radius_mm``. 0 at the start of each run."""
    m = np.asarray(motion, float).copy()
    m[:, 3:] *= radius_mm
    fd = np.zeros(len(m))
    fd[1:] = np.abs(np.diff(m, axis=0)).sum(axis=1)
    for a, _ in _edges(edges, len(m)):
        fd[a] = 0
    return fd


def pattern_change(data, edges=None) -> np.ndarray:
    """``(T,)`` 1 minus the correlation between the pattern at ``t - 1`` and at ``t``, over the
    valid rows; NaN at the start of each run. Peaks where the whole pattern changes at once,
    as at event boundaries or with head motion."""
    x = features_by_time(np.asarray(data, float))
    x = x[valid_rows(x)]
    z = x - x.mean(axis=0, keepdims=True)
    z = z / np.linalg.norm(z, axis=0, keepdims=True)
    out = np.full(x.shape[1], np.nan)
    out[1:] = 1 - np.sum(z[:, :-1] * z[:, 1:], axis=0)
    for a, _ in _edges(edges, x.shape[1]):
        out[a] = np.nan
    return out


def dvars(data, edges=None) -> np.ndarray:
    """``(T,)`` root mean square over valid rows of the change from ``t - 1`` to ``t`` (Power
    et al., 2012); NaN at the start of each run. Its units are the data's, so compare it within
    one dataset."""
    x = features_by_time(np.asarray(data, float))
    x = x[valid_rows(x)]
    out = np.full(x.shape[1], np.nan)
    out[1:] = np.sqrt(np.mean(np.diff(x, axis=1) ** 2, axis=0))
    for a, _ in _edges(edges, x.shape[1]):
        out[a] = np.nan
    return out


def tsnr(data) -> np.ndarray:
    """Temporal signal-to-noise ratio, mean over time divided by SD over time, for every row of
    ``(n_features, T)`` data or every voxel of ``(x, y, z, T)`` data. Meaningful for raw BOLD
    only: after z-scoring or confound regression the mean is gone. Constant series give NaN."""
    d = np.asarray(data, float)
    sd = d.std(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sd > 0, d.mean(axis=-1) / sd, np.nan)


def power_spectrum(data, tr: float, edges=None, nperseg: int | None = None):
    """Welch power spectrum of every row, averaged over runs: ``(freqs (n_freqs,), power
    (n_features, n_freqs))``. ``nperseg`` defaults to the shortest run, up to 128 timepoints.
    NaN rows give NaN."""
    from scipy.signal import welch
    x = features_by_time(np.asarray(data, float))
    e = _edges(edges, x.shape[1])
    n = nperseg or int(min(128, (e[:, 1] - e[:, 0]).min()))
    ok = valid_rows(x)
    total = None
    for a, b in e:
        f, p = welch(x[ok, a:b], fs=1 / tr, nperseg=n, axis=-1)
        total = p if total is None else total + p
    power = np.full((x.shape[0], len(f)), np.nan)
    power[ok] = total / len(e)
    return f, power
