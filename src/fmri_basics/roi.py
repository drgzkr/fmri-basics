"""Region data: voxels of one region, region means for the whole brain, and back to volumes.

All functions take the 4-D data as a ``(x, y, z, T)`` array and the atlas as an integer label
volume on the same grid (see ``atlas.to_data_grid``). Voxels without signal (constant, such as all
zero, or not finite) are left out of every region. A region with no voxels left gets a NaN row, so row
``k - 1`` is always parcel ``k``.
"""
from __future__ import annotations

import numpy as np

from ._check import same_grid, volume_4d


def has_signal(data) -> np.ndarray:
    """``(..., T)`` -> ``(...)`` boolean: True where the time series is finite everywhere and
    varies (not constant, which includes all zero)."""
    d = np.asarray(data)
    return np.isfinite(d).all(axis=-1) & (d.max(axis=-1) > d.min(axis=-1))


def roi_voxels(data, labels, roi: int, clean: bool = True) -> np.ndarray:
    """``(n_voxels, T)`` time series of the voxels labelled ``roi``; ``clean`` drops voxels
    without signal (constant or not finite)."""
    data = volume_4d(data)
    mask = same_grid(data, labels) == roi
    if clean:
        mask &= has_signal(data)
    return np.asarray(data)[mask]


def mask_voxels(data, mask, clean: bool = True) -> np.ndarray:
    """``(n_voxels, T)`` time series inside any boolean ``(x, y, z)`` mask (e.g. from a
    probabilistic atlas); ``clean`` drops voxels without signal."""
    data = volume_4d(data)
    mask = same_grid(data, mask, "mask").astype(bool)
    if clean:
        mask = mask & has_signal(data)
    return np.asarray(data)[mask]


def roi_means(data, labels, n_rois: int | None = None) -> np.ndarray:
    """``(x, y, z, T)`` data and ``(x, y, z)`` labels -> ``(n_rois, T)`` mean time series of every
    region, in one pass over the data. Row ``k - 1`` is region ``k``.

    Voxels without signal are left out. Regions with no voxels left are NaN rows; nothing is
    filled in, so downstream code sees the gap. ``n_rois`` defaults to the largest label.
    """
    data = volume_4d(data)
    labels = same_grid(data, labels)
    n_rois = int(labels.max()) if n_rois is None else n_rois
    keep = (labels > 0) & (labels <= n_rois) & has_signal(data)
    lab = labels[keep] - 1
    x = data[keep].astype(np.float64)
    sums = np.zeros((n_rois, x.shape[-1]))
    np.add.at(sums, lab, x)
    counts = np.bincount(lab, minlength=n_rois)[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(counts > 0, sums / counts, np.nan)


def roi_voxel_counts(data, labels, n_rois: int | None = None) -> np.ndarray:
    """``(n_rois,)`` voxels with signal in every region (index 0 = region 1); 0 marks a region
    whose row ``roi_means`` will leave NaN."""
    data = volume_4d(data)
    labels = same_grid(data, labels)
    n_rois = int(labels.max()) if n_rois is None else n_rois
    keep = (labels > 0) & (labels <= n_rois) & has_signal(data)
    return np.bincount(labels[keep] - 1, minlength=n_rois)


def values_to_volume(values, labels, fill=np.nan) -> np.ndarray:
    """``(n_rois,)`` values (index 0 = region 1) painted into the ``(x, y, z)`` label volume.
    A ``(n_rois, T)`` array gives ``(x, y, z, T)``. Voxels outside every region, in a region
    beyond ``n_rois``, or in a NaN region get ``fill``."""
    values = np.asarray(values, float)
    labels = np.asarray(labels)
    table = np.full((values.shape[0] + 1,) + values.shape[1:], fill, float)
    table[1:] = values
    lab = np.where((labels > 0) & (labels <= values.shape[0]), labels, 0)
    return table[lab]


def searchlight_indices(mask, radius_vox: float) -> list[np.ndarray]:
    """For every voxel in ``mask`` (in C order), the indices (into the same order) of the mask
    voxels within ``radius_vox`` voxels of it: the neighbourhoods of a searchlight. Index rows of
    ``nifti.to_2d(data, mask)`` with them."""
    from scipy.spatial import cKDTree
    ijk = np.argwhere(np.asarray(mask, bool))
    tree = cKDTree(ijk)
    return [np.asarray(n) for n in tree.query_ball_point(ijk, r=radius_vox)]
