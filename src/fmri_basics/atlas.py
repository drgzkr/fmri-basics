"""Atlases as integer label volumes plus a table of parcels.

A label volume holds one integer per voxel: 0 outside any parcel, ``k`` inside parcel ``k``
(1-based). Parcel ``k`` is row ``k - 1`` of every parcel-level array in this package, and row
``k - 1`` of the parcel table.

nilearn is used only to download the Schaefer volume. Resampling to the data grid is nearest
neighbour through the two affines, which is all a label image allows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .nifti import Volume

SCHAEFER_ROIS = (100, 200, 300, 400, 500, 600, 700, 800, 900, 1000)


def fetch_schaefer(n_rois: int = 400, networks: int = 7, resolution_mm: int = 2):
    """Schaefer 2018 atlas in MNI152 space: ``(Volume of int labels, parcel table)``. Labels are
    0 outside the cortex and 1..n_rois inside; row ``k - 1`` of the table is parcel ``k``."""
    if n_rois not in SCHAEFER_ROIS or networks not in (7, 17):
        raise ValueError(f"No Schaefer atlas with {n_rois} parcels and {networks} networks.")
    from nilearn import datasets
    from .nifti import load
    res = datasets.fetch_atlas_schaefer_2018(n_rois=n_rois, yeo_networks=networks,
                                             resolution_mm=resolution_mm, verbose=0)
    vol = load(res["maps"], dtype=np.float32)
    vol.data = np.rint(vol.data).astype(np.int32)
    names = [n.decode() if isinstance(n, bytes) else str(n) for n in res["labels"]]
    names = [n for n in names if n.lower() != "background"]
    return vol, schaefer_table(names)


def schaefer_table(names) -> pd.DataFrame:
    """Parcel table from Schaefer names such as ``7Networks_LH_Vis_1`` or
    ``17Networks_RH_DefaultA_PFCm_2``: id (1-based), name, short name, hemisphere, network."""
    parts = [n.split("_") for n in names]
    return pd.DataFrame({
        "id": np.arange(1, len(names) + 1),
        "name": names,
        "short_name": [" ".join(p[1:]) for p in parts],
        "hemi": [p[1][0] for p in parts],
        "network": [p[2] for p in parts],
    })


def resample_labels(labels, source_affine, target_shape, target_affine) -> np.ndarray:
    """Nearest-neighbour resampling of a label volume onto another grid (e.g. the fMRI data's).

    For every target voxel, the source voxel whose centre lies closest in millimetres gives the
    label; target voxels that fall outside the source grid get 0.
    """
    labels = np.asarray(labels)
    ijk = np.indices(tuple(target_shape)[:3]).reshape(3, -1)
    xyz = target_affine[:3, :3] @ ijk + target_affine[:3, 3:4]
    src = np.linalg.inv(source_affine)
    sijk = np.rint(src[:3, :3] @ xyz + src[:3, 3:4]).astype(int)
    inside = ((sijk >= 0) & (sijk < np.array(labels.shape[:3])[:, None])).all(axis=0)
    out = np.zeros(ijk.shape[1], labels.dtype)
    out[inside] = labels[tuple(sijk[:, inside])]
    return out.reshape(tuple(target_shape)[:3])


def to_data_grid(atlas: Volume, data: Volume) -> np.ndarray:
    """The atlas's labels on the grid of ``data`` (a loaded 3-D or 4-D ``Volume``): ``(x, y, z)``
    ints, by nearest neighbour."""
    return resample_labels(atlas.data, atlas.affine, data.shape3d, data.affine)


def network_masks(table: pd.DataFrame, column: str = "network") -> dict[str, np.ndarray]:
    """``{network: (n_parcels,) boolean}`` over the rows of the parcel table, networks in order of
    first appearance. Index parcel-level arrays with them."""
    return {net: (table[column] == net).to_numpy() for net in dict.fromkeys(table[column])}


def parcel_sizes(labels, n_parcels: int) -> np.ndarray:
    """``(n_parcels,)`` number of voxels in each parcel of a label volume (index 0 = parcel 1)."""
    return np.bincount(np.asarray(labels).ravel(), minlength=n_parcels + 1)[1:n_parcels + 1]
