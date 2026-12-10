"""Input checks shared by the modules, with errors that say what to do."""
from __future__ import annotations

import numpy as np


def volume_4d(data, name: str = "data") -> np.ndarray:
    """``data`` as an array, after checking that it is ``(x, y, z, T)``."""
    data = np.asarray(data)
    if data.ndim != 4:
        raise ValueError(f"{name} should be a 4-D (x, y, z, T) array, got shape {data.shape}. "
                         "For a loaded image, pass volume.data; for (n_voxels, T) rows, use "
                         "nifti.from_2d to get back to a volume.")
    return data


def same_grid(data, labels, name: str = "labels") -> np.ndarray:
    """``labels`` as an array, after checking that it sits on the grid of ``data``."""
    labels = np.asarray(labels)
    if labels.shape != np.shape(data)[:3]:
        raise ValueError(f"{name} has shape {labels.shape} but the data's grid is "
                         f"{np.shape(data)[:3]}. Resample the atlas first with "
                         "atlas.to_data_grid(atlas_volume, data_volume).")
    return labels


def features_by_time(data, name: str = "data") -> np.ndarray:
    """``data`` as an array, after checking that it is ``(n_features, T)``."""
    data = np.asarray(data)
    if data.ndim != 2:
        hint = (" For a 4-D image, take the voxels first with nifti.to_2d(data, mask)."
                if data.ndim == 4 else "")
        raise ValueError(f"{name} should be a 2-D (n_features, T) array, got shape "
                         f"{data.shape}.{hint}")
    return data


def transposed_hint(shape, T_expected: int) -> str:
    """A hint for when the time axis looks like it is in the rows."""
    if len(shape) >= 2 and shape[0] == T_expected and shape[-1] != T_expected:
        return (f" The array has {shape[0]} rows, which matches the runs: is it (T, n_features)? "
                "Arrays here are (n_features, T); pass data.T.")
    return ""
