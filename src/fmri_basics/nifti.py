"""NIfTI files as numpy arrays, with nibabel only.

A 4-D image becomes a ``(x, y, z, T)`` array plus its affine (voxel indices to millimetres) and
its TR. For analysis, the voxels of a mask are pulled out as a ``(n_voxels, T)`` array, and any
per-voxel result goes back into a volume with the same mask.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Volume:
    """A loaded image: the data, its affine, and the TR in seconds (None for 3-D images)."""
    data: np.ndarray
    affine: np.ndarray
    tr: float | None = None

    @property
    def shape3d(self) -> tuple[int, int, int]:
        return tuple(self.data.shape[:3])

    @property
    def n_timepoints(self) -> int:
        return self.data.shape[3] if self.data.ndim == 4 else 1


def load(path, dtype=np.float32) -> Volume:
    """Load a NIfTI file (or nibabel image) fully into memory as ``dtype``: a ``Volume`` with
    ``(x, y, z[, T])`` data, the affine and the TR from the header (check it, see
    ``header_summary``)."""
    import nibabel as nib
    img = nib.load(str(path)) if isinstance(path, (str, Path)) else path
    data = np.asarray(img.dataobj, dtype=dtype)
    return Volume(data, img.affine.copy(), repetition_time(img))


def repetition_time(img) -> float | None:
    """TR in seconds from the header (pixdim[4], converted from ms if the units say so)."""
    hdr = img.header
    if len(hdr.get_zooms()) < 4:
        return None
    tr = float(hdr.get_zooms()[3])
    unit = hdr.get_xyzt_units()[1]
    if unit == "msec" or (unit == "unknown" and tr > 100):
        tr /= 1000.0
    return tr or None


def header_summary(path) -> dict:
    """Shape, voxel size, TR and data type, read from the header without loading the data."""
    import nibabel as nib
    img = nib.load(str(path))
    zooms = img.header.get_zooms()
    return {"shape": tuple(int(s) for s in img.shape),
            "voxel_mm": tuple(round(float(z), 3) for z in zooms[:3]),
            "tr_s": repetition_time(img),
            "dtype": str(img.get_data_dtype()),
            "size_in_memory_mb": round(np.prod(img.shape) * 4 / 1e6, 1),
            "orientation": "".join(nib.aff2axcodes(img.affine))}


def brain_mask(data, fraction: float = 0.2) -> np.ndarray:
    """``(x, y, z, T)`` -> ``(x, y, z)`` boolean quick intensity mask: voxels with finite, varying signal whose mean over time exceeds
    ``fraction`` of the 98th percentile of all voxel means (the brain is bright, the background
    near zero). Meant for BOLD in scanner units; z-scored data has a mean of zero everywhere, so
    use an atlas mask there (see ``atlas``)."""
    d = np.asarray(data)
    finite = np.isfinite(d).all(axis=-1)
    with np.errstate(invalid="ignore"):
        mean = np.nanmean(d, axis=-1)
        varies = np.nanstd(d, axis=-1) > 0
    return finite & varies & (mean > fraction * np.nanpercentile(mean, 98))


def to_2d(data, mask) -> np.ndarray:
    """``(x, y, z, T)`` data -> ``(n_voxels, T)`` rows for the voxels in a boolean ``(x, y, z)``
    ``mask``, in C order (the order of ``np.flatnonzero(mask)``). NaN voxels stay NaN rows."""
    data, mask = np.asarray(data), np.asarray(mask, bool)
    if mask.shape != data.shape[:3]:
        raise ValueError(f"mask has shape {mask.shape} but the data's grid is {data.shape[:3]}.")
    return data[mask]


def from_2d(values, mask, fill=np.nan) -> np.ndarray:
    """Rows (or one value per voxel) back into a volume: ``(n_voxels[, T])`` -> ``(x, y, z[, T])``,
    with ``fill`` (NaN) outside the mask. The inverse of ``to_2d`` with the same mask."""
    mask = np.asarray(mask, bool)
    values = np.asarray(values)
    if values.shape[0] != mask.sum():
        raise ValueError(f"{values.shape[0]} rows for a mask of {mask.sum()} voxels. Use the "
                         "mask the rows were taken with (nifti.to_2d).")
    out = np.full(mask.shape + values.shape[1:], fill, dtype=np.result_type(values, float))
    out[mask] = values
    return out


def save(volume, affine, path, dtype=np.float32) -> Path:
    """Write a 3-D or 4-D array as a NIfTI file (NaN is written as is)."""
    import nibabel as nib
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.asarray(volume, dtype), affine), str(path))
    return path


def voxel_coordinates(mask, affine) -> np.ndarray:
    """MNI (or scanner) millimetre coordinates of the voxels in ``mask``: ``(n_voxels, 3)``."""
    ijk = np.argwhere(np.asarray(mask, bool))
    return ijk @ affine[:3, :3].T + affine[:3, 3]
