"""fmri_basics: small, plain-array tools for naturalistic fMRI analysis.

Conventions, everywhere in the package:

- Arrays are features by time, ``(n_features, T)``: voxels, parcels or networks in rows.
- Runs are kept either concatenated with ``edges`` (``[start, stop)`` per run) or as a list of
  per-run arrays; ``runs.concat`` and ``runs.split`` go between the two.
- A NaN row means "no data for this feature" and stays in place, so row ``k - 1`` is always
  parcel ``k``. Every function says what it does with NaN rows.
- nilearn is used only to fetch datasets and atlases and to load surface meshes.

The package name is a working name (see the project's decision D1).
"""
from . import runs, nifti, atlas, roi  # noqa: F401  (light; surface and datasets load on use)

__version__ = "0.1.0.dev0"
