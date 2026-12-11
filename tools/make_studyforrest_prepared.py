"""Bundle the StudyForrest group average, as ``datasets.studyforrest_group`` computes it, into one
small file for the public folder, so that users download about 15 MB instead of streaming 7 GB.

    python tools/make_studyforrest_prepared.py OUT.npz

Runs ``studyforrest_group`` for the default atlas (400 parcels, 7 networks) and regions, which
streams any run not yet cached, then writes every run's parcel averages, voxel counts and region
voxels, and the stimulus annotations, into ``OUT.npz`` under keys ``run-<r>|parcels|<name>``,
``run-<r>|rois|<region key>`` and ``run-<r>|annotations|<name>``,
the layout ``datasets._unpack_prepared`` reads. Upload the file to the folder and set
``datasets._SF_PREPARED`` to its Drive id.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fmri_basics import datasets  # noqa: E402


def main(out):
    datasets.studyforrest_group(n_rois=400, networks=7)
    folder = datasets.data_dir() / "studyforrest_group"
    keys = {f"{k}|schaefer400x7|{v}" for k, v in datasets.STUDYFORREST_ROIS.items()}
    arrays = {}
    for run in datasets.STUDYFORREST_RUNS:
        with np.load(folder / f"run-{run}_schaefer400x7.npz") as f:
            arrays[f"run-{run}|parcels|data"] = f["data"]
            arrays[f"run-{run}|parcels|voxels"] = f["voxels"]
        with np.load(folder / f"run-{run}_rois.npz") as f:
            for k in sorted(keys):
                arrays[f"run-{run}|rois|{k}"] = f[k]
        with np.load(folder / f"run-{run}_annotations.npz") as f:
            for k in f.files:
                arrays[f"run-{run}|annotations|{k}"] = f[k]
    np.savez_compressed(out, **arrays)
    print(f"{out}: {len(arrays)} arrays, {Path(out).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main(sys.argv[1])
