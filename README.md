# fMRI Basics

Small, plain-array tools and Colab tutorials for naturalistic fMRI analysis: films, stories and other continuous stimuli. Every function works on numpy arrays and pandas tables, and every tutorial runs top to bottom on open data that it downloads itself.

This is work in progress: the package is being built up one theme at a time from code used in published and ongoing projects.

## Conventions

- Arrays are features by time, `(n_features, T)`: voxels, parcels or networks in rows.
- Data from several runs is kept either concatenated, with `edges` (the `[start, stop)` of each run), or as a list of per-run arrays. `runs.concat` and `runs.split` go between the two, and anything that works along time respects the run edges.
- A NaN row means "no data for this feature" and stays in place, so row `k - 1` is always parcel `k`. Nothing is filled in.
- nilearn is used only to fetch datasets and atlases and to load surface meshes. No maskers.

## Tutorials

| Notebook | Covers | |
|---|---|---|
| 00 Getting the data | where open naturalistic datasets live; Pixar, Narratives and OpenNeuro over plain HTTP; DataLad (StudyForrest, CNeuroMod); keeping downloads on Drive | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drgzkr/fmri-basics/blob/toolkit-basics/notebooks/00_getting_the_data.ipynb) |
| 01 NIfTI as numpy | headers and checking them, loading, the affine, masks, voxels by time and back, writing results | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drgzkr/fmri-basics/blob/toolkit-basics/notebooks/01_nifti_as_numpy.ipynb) |
| 02 Atlases | Schaefer 2018 and its parcel table, resampling labels to the data grid, parcel sizes, networks | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drgzkr/fmri-basics/blob/toolkit-basics/notebooks/02_atlases.ipynb) |
| 03 Region data | one region's voxels, all region means in one pass, regions without data, runs, back to volumes, searchlights | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drgzkr/fmri-basics/blob/toolkit-basics/notebooks/03_region_data.ipynb) |
| 05 Surface maps | why parcel maps go through the atlas's surface files, parcel and voxel maps on the inflated surface, many brains per figure | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drgzkr/fmri-basics/blob/toolkit-basics/notebooks/05_surface_maps.ipynb) |

Planned next: cleaning and quality control (04), events, the HRF and GLMs, similarity and synchrony, nulls and inference, and state segmentation with GSBS. The earlier notebooks are kept in `notebooks/archive/`.

For hidden Markov model event segmentation and hyperalignment, see the [BrainIAK tutorials](https://brainiak.org/tutorials/) and the [Naturalistic Data course](https://naturalistic-data.org).

## Install

```bash
pip install "fmri-basics @ git+https://github.com/drgzkr/fmri-basics@toolkit-basics"
```

The notebooks do this themselves in Colab. For GSBS (later notebooks), add the `gsbs` extra.

## Development

```bash
pip install -e ".[dev]"
pytest                               # unit tests, no downloads
python tools/build_notebooks.py      # notebooks are written from this script
python tools/run_notebooks.py        # run them all top to bottom
```

Notebooks are committed without outputs.
