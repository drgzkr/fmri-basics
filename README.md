# fMRI Basics

Small, plain-array tools and Colab tutorials for analysing fMRI data recorded during films, stories and other continuous, naturalistic stimuli. Every function works on numpy arrays and pandas tables, and every tutorial runs top to bottom on open data that it downloads itself.

This is work in progress. I am building the package up one theme at a time, from code used in my published and ongoing projects.

## Conventions

- Arrays are features by time, `(n_features, T)`, with voxels, parcels or networks in the rows.
- Data from several runs is kept either concatenated, with `edges` (the `[start, stop)` of each run), or as a list of per-run arrays. `runs.concat` and `runs.split` go between the two, and anything that works along time respects the run edges.
- A NaN row means "no data for this feature" and stays in place, so row `k - 1` is always parcel `k`. Nothing is filled in.
- nilearn is used only to fetch datasets and atlases and to load surface meshes. No maskers.

## Tutorials

| Tutorial | What it covers | |
|---|---|---|
| Getting the data | where open naturalistic datasets live; Pixar, Narratives and OpenNeuro over plain HTTP; DataLad (StudyForrest, CNeuroMod); keeping downloads on Drive | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drgzkr/fmri-basics/blob/toolkit-basics/notebooks/00_getting_the_data.ipynb) |
| NIfTI files as numpy arrays | headers and checking them, loading, the affine, masks, voxels by time and back, writing results | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drgzkr/fmri-basics/blob/toolkit-basics/notebooks/01_nifti_as_numpy.ipynb) |
| Atlases | Schaefer 2018 and its parcel table, resampling labels to the data grid, parcel sizes, networks | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drgzkr/fmri-basics/blob/toolkit-basics/notebooks/02_atlases.ipynb) |
| Region data | one region's voxels, all region means in one pass, regions without data, runs, back to volumes, searchlights | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drgzkr/fmri-basics/blob/toolkit-basics/notebooks/03_region_data.ipynb) |
| Cleaning and quality checks | head motion and framewise displacement, pattern change, DVARS and carpet plots, temporal SNR, slow drifts, confound regression (and what noise regressors explain), one model instead of a sequence of steps, band-pass filtering, scrubbing, runs, when to z-score | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drgzkr/fmri-basics/blob/toolkit-basics/notebooks/04_cleaning_and_qc.ipynb) |
| Maps on the cortical surface | why parcel maps go through the atlas's surface files, parcel and voxel maps on the inflated surface, many brains per figure | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drgzkr/fmri-basics/blob/toolkit-basics/notebooks/05_surface_maps.ipynb) |
| Animations and interactive figures | fast surface frames, movies on the surface (in the notebook, MP4, GIF), movies of any figure, sliders, hover and zoom with plotly, figures of a state segmentation (time by time with states, GSBS summary, a slider over the number of states) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drgzkr/fmri-basics/blob/toolkit-basics/notebooks/06b_animations_and_interactive.ipynb) |
| Nulls | building a null from the question and the measure, what each null keeps and destroys, circular shifts within runs, phase-randomised nulls (shared or own phases), why shuffling timepoints is too easy to beat, boundary shifts, state shuffles and random boundaries, a narrower null (events beyond cuts), on the StudyForrest group average | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drgzkr/fmri-basics/blob/toolkit-basics/notebooks/14_nulls.ipynb) |
| p-values and corrections | permutation p-values with the +1, one- and two-sided tests, how many null copies a p-value needs, the correlation at every circular shift and the lag profile, Bonferroni, Holm, the false discovery rate and the maximum statistic across 400 parcels, checked on fake annotations, confidence intervals with the block bootstrap | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drgzkr/fmri-basics/blob/toolkit-basics/notebooks/15_p_values.ipynb) |
| Neural states with GSBS | fitting `fast_GSBS` and its settings, choosing the number of states and the at-limit check, what the fitted object holds, state patterns along the film, on the surface, compared with one another and at their boundaries, coarser solutions, movies of the data beside its states and of one frame per state, a slider, fitting several runs and what `fit_gsbs` takes care of, regions of interest | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drgzkr/fmri-basics/blob/toolkit-basics/notebooks/16_gsbs.ipynb) |

Still to come are events, the HRF and GLMs, similarity and synchrony, and boundary alignment. The earlier notebooks are kept in `notebooks/archive/`.

Nulls, p-values and corrections, and Neural states with GSBS use the StudyForrest group average (Hanke et al., 2016) prepared for our paper on anti-correlated neural states (eLife reviewed preprint RP109116), in which 15 people watched Forrest Gump. The data are hyperaligned and averaged over participants, come with annotations of the film, and are shared in [a public Google Drive folder](https://drive.google.com/drive/folders/19jTSrqx_oRhePIdfASjliNDTiXSAn1ft). `datasets.studyforrest_group` downloads a prepared file of about 14 MB with the parcel averages, the voxels of eight regions and the annotations; another atlas resolution or other regions stream the full runs (about 1 GB each). Google Drive stops serving a file for up to a day when it has been downloaded too often, so in Colab set `KEEP_ON_DRIVE = True` near the top of a notebook to keep the downloads between sessions.

For hidden Markov model event segmentation and hyperalignment, see the [BrainIAK tutorials](https://brainiak.org/tutorials/) and the [Naturalistic Data course](https://naturalistic-data.org).

## Install

```bash
pip install "fmri-basics @ git+https://github.com/drgzkr/fmri-basics@toolkit-basics"
```

The notebooks do this themselves in Colab. For GSBS, add the `gsbs` extra, and for the sliders and plotly figures outside Colab, the `interactive` extra.

## Development

```bash
pip install -e ".[dev]"
python tools/check.py                # tests, docstrings, function index, notebooks, prose
pytest                               # unit tests, no downloads
python tools/build_notebooks.py      # notebooks are written from this script
python tools/run_notebooks.py        # run them all top to bottom
python tools/notebook_edits.py       # what was edited by hand since the last build
python tools/make_studyforrest_prepared.py OUT.npz   # rebuild the prepared StudyForrest file
```

Every function is listed with its signature and the tutorials that use it in [docs/API.md](docs/API.md). Notebooks are committed without outputs. If you edit a built notebook directly, for example in Colab, the builder keeps your version, and `tools/notebook_edits.py` lists your changes so they can be carried into the builder.
