# fmri-basics: notes for agents

This repository is growing from a set of student notebooks into a maintained toolkit and tutorial set for naturalistic fMRI analysis: one installable Python package plus one Colab notebook per method. It is public, so everything committed here is visible to anyone.

## What is here now

- `notebooks/01_preprocessing_qc.ipynb` to `04_glm_and_fir.ipynb`: student notebooks from March 2026. No package code, no tests yet.
- Known issue: 02 and 03 project volumes onto the surface with `nilearn.surface.vol_to_surf`, which mislabels a large share of parcel vertices. Parcel maps should be painted through the Schaefer surface annotations instead.

## Direction

- Audit first: inventory the candidate code from the author's other projects (state segmentation, boundary alignment with circular-shift nulls, ISC and ISFC, encoding models, trajectories, RSA, proximity to criticality), note duplicates and known bugs, then design the package from what the audit shows.
- Port one method at a time, each with a test against a known number and a tutorial.
- Scope stays to methods an actual project uses. No preprocessing from raw data, no GUIs.

## Conventions

- Notebooks run top to bottom on a fresh Colab runtime, with a Configuration cell at the top and Colab badges in the README.
- Every statistical test ships with its null model, and the tutorial shows the null. Call them phase-randomised nulls, not surrogates.
- British English in prose.
- No personal data, machine paths or unpublished results in committed files.
- Branch for changes; ask before pushing.
