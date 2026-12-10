"""Write the tutorial notebooks from the cell lists below.

    python tools/build_notebooks.py            # writes notebooks/*.ipynb (no outputs)

Notebooks are committed without outputs, so that nothing from the machine that ran them (paths,
user names) ends up in the repository. Run them in Colab, or locally with
``tools/run_notebooks.py`` to check that they still run top to bottom.
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
REPO = "drgzkr/fmri-basics"
BRANCH = "toolkit-basics"


def md(s):
    return nbf.v4.new_markdown_cell(s.strip("\n"))


def code(s):
    return nbf.v4.new_code_cell(s.strip("\n"))


def badge(name):
    url = f"https://colab.research.google.com/github/{REPO}/blob/{BRANCH}/notebooks/{name}.ipynb"
    return f"[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)]({url})"


SETUP = f'''
# Installs the package in Colab; does nothing where it is already installed.
try:
    import fmri_basics
except ImportError:
    %pip install -q "fmri-basics @ git+https://github.com/{REPO}@{BRANCH}"
    import fmri_basics

import numpy as np
import matplotlib.pyplot as plt
'''

DRIVE = '''
# Optional, Colab only: keep downloads on Google Drive so they survive the session.
KEEP_ON_DRIVE = False

import os
if KEEP_ON_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    os.environ["FMRI_BASICS_DATA"] = "/content/drive/MyDrive/fmri_basics_data"
'''


def write(name, cells):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["colab"] = {"provenance": []}
    path = ROOT / "notebooks" / f"{name}.ipynb"
    nbf.write(nb, path)
    print("wrote", path.relative_to(ROOT))


# ------------------------------------------------------------------------------------------------
NB00 = [
    md(f"""
# 00. Getting the data

{badge("00_getting_the_data")}

Every notebook in this series runs on open data that it downloads itself. This one is about the
data: where open naturalistic fMRI datasets live, how to fetch only the files you need, and how
to keep them between Colab sessions. Nothing here needs an account.

**Contents**
- Where the data lives
- Keeping downloads in Colab
- The Pixar movie data (through nilearn)
- Narratives (plain HTTP)
- Any OpenNeuro dataset, file by file
- DataLad datasets (StudyForrest, CNeuroMod)
"""),
    code(SETUP),
    md("""
## Where the data lives

| Dataset | What participants did | Length | How to get it |
|---|---|---|---|
| Pixar "Partly Cloudy" (Richardson et al., 2018) | watched a 5.6 min animated short | 168 volumes, TR 2 s | `datasets.pixar()`, through nilearn; preprocessed, MNI, 4 mm |
| Narratives (Nastase et al., 2021) | listened to spoken stories | 5 to 56 min per story | `datasets.narratives()`; preprocessed, MNI |
| StudyForrest (Hanke et al., 2016) | watched the film Forrest Gump in eight runs | about 2 h | raw data on OpenNeuro (`ds000113`); aligned data through DataLad |
| CNeuroMod (Boyle et al., 2023) | many hours of films, series and games per person | tens of hours | DataLad; three participants are openly shared, the rest by data access agreement |
| Sherlock (Chen et al., 2017) | watched the first episode of BBC's Sherlock | 50 min | see the BrainIAK tutorials |

Preprocessed data in MNI space is the easiest start: an atlas in MNI space then applies
directly. Raw data has to go through fMRIPrep first, which is beyond this series.
"""),
    md("""
## Keeping downloads in Colab

Colab forgets its files when the session ends. Mounting Google Drive and pointing the download
folder there keeps everything for next time. Locally, files go to `~/fmri_basics_data` unless
the environment variable `FMRI_BASICS_DATA` says otherwise.
"""),
    code(DRIVE),
    code('''
from fmri_basics import datasets
print("Downloads go to:", datasets.data_dir().name)
'''),
    md("""
## The Pixar movie data

nilearn ships a small sample of the Richardson et al. (2018) data: children and adults watching
Pixar's "Partly Cloudy". It is already preprocessed (fMRIPrep) and in MNI space, so it is ready
to use. One participant is about 6 MB.

The TR is 2 s. The file headers say 1 with no units, which is wrong; `datasets.pixar` returns
the right value, and notebook 01 shows how to spot this kind of problem.
"""),
    code('''
pixar = datasets.pixar(n_subjects=1)
print("BOLD file:", pixar["bold"][0].split("/")[-1])
print("TR:", pixar["tr"], "s")
'''),
    md("""
## Narratives

The Narratives collection (Nastase et al., 2021) has hundreds of people listening to spoken
stories, preprocessed and in MNI space. Files come straight from a public Amazon S3 bucket.
One scan is 100 to 200 MB, so this cell is switched off by default.
"""),
    code('''
GET_NARRATIVES = False

if GET_NARRATIVES:
    story = datasets.narratives(sub="sub-151", task="sherlock")
    print(story["bold"].name, "TR", story["tr"], "s")
'''),
    md("""
## Any OpenNeuro dataset, file by file

OpenNeuro keeps every dataset in a public S3 bucket, which can be listed and downloaded one file
at a time. Here are the movie runs of the first StudyForrest participant. The listing is quick;
the BOLD runs are large, so only the smallest file is downloaded.
"""),
    code('''
files = datasets.openneuro_files("ds000113", "sub-01/ses-movie/func/")
for path, size in files:
    print(f"{size / 1e6:9.1f} MB  {path}")
'''),
    code('''
smallest = min(files, key=lambda f: f[1])[0]
local = datasets.openneuro_get("ds000113", smallest)
print("Downloaded", local.name)
'''),
    md("""
## DataLad datasets

Many large datasets are distributed with [DataLad](https://www.datalad.org), which works on top
of git and git-annex. Cloning a dataset fetches only its file tree; `datalad get` then fetches
the content of the files you ask for. This suits naturalistic data well, where you often need a
few runs of a few participants out of terabytes.

In Colab, DataLad needs git-annex, which pip cannot install. The
[datalad-installer](https://github.com/datalad/datalad-installer) route below follows the
DataLad knowledge base (KBI0020); it takes a minute or two and has to be rerun after every
runtime restart. It is switched off by default and has not yet been tested in this series.

**StudyForrest.** Every OpenNeuro dataset is also a DataLad dataset on GitHub
(`OpenNeuroDatasets/<id>`). The StudyForrest team also distributes BOLD data aligned to
per-participant templates on GIN (`gin.g-node.org/studyforrest/aligned-mri`); those are not in
MNI space.

**CNeuroMod.** The Courtois NeuroMod data is distributed through DataLad. Three participants
(sub-01, sub-03, sub-05) share their data openly through the CONP portal; the full databank
needs a data access request and agreement. The project's
[access page](https://courtois-neuromod-docs.readthedocs.io/en/latest/ACCESS.html) has the
current instructions.
"""),
    code('''
USE_DATALAD = False

if USE_DATALAD:
    %pip install -q datalad-installer
    !datalad-installer --sudo ok git-annex -m datalad/git-annex:release
    %pip install -q datalad
    !git config --global user.name "colab" && git config --global user.email "colab@example.org"
'''),
    code('''
if USE_DATALAD:
    target = datasets.data_dir() / "datalad" / "ds000113"
    !datalad clone https://github.com/OpenNeuroDatasets/ds000113.git {target}
    !cd {target} && datalad get sub-01/ses-movie/func/sub-01_ses-movie_task-movie_run-1_events.tsv
'''),
    md("""
## Next

Notebook 01 opens the Pixar file and turns it into numpy arrays.
"""),
]

# ------------------------------------------------------------------------------------------------
NB01 = [
    md(f"""
# 01. NIfTI files as numpy arrays

{badge("01_nifti_as_numpy")}

A NIfTI file is a 3-D or 4-D array plus a header. Everything in this series works on the array
directly with numpy; nibabel reads and writes the files. This notebook covers:

- reading the header without loading the data, and checking it
- loading the data and the affine (voxel indices to millimetres)
- masks, and going from a 4-D volume to a voxels by time matrix and back
- writing a result back to a NIfTI file

The convention for the whole series: arrays are **features by time**, `(n_features, T)`.
"""),
    code(SETUP),
    md("## Configuration"),
    code('''
from fmri_basics import datasets, nifti

pixar = datasets.pixar(n_subjects=1)
BOLD = pixar["bold"][0]
TR = pixar["tr"]          # the true TR, from the dataset description
'''),
    md("""
## The header first

The header says what is in the file before any data is read: the shape, the voxel size, the TR
and the data type. It is worth checking against the dataset's documentation. Here the header
gives a TR of 1 s; the dataset description says 2 s. Trusting the header would halve every
duration and shift every HRF.
"""),
    code('''
for key, value in nifti.header_summary(BOLD).items():
    print(f"{key:>18}: {value}")
'''),
    md("""
## Loading

`nifti.load` reads the data into memory as float32 (half the memory of float64, and precise
enough for BOLD) and returns it with the affine and the header's TR.
"""),
    code('''
vol = nifti.load(BOLD)
vol.tr = TR               # replace the wrong header value
print("data:", vol.data.shape, vol.data.dtype)
print("affine:\\n", np.round(vol.affine, 1))
'''),
    md("""
The affine maps voxel indices `(i, j, k)` to millimetre coordinates `(x, y, z)` in MNI space:
`xyz = affine[:3, :3] @ ijk + affine[:3, 3]`. Here the diagonal says 4 mm voxels.
"""),
    code('''
ijk = np.array([25, 30, 25])
print("voxel", ijk, "is at", vol.affine[:3, :3] @ ijk + vol.affine[:3, 3], "mm")
'''),
    md("## Looking at the data"),
    code('''
mean_img = vol.data.mean(axis=-1)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
for ax, (name, sl) in zip(axes, [("sagittal", mean_img[25]), ("coronal", mean_img[:, 30]),
                                 ("axial", mean_img[:, :, 25])]):
    ax.imshow(np.rot90(sl), cmap="gray")
    ax.set_title(name)
    ax.axis("off")
plt.show()

t = np.arange(vol.n_timepoints) * vol.tr
plt.figure(figsize=(10, 2.5))
plt.plot(t, vol.data[25, 30, 25])
plt.xlabel("time (s)")
plt.ylabel("signal")
plt.title("one voxel")
plt.show()
'''),
    md("""
## Masks and the voxels by time matrix

Most analyses want a `(n_voxels, T)` matrix rather than a 4-D volume. A boolean mask picks the
voxels; `nifti.to_2d` pulls them out, and `nifti.from_2d` puts per-voxel results back. A quick
mask keeps the bright voxels (mean signal above a fifth of the near-maximum), which separates
brain from background in BOLD data in scanner units. For z-scored data, where the mean is zero
everywhere, use an atlas instead (notebook 02).
"""),
    code('''
mask = nifti.brain_mask(vol.data)
X = nifti.to_2d(vol.data, mask)
print("mask:", mask.sum(), "voxels; matrix:", X.shape)
'''),
    code('''
voxel_sd = X.std(axis=1)                    # one value per voxel
sd_volume = nifti.from_2d(voxel_sd, mask)   # back to (x, y, z), NaN outside the mask
plt.imshow(np.rot90(sd_volume[:, :, 25]), cmap="viridis")
plt.colorbar(label="SD over time")
plt.axis("off")
plt.show()
'''),
    md("## Writing a result"),
    code('''
out = nifti.save(sd_volume, vol.affine, datasets.data_dir() / "results" / "voxel_sd.nii.gz")
print("saved", out.name, nifti.header_summary(out)["shape"])
'''),
    md("""
## Coordinates

`nifti.voxel_coordinates` gives the millimetre position of every voxel in a mask, for
distances, searchlights or plotting.
"""),
    code('''
xyz = nifti.voxel_coordinates(mask, vol.affine)
print(xyz.shape, "x range", xyz[:, 0].min(), "to", xyz[:, 0].max(), "mm")
'''),
    md("Next: notebook 02 puts an atlas on the same grid."),
]

# ------------------------------------------------------------------------------------------------
NB02 = [
    md(f"""
# 02. Atlases

{badge("02_atlases")}

An atlas here is an integer volume: 0 outside any parcel, `k` inside parcel `k`. Parcel `k` is
row `k - 1` of every parcel-level array in this series, and row `k - 1` of the parcel table.
This notebook covers:

- fetching the Schaefer 2018 atlas and its parcel table
- putting the atlas on the grid of the data (nearest neighbour, through the affines)
- parcel sizes and network groups
"""),
    code(SETUP),
    md("## Configuration"),
    code('''
from fmri_basics import atlas, datasets, nifti

N_ROIS = 400       # 100 to 1000, in steps of 100
NETWORKS = 7       # Yeo 7 or 17 networks

pixar = datasets.pixar(n_subjects=1)
vol = nifti.load(pixar["bold"][0])
'''),
    md("""
## The atlas and its table

The parcel table is a pandas DataFrame with one row per parcel. Parcel names encode the
hemisphere and the network: `7Networks_LH_Vis_1` is parcel 1 of the left visual network.
"""),
    code('''
schaefer, table = atlas.fetch_schaefer(N_ROIS, NETWORKS)
print("atlas grid:", schaefer.data.shape, "voxels of", abs(schaefer.affine[0, 0]), "mm")
table.head()
'''),
    code('''
table.groupby(["network", "hemi"]).size().unstack()
'''),
    md("""
## On the data's grid

The atlas comes at 2 mm; the Pixar data is at 4 mm. `atlas.to_data_grid` resamples the labels
onto the data: for every data voxel, the atlas voxel whose centre is nearest in millimetres gives
the label. Labels cannot be interpolated (the average of parcels 3 and 5 is not parcel 4), so
nearest neighbour is the only choice.
"""),
    code('''
labels = atlas.to_data_grid(schaefer, vol)
print("labels on the data grid:", labels.shape, "parcels present:", len(np.unique(labels)) - 1)
'''),
    code('''
mean_img = vol.data.mean(-1)
z = 25
fig, ax = plt.subplots(figsize=(5, 5))
ax.imshow(np.rot90(mean_img[:, :, z]), cmap="gray")
ax.imshow(np.rot90(np.ma.masked_equal(labels[:, :, z], 0)), cmap="tab20", alpha=0.6,
          interpolation="nearest")
ax.set_title(f"Schaefer {N_ROIS} on the data, axial slice {z}")
ax.axis("off")
plt.show()
'''),
    md("""
## Parcel sizes

At 4 mm some small parcels hold only a few voxels, and a parcel can lose voxels where the
data has no signal (outside the field of view, or dropped out). Notebook 03 counts the voxels
with signal; here are the voxels per parcel on the grid.
"""),
    code('''
sizes = atlas.parcel_sizes(labels, N_ROIS)
table["voxels"] = sizes
print("smallest parcels:")
table.nsmallest(5, "voxels")[["short_name", "voxels"]]
'''),
    md("""
## Networks

`atlas.network_masks` gives a boolean index over parcels for every network, for averaging a
parcel-level result within networks or picking out a network's rows.
"""),
    code('''
nets = atlas.network_masks(table)
for name, m in nets.items():
    print(f"{name:>12}: {m.sum():3d} parcels")
'''),
    md("""
## The atlas as a brain mask

Every voxel with a label is in the cortex, so `labels > 0` is a cortical mask. Unlike a mask
from the data, it does not depend on the signal, which matters little for raw BOLD and a lot
for z-scored data.
"""),
    code('''
cortex = labels > 0
print("cortical voxels:", cortex.sum())
'''),
    md("Next: notebook 03 extracts region time series with these labels."),
]

# ------------------------------------------------------------------------------------------------
NB03 = [
    md(f"""
# 03. Region data

{badge("03_region_data")}

With the data and the labels on the same grid, region data is indexing. This notebook covers:

- the voxels of one region, as `(n_voxels, T)`
- the mean time series of every region at once, as `(n_regions, T)`
- what happens to regions without data (NaN rows, never filled in)
- runs: concatenated with edges, or a list of arrays
- region-level values back into a volume
- searchlight neighbourhoods
"""),
    code(SETUP),
    md("## Configuration"),
    code('''
from fmri_basics import atlas, datasets, nifti, roi, runs

N_ROIS = 400
pixar = datasets.pixar(n_subjects=2)
vol = nifti.load(pixar["bold"][0])
schaefer, table = atlas.fetch_schaefer(N_ROIS, 7)
labels = atlas.to_data_grid(schaefer, vol)
'''),
    md("""
## One region

`roi.roi_voxels` returns the voxels of one parcel. Voxels without signal (all zero or not
finite) are left out by default.
"""),
    code('''
k = 1
V = roi.roi_voxels(vol.data, labels, k)
print(table.loc[k - 1, "short_name"], "->", V.shape)

plt.figure(figsize=(10, 3))
plt.imshow(V, aspect="auto", cmap="RdBu_r")
plt.xlabel("time (TR)")
plt.ylabel("voxel")
plt.title(table.loc[k - 1, "short_name"])
plt.colorbar()
plt.show()
'''),
    md("""
## Every region at once

`roi.roi_means` averages every parcel in one pass over the data, instead of masking the volume
once per parcel. The result is the same; the loop below is there only to show the difference in
time.
"""),
    code('''
import time

t0 = time.time()
M = roi.roi_means(vol.data, labels, N_ROIS)
print(f"roi_means: {M.shape} in {time.time() - t0:.2f} s")

t0 = time.time()
slow = np.stack([roi.roi_voxels(vol.data, labels, k).mean(0) for k in range(1, 41)])
print(f"one parcel at a time: {(time.time() - t0) * N_ROIS / 40:.1f} s for all {N_ROIS} (estimated)")
print("same values:", np.allclose(slow, M[:40], atol=1e-5))
'''),
    md("""
## Regions without data

A parcel can have no voxels with signal, for example when it falls outside the field of view.
Its row is then NaN: nothing is filled in, so the gap stays visible. Some older code filled such
rows with small random noise, which then shows up as weak, spurious correlations.

Here one parcel is emptied on purpose to show what happens downstream.
"""),
    code('''
data = vol.data.copy()
data[labels == 5] = 0                       # parcel 5 now has no signal
M_gap = roi.roi_means(data, labels, N_ROIS)
print("voxels with signal in parcels 4 to 6:", roi.roi_voxel_counts(data, labels, N_ROIS)[3:6])
print("NaN rows:", np.flatnonzero(~runs.valid_rows(M_gap)) + 1, "(parcel numbers)")
'''),
    md("""
Every function in the series keeps NaN rows in place, so row `k - 1` stays parcel `k`.
z-scoring keeps them NaN; for a correlation matrix, select the valid rows and put the result
back at their positions.
"""),
    code('''
Z = runs.zscore(M_gap)
ok = runs.valid_rows(Z)
fc = np.full((N_ROIS, N_ROIS), np.nan)
fc[np.ix_(ok, ok)] = np.corrcoef(Z[ok])
print("FC:", fc.shape, "NaN rows:", np.isnan(fc).all(1).sum())

plt.figure(figsize=(5, 4.5))
plt.imshow(fc, cmap="RdBu_r", vmin=-1, vmax=1)
plt.title("region by region correlation")
plt.colorbar()
plt.show()
'''),
    md("""
## Runs

Data from several runs (or here, two participants watching the same film, standing in for two
runs) can be kept as a list of arrays or concatenated with `edges`, the `[start, stop)` of each
run. Anything that works along time takes the edges, so that it never mixes runs; z-scoring per
run is the first example.
"""),
    code('''
per_run = []
for path in pixar["bold"]:
    v = nifti.load(path)
    per_run.append(roi.roi_means(v.data, atlas.to_data_grid(schaefer, v), N_ROIS))

data, edges = runs.concat(per_run)
print("concatenated:", data.shape, "edges:", edges.tolist())
Z = runs.zscore(data, edges)                 # each run z-scored on its own
back = runs.split(Z, edges)
print("split again:", [b.shape for b in back])
print("run of each timepoint:", runs.run_index(edges)[[0, 167, 168, 335]])
'''),
    code('''
plt.figure(figsize=(12, 4))
plt.imshow(Z, aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3, interpolation="nearest")
for a, b in edges[1:]:
    plt.axvline(a - 0.5, color="k")
plt.xlabel("time (TR)")
plt.ylabel("parcel")
plt.title("two runs, z-scored per run")
plt.colorbar()
plt.show()
'''),
    md("""
## Back into a volume

`roi.values_to_volume` paints one value per parcel into the label volume, for saving as a NIfTI
file. For figures, notebook 05 paints parcel values straight onto the cortical surface, which is
more accurate than going through a volume.
"""),
    code('''
mean_r = np.full(N_ROIS, np.nan)             # mean correlation of every parcel with the others
mean_r[ok] = np.nanmean(fc[np.ix_(ok, ok)], axis=1)
vol_map = roi.values_to_volume(mean_r, labels)
nifti.save(vol_map, vol.affine, datasets.data_dir() / "results" / "mean_fc.nii.gz")
plt.imshow(np.rot90(vol_map[:, :, 25]), cmap="viridis")
plt.colorbar(label="mean r")
plt.axis("off")
plt.show()
'''),
    md("""
## Searchlights

A searchlight analysis repeats an analysis in a small sphere around every voxel.
`roi.searchlight_indices` gives the neighbours of every voxel in a mask once, as indices into
the `(n_voxels, T)` matrix, so the analysis loop is plain indexing.
"""),
    code('''
cortex = (labels > 0) & roi.has_signal(vol.data)
X = nifti.to_2d(vol.data, cortex)
neighbours = roi.searchlight_indices(cortex, radius_vox=2)
sizes = np.array([len(n) for n in neighbours])
print(len(neighbours), "searchlights; voxels per sphere: median", int(np.median(sizes)))

# example: how similar is each sphere's centre to its neighbours?
Xz = runs.zscore(X)
local = np.array([np.mean(Xz[n] @ Xz[i]) / X.shape[1] for i, n in enumerate(neighbours)])
plt.imshow(np.rot90(nifti.from_2d(local, cortex)[:, :, 25]), cmap="viridis")
plt.colorbar(label="mean r with neighbours")
plt.axis("off")
plt.show()
'''),
    md("Next: notebook 05 draws parcel and voxel maps on the cortical surface."),
]

# ------------------------------------------------------------------------------------------------
NB05 = [
    md(f"""
# 05. Maps on the cortical surface

{badge("05_surface_maps")}

There are two kinds of brain map, and they need different routes to the surface:

- **Parcel maps**, one value per parcel, are painted through the parcellation's own surface
  files. Schaefer et al. released the atlas both as a volume and as fsaverage annotation files.
- **Voxel maps**, one value per voxel, are sampled from the volume onto the surface mesh.

The common shortcut is to treat a parcel map as a voxel map: paint it into the volumetric atlas,
then project that volume onto the surface. This notebook measures what that costs, then draws
both kinds of map.
"""),
    code(SETUP),
    md("## Configuration"),
    code('''
from fmri_basics import atlas, datasets, nifti, roi, runs, surface

N_ROIS, NETWORKS = 400, 7
pixar = datasets.pixar(n_subjects=1)
vol = nifti.load(pixar["bold"][0])
schaefer, table = atlas.fetch_schaefer(N_ROIS, NETWORKS)
labels = atlas.to_data_grid(schaefer, vol)
M = runs.zscore(roi.roi_means(vol.data, labels, N_ROIS))
'''),
    md("""
## Why not project the volume

`surface.volume_parcel_agreement` projects the volumetric atlas onto the fsaverage surface with
nilearn's `vol_to_surf` and counts the cortical vertices that get the same parcel as the
annotation file. The volume and the surface versions of the atlas were drawn separately, and a
ribbon of voxels does not fall cleanly onto a mesh, so they disagree on a large share of
vertices. The first call downloads fsaverage and the annotation files.
"""),
    code('''
share = surface.volume_parcel_agreement(schaefer.data, schaefer.affine, N_ROIS, NETWORKS)
print(f"vertices with the right parcel through vol_to_surf: {share:.1%}")
'''),
    md("""
So about three in ten vertices would show another parcel's value, or none. Parcel maps in this
series therefore always go through the annotation files.

## Parcel maps

`surface.plot_parcels` takes one value per parcel. The first call rasterises the four views and
caches them; later maps are quick. NaN parcels and the medial wall show the grey anatomy.
"""),
    code('''
fig, ax = plt.subplots(figsize=(8, 4))
surface.plot_parcels(M[:, 50], ax=ax, title="z-scored signal at TR 50", label="z")
plt.show()
'''),
    md("""
Drawing is a lookup per pixel, so many brains fit in one figure: here every tenth TR.
"""),
    code('''
fig, axes = plt.subplots(2, 4, figsize=(16, 6))
for ax, t in zip(axes.ravel(), range(0, 160, 20)):
    surface.plot_parcels(M[:, t], ax=ax, vmin=-2.5, vmax=2.5, title=f"TR {t}", colorbar=False,
                         height=200)
plt.tight_layout()
plt.show()
'''),
    md("## Networks"),
    code('''
nets = list(dict.fromkeys(table["network"]))
net_id = table["network"].map({n: i for i, n in enumerate(nets)}).to_numpy(float)
fig, ax = plt.subplots(figsize=(8, 4))
surface.plot_parcels(net_id, ax=ax, cmap="tab10", vmin=-0.5, vmax=9.5, colorbar=False,
                     title="Yeo 7 networks: " + ", ".join(nets))
plt.show()
'''),
    md("""
## Voxel maps

A voxel map has no annotation to go through, so `surface.volume_to_vertices` samples it from the
volume onto the pial surface with `vol_to_surf` (linear interpolation within 3 mm). The parcel
problem above does not apply: neighbouring voxels blend smoothly instead of carrying labels. A
figure made this way should still say how it was made.
"""),
    code('''
cortex = labels > 0
X = nifti.to_2d(vol.data, cortex)
voxel_sd = nifti.from_2d(X.std(axis=1), cortex)
tex = surface.volume_to_vertices(voxel_sd, vol.affine)
fig, ax = plt.subplots(figsize=(8, 4))
surface.plot_vertices(tex, ax=ax, cmap="viridis", vmin=0, vmax=np.nanpercentile(voxel_sd, 99),
                      title="voxel SD over time", label="SD")
plt.show()
'''),
    md("## Saving a figure"),
    code('''
fig, ax = plt.subplots(figsize=(8, 4))
surface.plot_parcels(M[:, 50], ax=ax, title="TR 50", label="z")
out = datasets.data_dir() / "results" / "tr50.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=200, bbox_inches="tight")
plt.close(fig)
print("saved", out.name)
'''),
]


if __name__ == "__main__":
    write("00_getting_the_data", NB00)
    write("01_nifti_as_numpy", NB01)
    write("02_atlases", NB02)
    write("03_region_data", NB03)
    write("05_surface_maps", NB05)
