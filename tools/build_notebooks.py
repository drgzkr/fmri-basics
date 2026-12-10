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
- The Pixar movie data (through nilearn), with a first look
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

The figure puts the scan lengths side by side (approximate, per participant).
"""),
    code('''
lengths_min = {"Pixar": 5.6, "Narratives (one story)": 18, "Sherlock": 50,
               "StudyForrest movie": 120, "CNeuroMod (per person)": 1000}
fig, ax = plt.subplots(figsize=(8, 2.8))
ax.barh(list(lengths_min), list(lengths_min.values()), color="tab:blue")
ax.set_xscale("log")
ax.set_xlabel("minutes of naturalistic fMRI (log scale)")
ax.invert_yaxis()
for i, v in enumerate(lengths_min.values()):
    ax.text(v * 1.1, i, f"{v:g}", va="center")
ax.set_title("How much data per participant", loc="left")
plt.show()
'''),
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
### A first look

Before any analysis, three quick views: the mean image (is there a brain, the right way up?),
the average signal over time (any jumps?), and the head motion that fMRIPrep estimated, which
comes with the data as a table of confound regressors.
"""),
    code('''
import pandas as pd
from fmri_basics import nifti, plotting

vol = nifti.load(pixar["bold"][0])
fig, ax = plt.subplots(figsize=(12, 3))
plotting.montage(vol.data.mean(-1), n_slices=8, ax=ax, title="mean image, axial slices")
plt.show()

conf = pd.read_csv(pixar["confounds"][0], sep="\\t")
t = np.arange(vol.n_timepoints) * pixar["tr"]
fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
brain = nifti.brain_mask(vol.data)
axes[0].plot(t, vol.data[brain].mean(0))
axes[0].set_ylabel("mean signal")
axes[1].plot(t, conf[["trans_x", "trans_y", "trans_z"]])
axes[1].legend(["x", "y", "z"], fontsize=8, ncol=3)
axes[1].set_ylabel("translation (mm)")
axes[2].plot(t, conf["framewise_displacement"].fillna(0), color="k")
axes[2].axhline(0.5, color="tab:red", ls="--", lw=1)
axes[2].set_ylabel("FD (mm)")
axes[2].set_xlabel("time (s)")
fig.suptitle("Signal and head motion over the film", x=0.12, ha="left")
plt.show()
n_big = int((conf["framewise_displacement"] > 0.5).sum())
print(f"volumes with framewise displacement above 0.5 mm: {n_big} of {len(conf)}")
'''),
    md("""
## Narratives

The Narratives collection (Nastase et al., 2021) has hundreds of people listening to spoken
stories, preprocessed and in MNI space. Files come straight from a public Amazon S3 bucket.
One scan is 100 to 200 MB, so this cell is switched off by default; switched on, it also plots
the mean image and the mean signal.
"""),
    code('''
GET_NARRATIVES = False

if GET_NARRATIVES:
    story = datasets.narratives(sub="sub-151", task="sherlock")
    sv = nifti.load(story["bold"])
    print(story["bold"].name, sv.data.shape, "TR", story["tr"], "s")
    fig, axes = plt.subplots(2, 1, figsize=(12, 5))
    plotting.montage(sv.data.mean(-1), ax=axes[0], title="Narratives: mean image")
    axes[1].plot(np.arange(sv.n_timepoints) * story["tr"], sv.data[nifti.brain_mask(sv.data)].mean(0))
    axes[1].set_xlabel("time (s)")
    plt.show()
'''),
    md("""
## Any OpenNeuro dataset, file by file

OpenNeuro keeps every dataset in a public S3 bucket, which can be listed and downloaded one file
at a time. Here are the files of the first StudyForrest participant's movie session. The listing
is quick; the BOLD runs are large, so only a small file is downloaded.
"""),
    code('''
files = datasets.openneuro_files("ds000113", "sub-01/ses-movie/func/")
sizes = pd.DataFrame(files, columns=["path", "bytes"])
sizes["MB"] = sizes["bytes"] / 1e6
sizes["kind"] = sizes["path"].str.extract(r"_(bold|events|defacemask|physio|recording-[a-z]+)")[0]
sizes["run"] = sizes["path"].str.extract(r"run-(\\d)")[0]
print(len(sizes), "files,", f"{sizes['MB'].sum() / 1000:.1f} GB in total")
sizes.groupby("kind")["MB"].sum().round(1)
'''),
    code('''
bold = sizes[sizes["path"].str.endswith("bold.nii.gz")]
fig, ax = plt.subplots(figsize=(8, 3))
ax.bar(bold["run"], bold["MB"], color="tab:green")
ax.set_xlabel("run")
ax.set_ylabel("MB")
ax.set_title("StudyForrest sub-01: size of each movie run (raw BOLD)", loc="left")
plt.show()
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
- first summaries: carpet plots, temporal SNR, the global signal
- writing a result back to a NIfTI file

The convention for the whole series: arrays are **features by time**, `(n_features, T)`.
"""),
    code(SETUP),
    md("## Configuration"),
    code('''
from fmri_basics import datasets, nifti, plotting

pixar = datasets.pixar(n_subjects=1)
BOLD = pixar["bold"][0]
TR = pixar["tr"]          # the true TR, from the dataset description
'''),
    md("""
## The header first

The header says what is in the file before any data is read: the shape, the voxel size, the TR
and the data type. It is worth checking against the dataset's documentation. Here the header
gives a TR of 1 s; the dataset description says 2 s.
"""),
    code('''
for key, value in nifti.header_summary(BOLD).items():
    print(f"{key:>18}: {value}")
'''),
    md("""
What a wrong TR does: every duration is halved, and anything built on seconds, such as an HRF,
lands in the wrong place. Here is the same canonical HRF shape placed on the volumes with the
header's TR and with the true one.
"""),
    code('''
from scipy.stats import gamma

def hrf(t):
    return gamma.pdf(t, 6) - gamma.pdf(t, 16) / 6

vols = np.arange(20)
fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(vols, hrf(vols * 2.0), "o-", label="TR 2 s (true)")
ax.plot(vols, hrf(vols * 1.0), "s--", label="TR 1 s (header)")
ax.set_xlabel("volume after an event")
ax.set_ylabel("expected response")
ax.legend()
ax.set_title("The same HRF, sampled with two TRs", loc="left")
plt.show()
'''),
    md("""
## Loading

`nifti.load` reads the data into memory as float32 (half the memory of float64, and precise
enough for BOLD) and returns it with the affine and the header's TR.
"""),
    code('''
vol = nifti.load(BOLD)
vol.tr = TR               # replace the wrong header value
print("data:", vol.data.shape, vol.data.dtype, f"{vol.data.nbytes / 1e6:.0f} MB")
print("affine:\\n", np.round(vol.affine, 1))
'''),
    md("""
The affine maps voxel indices `(i, j, k)` to millimetre coordinates `(x, y, z)` in MNI space:
`xyz = affine[:3, :3] @ ijk + affine[:3, 3]`. Here the diagonal says 4 mm voxels, and the
crosshair below marks the voxel nearest to MNI (0, 0, 0).
"""),
    code('''
ijk0 = np.rint(np.linalg.inv(vol.affine) @ [0, 0, 0, 1])[:3].astype(int)
print("MNI (0, 0, 0) is voxel", ijk0)
mean_img = vol.data.mean(axis=-1)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
views = [("sagittal", mean_img[ijk0[0]], ijk0[1], ijk0[2]),
         ("coronal", mean_img[:, ijk0[1]], ijk0[0], ijk0[2]),
         ("axial", mean_img[:, :, ijk0[2]], ijk0[0], ijk0[1])]
for ax, (name, sl, a, b) in zip(axes, views):
    ax.imshow(sl.T, cmap="gray", origin="lower")
    ax.axvline(a, color="tab:red", lw=0.8)
    ax.axhline(b, color="tab:red", lw=0.8)
    ax.set_title(name)
    ax.axis("off")
plt.show()
'''),
    md("""
## Voxels over time

A voxel's value at each volume is its time series. Voxels in the brain and in the background
look very different: compare a few of each.
"""),
    code('''
t = np.arange(vol.n_timepoints) * vol.tr
fig, axes = plt.subplots(1, 2, figsize=(13, 3), sharex=True)
for ijk in [(25, 30, 25), (20, 40, 30), (30, 20, 20)]:
    axes[0].plot(t, vol.data[ijk], label=str(ijk))
axes[0].set_title("brain voxels", loc="left")
axes[0].legend(fontsize=8)
for ijk in [(2, 2, 2), (48, 5, 45), (5, 55, 3)]:
    axes[1].plot(t, vol.data[ijk], label=str(ijk))
axes[1].set_title("background voxels", loc="left")
axes[1].legend(fontsize=8)
for ax in axes:
    ax.set_xlabel("time (s)")
plt.show()
'''),
    md("""
## Masks and the voxels by time matrix

Most analyses want a `(n_voxels, T)` matrix rather than a 4-D volume. A boolean mask picks the
voxels; `nifti.to_2d` pulls them out, and `nifti.from_2d` puts per-voxel results back. A quick
mask keeps the bright voxels (mean signal above a fifth of the near-maximum), which separates
brain from background in BOLD data in scanner units. For z-scored data, where the mean is zero
everywhere, use an atlas instead (notebook 02).

The histogram shows why the threshold works: background and brain form two separate groups.
"""),
    code('''
mask = nifti.brain_mask(vol.data)
threshold = 0.2 * np.percentile(mean_img, 98)

fig, axes = plt.subplots(1, 2, figsize=(13, 3.5), gridspec_kw={"width_ratios": [1, 2]})
axes[0].hist(mean_img.ravel(), bins=100, color="0.5")
axes[0].axvline(threshold, color="tab:red", label="mask threshold")
axes[0].set_yscale("log")
axes[0].set_xlabel("mean signal of a voxel")
axes[0].set_ylabel("voxels")
axes[0].legend()
plotting.montage(mean_img, n_slices=6, overlay=mask.astype(float), overlay_cmap="autumn",
                 overlay_alpha=0.35, ax=axes[1], title="mask over the mean image")
plt.show()

X = nifti.to_2d(vol.data, mask)
print("mask:", mask.sum(), "voxels; matrix:", X.shape)
'''),
    md("""
## The carpet plot

With voxels in rows and time in columns, the whole scan fits in one image. Each row is
z-scored, so the image shows when voxels go up or down together. Vertical stripes are moments
when the whole brain changes at once, often head motion; the motion trace is shown underneath
for comparison.
"""),
    code('''
import pandas as pd
from fmri_basics import runs

conf = pd.read_csv(pixar["confounds"][0], sep="\\t")
Xz = runs.zscore(X)
order = np.argsort(X.mean(1))                 # dimmest to brightest voxels
fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True, gridspec_kw={"height_ratios": [4, 1]})
plotting.carpet(Xz[order][::10], ax=axes[0], tr=vol.tr, colorbar=False,
                title="every tenth voxel, sorted by mean signal")
axes[0].set_ylabel("voxel")
axes[1].plot(t, conf["framewise_displacement"].fillna(0), color="k")
axes[1].set_ylabel("FD (mm)")
axes[1].set_xlabel("time (s)")
plt.show()
'''),
    md("""
## Per-voxel summaries back in the volume

Any value computed per voxel goes back into the volume with `nifti.from_2d`. Three common
ones: the standard deviation over time, the temporal signal-to-noise ratio (mean divided by SD:
low values flag noisy or dropped-out regions), and the correlation of each voxel with the global
signal.
"""),
    code('''
global_signal = X.mean(0)
gz = (global_signal - global_signal.mean()) / global_signal.std()
r_global = Xz @ gz / X.shape[1]

maps = {"SD over time": (X.std(1), "viridis", None),
        "temporal SNR": (X.mean(1) / X.std(1), "magma", None),
        "r with the global signal": (r_global, "RdBu_r", (-1, 1))}
fig, axes = plt.subplots(3, 1, figsize=(12, 8))
for ax, (name, (values, cmap, lim)) in zip(axes, maps.items()):
    lo, hi = lim or np.nanpercentile(values, [2, 98])
    _, im = plotting.montage(mean_img, n_slices=8, overlay=nifti.from_2d(values, mask), ax=ax,
                             overlay_cmap=cmap, overlay_vmin=lo, overlay_vmax=hi,
                             overlay_alpha=1, title=name)
    plt.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
plt.tight_layout()
plt.show()
'''),
    code('''
fig, axes = plt.subplots(1, 3, figsize=(13, 3))
for ax, (name, (values, cmap, _)) in zip(axes, maps.items()):
    ax.hist(values, bins=80, color="0.4")
    ax.set_title(name, loc="left", fontsize=10)
    ax.set_ylabel("voxels")
plt.tight_layout()
plt.show()
'''),
    md("## Writing a result"),
    code('''
sd_volume = nifti.from_2d(X.std(axis=1), mask)
out = nifti.save(sd_volume, vol.affine, datasets.data_dir() / "results" / "voxel_sd.nii.gz")
check = nifti.load(out)
print("saved", out.name, check.data.shape, "| identical after reading back:",
      np.allclose(check.data[mask], sd_volume[mask]))
'''),
    md("""
## Coordinates

`nifti.voxel_coordinates` gives the millimetre position of every voxel in a mask, for
distances, searchlights or plotting. Plotted from above and from the side, the mask voxels
outline the brain.
"""),
    code('''
xyz = nifti.voxel_coordinates(mask, vol.affine)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].scatter(xyz[:, 0], xyz[:, 1], s=1, c=xyz[:, 2], cmap="viridis")
axes[0].set_xlabel("x (mm, left to right)")
axes[0].set_ylabel("y (mm, back to front)")
axes[0].set_title("from above, coloured by height", loc="left")
axes[1].scatter(xyz[:, 1], xyz[:, 2], s=1, c=xyz[:, 0], cmap="coolwarm")
axes[1].set_xlabel("y (mm)")
axes[1].set_ylabel("z (mm)")
axes[1].set_title("from the side, coloured by x", loc="left")
for ax in axes:
    ax.set_aspect("equal")
plt.show()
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
- parcel sizes, and what a coarser grid does to them
- network groups, in the volume and on the surface
"""),
    code(SETUP),
    md("## Configuration"),
    code('''
from fmri_basics import atlas, datasets, nifti, plotting, surface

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
colours = surface.network_colours(N_ROIS, NETWORKS)    # the atlas's own network colours
counts = table.groupby(["network", "hemi"]).size().unstack().loc[list(colours)]

fig, ax = plt.subplots(figsize=(8, 3.5))
y = np.arange(len(counts))
ax.barh(y - 0.2, counts["L"], height=0.4, color=[colours[n] for n in counts.index], label="left")
ax.barh(y + 0.2, counts["R"], height=0.4, color=[colours[n] for n in counts.index], alpha=0.5,
        label="right")
ax.set_yticks(y)
ax.set_yticklabels(counts.index)
ax.invert_yaxis()
ax.set_xlabel("parcels")
ax.legend()
ax.set_title(f"Schaefer {N_ROIS}: parcels per network and hemisphere", loc="left")
plt.show()
'''),
    md("""
## The atlas in the volume

Each parcel has its own label; drawn with a cycling colour map, neighbouring parcels stand out.
The second row colours every voxel by its network instead.
"""),
    code('''
from matplotlib.colors import ListedColormap

net_names = list(colours)
net_of_label = np.r_[0, [net_names.index(n) + 1 for n in table["network"]]]
net_volume = net_of_label[schaefer.data]
net_cmap = ListedColormap([colours[n] for n in net_names])

fig, axes = plt.subplots(2, 1, figsize=(13, 5.5))
plotting.montage(schaefer.data > 0, n_slices=8, overlay=np.where(schaefer.data > 0,
                 schaefer.data % 20 + 1, 0), overlay_cmap="tab20", overlay_alpha=1, ax=axes[0],
                 title="parcels (colours repeat)")
plotting.montage(schaefer.data > 0, n_slices=8, overlay=net_volume, overlay_cmap=net_cmap,
                 overlay_vmin=0.5, overlay_vmax=len(net_names) + 0.5, overlay_alpha=1, ax=axes[1],
                 title="networks: " + ", ".join(net_names))
plt.tight_layout()
plt.show()
'''),
    md("""
## On the data's grid

The atlas comes at 2 mm; the Pixar data is at 4 mm. `atlas.to_data_grid` resamples the labels
onto the data: for every data voxel, the atlas voxel whose centre is nearest in millimetres gives
the label. Labels cannot be interpolated (the average of parcels 3 and 5 is not parcel 4), so
nearest neighbour is the only choice. The same slice at both resolutions:
"""),
    code('''
labels = atlas.to_data_grid(schaefer, vol)
print("labels on the data grid:", labels.shape, "parcels present:", len(np.unique(labels)) - 1)

z_mm = 10
k_atlas = int(np.rint(np.linalg.inv(schaefer.affine) @ [0, 0, z_mm, 1])[2])
k_data = int(np.rint(np.linalg.inv(vol.affine) @ [0, 0, z_mm, 1])[2])
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
axes[0].imshow(np.rot90(np.where(schaefer.data[:, :, k_atlas] > 0, schaefer.data[:, :, k_atlas] % 20, np.nan)),
               cmap="tab20", interpolation="nearest")
axes[0].set_title(f"atlas, 2 mm (z = {z_mm} mm)")
axes[1].imshow(np.rot90(np.where(labels[:, :, k_data] > 0, labels[:, :, k_data] % 20, np.nan)),
               cmap="tab20", interpolation="nearest")
axes[1].set_title("on the data grid, 4 mm")
axes[2].imshow(np.rot90(vol.data[:, :, k_data].mean(-1)), cmap="gray")
axes[2].imshow(np.rot90(np.where(labels[:, :, k_data] > 0, 1.0, np.nan)), cmap="autumn", alpha=0.35)
axes[2].set_title("labelled voxels over the data")
for ax in axes:
    ax.axis("off")
plt.show()
'''),
    md("""
## Parcel sizes

At 4 mm a voxel holds eight times the volume of a 2 mm voxel, so parcels shrink to an eighth of
their voxel count, and the smallest are left with only a handful.
"""),
    code('''
sizes_2mm = atlas.parcel_sizes(schaefer.data, N_ROIS)
sizes_4mm = atlas.parcel_sizes(labels, N_ROIS)
table["voxels"] = sizes_4mm

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
axes[0].hist(sizes_4mm, bins=40, color="0.4")
axes[0].set_xlabel("voxels per parcel on the 4 mm grid")
axes[0].set_ylabel("parcels")
axes[1].scatter(sizes_2mm, sizes_4mm, s=8, c=[colours[n] for n in table["network"]])
lim = sizes_2mm.max()
axes[1].plot([0, lim], [0, lim / 8], "k--", lw=1, label="an eighth")
axes[1].set_xlabel("voxels at 2 mm")
axes[1].set_ylabel("voxels at 4 mm")
axes[1].legend()
plt.tight_layout()
plt.show()
print("smallest parcels:")
table.nsmallest(5, "voxels")[["short_name", "voxels"]]
'''),
    md("""
## Networks

`atlas.network_masks` gives a boolean index over parcels for every network, for averaging a
parcel-level result within networks or picking out a network's rows. On the cortical surface
(see notebook 05 for how this is drawn):
"""),
    code('''
nets = atlas.network_masks(table)
for name, m in nets.items():
    print(f"{name:>12}: {m.sum():3d} parcels, {table.loc[m, 'voxels'].sum():5d} voxels")

net_id = np.array([net_names.index(n) for n in table["network"]], float)
fig, ax = plt.subplots(figsize=(9, 4))
surface.plot_parcels(net_id, ax=ax, cmap=net_cmap, vmin=-0.5, vmax=len(net_names) - 0.5,
                     colorbar=False, title="Yeo 7 networks on the surface")
plt.show()
'''),
    md("""
## Parcel sizes on the surface

Which parcels are small on the 4 mm grid? Mostly the medial and the folded ones.
"""),
    code('''
fig, ax = plt.subplots(figsize=(9, 4))
surface.plot_parcels(sizes_4mm.astype(float), ax=ax, cmap="viridis", vmin=0,
                     vmax=np.percentile(sizes_4mm, 95), title="voxels per parcel at 4 mm",
                     label="voxels")
plt.show()
'''),
    md("""
## The atlas as a brain mask

Every voxel with a label is in the cortex, so `labels > 0` is a cortical mask. Unlike a mask
from the data, it does not depend on the signal, which matters little for raw BOLD and a lot
for z-scored data. Here it is next to the intensity mask from notebook 01.
"""),
    code('''
cortex = labels > 0
bright = nifti.brain_mask(vol.data)
both = np.zeros(cortex.shape)
both[bright] = 1
both[cortex] = 2
both[cortex & ~bright] = 3
fig, ax = plt.subplots(figsize=(13, 2.8))
plotting.montage(vol.data.mean(-1), n_slices=8, overlay=both, overlay_cmap=ListedColormap(
    ["tab:blue", "tab:orange", "tab:red"]), overlay_vmin=0.5, overlay_vmax=3.5, overlay_alpha=0.6,
    ax=ax, title="blue: bright only; orange: atlas and bright; red: atlas only")
plt.show()
print("cortical voxels:", cortex.sum(), "| of which outside the intensity mask:", (cortex & ~bright).sum())
'''),
    md("Next: notebook 03 extracts region time series with these labels."),
]

# ------------------------------------------------------------------------------------------------
NB03 = [
    md(f"""
# 03. Region data

{badge("03_region_data")}

With the data and the labels on the same grid, region data is indexing. This notebook covers:

- the voxels of one region, as `(n_voxels, T)`, and how alike they are
- the mean time series of every region at once, as `(n_regions, T)`
- region by region and time by time correlations
- what happens to regions without data (NaN rows, never filled in)
- runs: concatenated with edges, or a list of arrays
- two people watching the same film
- region-level values back into a volume, and searchlights
"""),
    code(SETUP),
    md("## Configuration"),
    code('''
from fmri_basics import atlas, datasets, nifti, plotting, roi, runs, surface

N_ROIS = 400
pixar = datasets.pixar(n_subjects=2)
TR = pixar["tr"]
vol = nifti.load(pixar["bold"][0])
schaefer, table = atlas.fetch_schaefer(N_ROIS, 7)
labels = atlas.to_data_grid(schaefer, vol)
colours = surface.network_colours(N_ROIS, 7)
t = np.arange(vol.n_timepoints) * TR
'''),
    md("""
## One region

`roi.roi_voxels` returns the voxels of one parcel. Voxels without signal (all zero or not
finite) are left out by default. The heatmap shows every voxel over time; the line plot shows a
few voxels and their average, which is what the region mean is.
"""),
    code('''
k = 1
name = table.loc[k - 1, "short_name"]
V = roi.roi_voxels(vol.data, labels, k)
Vz = runs.zscore(V)
print(name, "->", V.shape)

fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
plotting.carpet(Vz, ax=axes[0], tr=TR, title=f"{name}: every voxel (z-scored)")
axes[0].set_ylabel("voxel")
for row in Vz[:5]:
    axes[1].plot(t, row, lw=0.8, alpha=0.6)
axes[1].plot(t, Vz.mean(0), color="k", lw=2, label="mean of all voxels")
axes[1].legend()
axes[1].set_xlabel("time (s)")
plt.show()
'''),
    md("""
How alike are the voxels of one region? The voxel by voxel correlations, and their
distribution, against two other regions:
"""),
    code('''
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
im = axes[0].imshow(np.corrcoef(Vz), cmap="RdBu_r", vmin=-1, vmax=1)
axes[0].set_title(f"{name}: voxel by voxel r", loc="left")
plt.colorbar(im, ax=axes[0])
for kk in (k, 150, 300):
    C = np.corrcoef(roi.roi_voxels(vol.data, labels, kk))
    axes[1].hist(C[np.triu_indices_from(C, 1)], bins=50, histtype="step", lw=1.5,
                 label=table.loc[kk - 1, "short_name"], density=True)
axes[1].set_xlabel("r between two voxels of the region")
axes[1].legend()
plt.tight_layout()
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
fast = time.time() - t0

t0 = time.time()
slow = np.stack([roi.roi_voxels(vol.data, labels, k).mean(0) for k in range(1, 41)])
slow_all = (time.time() - t0) * N_ROIS / 40
print(f"roi_means: {M.shape} in {fast:.2f} s; one parcel at a time: about {slow_all:.1f} s")
print("same values:", np.allclose(slow, M[:40], atol=1e-5))

fig, ax = plt.subplots(figsize=(6, 2))
ax.barh(["one pass", "parcel by parcel"], [fast, slow_all], color=["tab:green", "tab:red"])
ax.set_xlabel("seconds for all parcels")
plt.show()
'''),
    md("""
Sorted by network, the region means of the whole film form a carpet plot of the cortex. The
coloured strip on the left marks the networks; below it, the mean of each network.
"""),
    code('''
Z = runs.zscore(M)
idx, sorted_nets = plotting.network_order(table["network"])
fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
plotting.carpet(Z[idx], ax=axes[0], tr=TR, groups=sorted_nets, group_colours=colours,
                title="region means, sorted by network")
axes[0].set_ylabel("parcel")
for net in colours:
    rows = (table["network"] == net).to_numpy()
    axes[1].plot(t, np.nanmean(Z[rows], 0), color=colours[net], label=net, lw=1.5)
axes[1].legend(ncol=4, fontsize=8)
axes[1].set_ylabel("network mean (z)")
axes[1].set_xlabel("time (s)")
plt.show()
'''),
    md("""
## Region by region, and time by time

Two views of the same `(n_regions, T)` matrix. Correlating rows gives functional connectivity:
which regions rise and fall together over the film. Correlating columns gives the time by time
matrix: which moments of the film look alike across the cortex. Blocks along its diagonal are
stretches of stable patterns, which later notebooks segment into states.
"""),
    code('''
fc = np.corrcoef(Z)
names, blocks = plotting.block_means(fc, table["network"])

fig, axes = plt.subplots(1, 3, figsize=(17, 5), gridspec_kw={"width_ratios": [1.1, 0.8, 1.1]})
plotting.matrix_by_network(fc, table["network"], ax=axes[0], colours=colours,
                           title="region by region r", label="r")
im = axes[1].imshow(blocks, cmap="RdBu_r", vmin=-0.6, vmax=0.6)
axes[1].set_xticks(range(len(names)))
axes[1].set_xticklabels(names, rotation=90, fontsize=8)
axes[1].set_yticks(range(len(names)))
axes[1].set_yticklabels(names, fontsize=8)
axes[1].set_title("mean r within and between networks", loc="left", fontsize=10)
plt.colorbar(im, ax=axes[1], fraction=0.04)
im = axes[2].imshow(np.corrcoef(Z.T), cmap="RdBu_r", vmin=-1, vmax=1,
                    extent=[0, t[-1] + TR, t[-1] + TR, 0])
axes[2].set_xlabel("time (s)")
axes[2].set_ylabel("time (s)")
axes[2].set_title("time by time r", loc="left", fontsize=10)
plt.colorbar(im, ax=axes[2], fraction=0.04)
plt.tight_layout()
plt.show()
'''),
    md("""
## Regions without data

A parcel can have no voxels with signal, for example when it falls outside the field of view.
Its row is then NaN: nothing is filled in, so the gap stays visible. Some older code filled such
rows with small random noise, which then shows up as weak, spurious correlations.

Here one parcel is emptied on purpose to show what happens downstream: its row is grey in the
carpet and its row and column are grey in the correlation matrix.
"""),
    code('''
data = vol.data.copy()
EMPTY = 5
data[labels == EMPTY] = 0
M_gap = roi.roi_means(data, labels, N_ROIS)
print("voxels with signal in parcels 4 to 6:", roi.roi_voxel_counts(data, labels, N_ROIS)[3:6])
print("NaN rows:", np.flatnonzero(~runs.valid_rows(M_gap)) + 1, "(parcel numbers)")

Z_gap = runs.zscore(M_gap)
ok = runs.valid_rows(Z_gap)
fc_gap = np.full((N_ROIS, N_ROIS), np.nan)
fc_gap[np.ix_(ok, ok)] = np.corrcoef(Z_gap[ok])

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
plotting.carpet(Z_gap[:20], ax=axes[0], tr=TR, title="first 20 parcels: parcel 5 has no data")
im = axes[1].imshow(fc_gap[:20, :20], cmap=plotting.cmap_with_nan("RdBu_r"), vmin=-1, vmax=1)
axes[1].set_title("its correlations stay empty", loc="left", fontsize=10)
plt.colorbar(im, ax=axes[1])
plt.show()
'''),
    md("""
Every function in the series keeps NaN rows in place, so row `k - 1` stays parcel `k`.
z-scoring keeps them NaN; for a correlation matrix, select the valid rows and put the result
back at their positions, as above.

Filling the gap with noise instead hides it, and adds correlations that look like data:
"""),
    code('''
rng = np.random.default_rng(0)
filled = M_gap.copy()
filled[EMPTY - 1] = rng.normal(size=M_gap.shape[1]) * 0.01
r_filled = np.corrcoef(runs.zscore(filled))[EMPTY - 1]
r_filled[EMPTY - 1] = np.nan
fig, ax = plt.subplots(figsize=(8, 3))
ax.hist(r_filled[np.isfinite(r_filled)], bins=40, color="tab:red", alpha=0.7)
ax.set_xlabel("r of the noise-filled parcel with every other parcel")
ax.set_ylabel("parcels")
ax.set_title(f"noise filling: |r| up to {np.nanmax(np.abs(r_filled)):.2f} from nothing", loc="left")
plt.show()
'''),
    md("""
## Runs

Data from several runs can be kept as a list of arrays or concatenated with `edges`, the
`[start, stop)` of each run. Anything that works along time takes the edges, so that it never
mixes runs. Here the two Pixar participants stand in for two runs. z-scoring across the
concatenation leaves the difference in mean between runs in the data; z-scoring per run
removes it.
"""),
    code('''
per_run = []
for path in pixar["bold"]:
    v = nifti.load(path)
    per_run.append(roi.roi_means(v.data, atlas.to_data_grid(schaefer, v), N_ROIS))

data, edges = runs.concat(per_run)
print("concatenated:", data.shape, "edges:", edges.tolist())
print("run of timepoints 0, 167, 168, 335:", runs.run_index(edges)[[0, 167, 168, 335]])

across = runs.zscore(data)                # one mean and SD for both runs
within = runs.zscore(data, edges)         # each run on its own
fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
axes[0].plot(data[0], color="0.3")
axes[0].set_title(f"{table.loc[0, 'short_name']}, raw", loc="left", fontsize=10)
axes[1].plot(across[0], color="tab:orange")
axes[1].set_title("z-scored across runs: the step between runs stays", loc="left", fontsize=10)
axes[2].plot(within[0], color="tab:blue")
axes[2].set_title("z-scored within each run", loc="left", fontsize=10)
for ax in axes:
    for a, _ in edges[1:]:
        ax.axvline(a, color="k", ls="--")
axes[2].set_xlabel("time (TR)")
plt.tight_layout()
plt.show()
'''),
    code('''
fig, ax = plt.subplots(figsize=(12, 4))
plotting.carpet(within, ax=ax, edges=edges, title="two runs, z-scored per run")
ax.set_ylabel("parcel")
plt.show()

back = runs.split(within, edges)
print("split again:", [b.shape for b in back])
'''),
    md("""
## Two people, one film

Because both participants watched the same film, their region time series can be compared
directly: a region that follows the film will rise and fall at the same moments in both. This
is the idea behind inter-subject correlation, which a later notebook treats properly, with
nulls; here it is just the correlation per region.
"""),
    code('''
a, b = back
r_pair = np.array([np.corrcoef(a[i], b[i])[0, 1] for i in range(N_ROIS)])
best = int(np.nanargmax(r_pair))

fig = plt.figure(figsize=(14, 7))
ax1 = fig.add_subplot(2, 2, 1)
ax1.plot(t, a[best], label="participant 1")
ax1.plot(t, b[best], label="participant 2")
ax1.set_title(f"{table.loc[best, 'short_name']}: r = {r_pair[best]:.2f}", loc="left", fontsize=10)
ax1.set_xlabel("time (s)")
ax1.legend(fontsize=8)
ax2 = fig.add_subplot(2, 2, 2)
plotting.network_bars(r_pair, table["network"], ax=ax2, colours=colours,
                      title="r between the two participants, per network", xlabel="r")
ax3 = fig.add_subplot(2, 1, 2)
surface.plot_parcels(r_pair, ax=ax3, cmap="RdBu_r", vmin=-0.7, vmax=0.7, label="r",
                     title="r between the two participants, per parcel")
plt.tight_layout()
plt.show()
'''),
    md("""
## Back into a volume

`roi.values_to_volume` paints one value per parcel into the label volume, for saving as a NIfTI
file. For figures, notebook 05 paints parcel values straight onto the cortical surface, which is
more accurate than going through a volume.
"""),
    code('''
vol_map = roi.values_to_volume(r_pair, labels)
nifti.save(vol_map, vol.affine, datasets.data_dir() / "results" / "pair_r.nii.gz")
fig, ax = plt.subplots(figsize=(13, 2.8))
_, im = plotting.montage(vol.data.mean(-1), n_slices=8, overlay=vol_map, overlay_cmap="RdBu_r",
                         overlay_vmin=-0.7, overlay_vmax=0.7, overlay_alpha=1, ax=ax,
                         title="the same values in the volume")
plt.colorbar(im, ax=ax, fraction=0.02)
plt.show()
'''),
    md("""
## Searchlights

A searchlight analysis repeats an analysis in a small sphere around every voxel.
`roi.searchlight_indices` gives the neighbours of every voxel in a mask once, as indices into
the `(n_voxels, T)` matrix, so the analysis loop is plain indexing. The example asks how well
each voxel's time series agrees with its neighbours'.
"""),
    code('''
cortex = (labels > 0) & roi.has_signal(vol.data)
X = nifti.to_2d(vol.data, cortex)
neighbours = roi.searchlight_indices(cortex, radius_vox=2)
sizes = np.array([len(n) for n in neighbours])
print(len(neighbours), "searchlights; voxels per sphere: median", int(np.median(sizes)))

Xz = runs.zscore(X)
local = np.array([np.mean(Xz[n] @ Xz[i]) / X.shape[1] for i, n in enumerate(neighbours)])

fig, axes = plt.subplots(1, 2, figsize=(13, 3.5), gridspec_kw={"width_ratios": [1, 3]})
axes[0].hist(sizes, bins=range(1, sizes.max() + 2), color="0.4")
axes[0].set_xlabel("voxels in a sphere")
axes[0].set_title("edge voxels have fewer neighbours", loc="left", fontsize=10)
_, im = plotting.montage(vol.data.mean(-1), n_slices=6, overlay=nifti.from_2d(local, cortex),
                         overlay_cmap="viridis", overlay_vmin=0, overlay_vmax=0.6,
                         overlay_alpha=1, ax=axes[1], title="mean r with neighbours")
plt.colorbar(im, ax=axes[1], fraction=0.02)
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
then project that volume onto the surface. This notebook measures what that costs, shows where
it goes wrong, then draws both kinds of map in several ways.
"""),
    code(SETUP),
    md("## Configuration"),
    code('''
from fmri_basics import atlas, datasets, nifti, plotting, roi, runs, surface

N_ROIS, NETWORKS = 400, 7
pixar = datasets.pixar(n_subjects=1)
TR = pixar["tr"]
vol = nifti.load(pixar["bold"][0])
schaefer, table = atlas.fetch_schaefer(N_ROIS, NETWORKS)
labels = atlas.to_data_grid(schaefer, vol)
M = runs.zscore(roi.roi_means(vol.data, labels, N_ROIS))
colours = surface.network_colours(N_ROIS, NETWORKS)
'''),
    md("""
## Why not project the volume

`surface.volume_parcel_mismatch` projects the volumetric atlas onto the fsaverage surface with
nilearn's `vol_to_surf` and marks every cortical vertex that gets a different parcel from the
annotation file. The volume and the surface versions of the atlas were drawn separately, and a
ribbon of voxels does not fall cleanly onto a mesh, so they disagree on a large share of
vertices. The first call downloads fsaverage and the annotation files.
"""),
    code('''
mismatch = surface.volume_parcel_mismatch(schaefer.data, schaefer.affine, N_ROIS, NETWORKS)
allv = np.concatenate([mismatch["left"], mismatch["right"]])
print(f"vertices with the right parcel through vol_to_surf: {1 - np.nanmean(allv):.1%}")

fig, ax = plt.subplots(figsize=(9, 4))
surface.plot_vertices(mismatch, ax=ax, cmap="Reds", vmin=0, vmax=1.5, colorbar=False,
                      title="red: vertices given the wrong parcel (or none) by the shortcut")
plt.show()
'''),
    md("""
The errors are not random: they sit along parcel borders and in deep folds, where the cortical
ribbon is thin compared with a voxel. Per parcel, and per network:
"""),
    code('''
truth = surface.surface_labels(N_ROIS, NETWORKS)
lab = np.concatenate([truth["left"], truth["right"]])
wrong_share = np.array([np.nanmean(allv[lab == k]) for k in range(1, N_ROIS + 1)])

fig = plt.figure(figsize=(14, 4))
ax1 = fig.add_subplot(1, 2, 1)
surface.plot_parcels(wrong_share, ax=ax1, cmap="Reds", vmin=0, vmax=0.6,
                     title="share of each parcel's vertices that are wrong", label="share")
ax2 = fig.add_subplot(1, 2, 2)
plotting.network_bars(wrong_share, table["network"], ax=ax2, colours=colours,
                      title="per network", xlabel="share of vertices wrong")
plt.tight_layout()
plt.show()
'''),
    md("""
What it looks like in a real map: the same parcel values (the signal at one TR) drawn both
ways. The shortcut leaks values across borders and leaves holes.
"""),
    code('''
proj = surface.projected_labels(schaefer.data, schaefer.affine)
values = M[:, 50]
shortcut = {h: np.where((proj[h] > 0) & (proj[h] <= N_ROIS), values[np.clip(proj[h] - 1, 0, N_ROIS - 1)],
                        np.nan) for h in ("left", "right")}
fig, axes = plt.subplots(1, 2, figsize=(16, 4))
surface.plot_vertices(shortcut, ax=axes[0], vmin=-2.5, vmax=2.5, title="shortcut: volume projected")
surface.plot_parcels(values, ax=axes[1], vmin=-2.5, vmax=2.5, title="annotation route")
plt.show()
'''),
    md("""
So about three in ten vertices would show another parcel's value, or none. Parcel maps in this
series therefore always go through the annotation files.

## Parcel maps

`surface.plot_parcels` takes one value per parcel. The first call rasterises the four views and
caches them; later maps are quick. NaN parcels and the medial wall show the grey anatomy, and
thin dark lines mark the parcel borders (switch them off with `borders=False`).
"""),
    code('''
fig, axes = plt.subplots(1, 2, figsize=(16, 4))
surface.plot_parcels(M[:, 50], ax=axes[0], title="TR 50, with borders", label="z")
surface.plot_parcels(M[:, 50], ax=axes[1], title="without borders", label="z", borders=False)
plt.show()
'''),
    md("""
Drawing is a lookup per pixel, so many brains fit in one figure: here the film every 40 s.
"""),
    code('''
fig, axes = plt.subplots(2, 4, figsize=(17, 6))
for ax, tr in zip(axes.ravel(), range(0, 160, 20)):
    surface.plot_parcels(M[:, tr], ax=ax, vmin=-2.5, vmax=2.5, title=f"{tr * TR:.0f} s",
                         colorbar=False, height=200)
plt.tight_layout()
plt.show()
'''),
    md("""
## Colour choices

A diverging map with a symmetric range suits values with a meaningful zero (z, r, differences);
a sequential map suits values that only go one way (variance, counts). Thresholding hides small
values by setting them to NaN.
"""),
    code('''
sd = np.nanstd(roi.roi_means(vol.data, labels, N_ROIS), axis=1)
thresholded = np.where(np.abs(M[:, 50]) > 1.5, M[:, 50], np.nan)
fig, axes = plt.subplots(1, 3, figsize=(20, 4))
surface.plot_parcels(M[:, 50], ax=axes[0], cmap="RdBu_r", title="diverging (z at TR 50)")
surface.plot_parcels(sd, ax=axes[1], cmap="viridis", vmin=0, title="sequential (SD of each parcel)")
surface.plot_parcels(thresholded, ax=axes[2], cmap="RdBu_r", vmin=-2.5, vmax=2.5,
                     title="thresholded at |z| > 1.5")
plt.show()
'''),
    md("## Networks and parcel numbers"),
    code('''
from matplotlib.colors import ListedColormap
net_names = list(colours)
net_id = np.array([net_names.index(n) for n in table["network"]], float)
fig, axes = plt.subplots(1, 2, figsize=(16, 4))
surface.plot_parcels(net_id, ax=axes[0], cmap=ListedColormap([colours[n] for n in net_names]),
                     vmin=-0.5, vmax=len(net_names) - 0.5, colorbar=False,
                     title="Yeo 7 networks: " + ", ".join(net_names))
surface.plot_parcels(np.arange(1, N_ROIS + 1, dtype=float), ax=axes[1], cmap="nipy_spectral",
                     vmin=1, vmax=N_ROIS, title="parcel number (left 1 to 200, right 201 to 400)")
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
cortex = (labels > 0) & roi.has_signal(vol.data)
X = nifti.to_2d(vol.data, cortex)
voxel_sd = nifti.from_2d(X.std(axis=1), cortex)
voxel_tsnr = nifti.from_2d(X.mean(axis=1) / X.std(axis=1), cortex)
fig, axes = plt.subplots(1, 2, figsize=(16, 4))
surface.plot_vertices(surface.volume_to_vertices(voxel_sd, vol.affine), ax=axes[0], cmap="viridis",
                      vmin=0, vmax=np.nanpercentile(voxel_sd, 99), title="voxel SD over time", label="SD")
surface.plot_vertices(surface.volume_to_vertices(voxel_tsnr, vol.affine), ax=axes[1], cmap="magma",
                      vmin=0, vmax=np.nanpercentile(voxel_tsnr, 99), title="temporal SNR", label="tSNR")
plt.show()
'''),
    md("""
A voxel map and its parcel average side by side: the parcel map is the voxel map smoothed
within parcels.
"""),
    code('''
parcel_tsnr = np.array([np.nanmean(voxel_tsnr[labels == k]) for k in range(1, N_ROIS + 1)])
fig, axes = plt.subplots(1, 2, figsize=(16, 4))
lim = np.nanpercentile(voxel_tsnr, 99)
surface.plot_vertices(surface.volume_to_vertices(voxel_tsnr, vol.affine), ax=axes[0], cmap="magma",
                      vmin=0, vmax=lim, title="tSNR per voxel")
surface.plot_parcels(parcel_tsnr, ax=axes[1], cmap="magma", vmin=0, vmax=lim,
                     title="tSNR averaged within parcels")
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
