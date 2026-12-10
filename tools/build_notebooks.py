"""Write the tutorial notebooks from the cell lists below.

    python tools/build_notebooks.py            # writes notebooks/*.ipynb (no outputs)

Notebooks are committed without outputs, so that nothing from the machine that ran them (paths,
user names) ends up in the repository. Run them in Colab, or locally with
``tools/run_notebooks.py`` to check that they still run top to bottom.

Before the first use of each package function in a notebook, ``write`` adds a cell that shows
its code with ``fmri_basics.show``, so readers see what they are calling. Analysis functions are
shown open; plotting, download and surface-drawing helpers are collapsed to one line.

Dora gives feedback by editing the built notebooks in Colab. Each notebook carries a hash of the
cells as built, so this script refuses to overwrite a notebook that was edited since; read the
edits with ``tools/notebook_edits.py``, carry them into the cell lists here, then rebuild with
``--force``.

Writing in the markdown cells follows Dora's voice (see the repository's CLAUDE.md): British
English, "we" for what we do together, "you" for the reader, "I" for his own judgements; no em
dashes, no colons that set up an elaboration, no forced contrasts, no numbered references to
other notebooks (refer to them by title). Paragraphs may be wrapped here for readability; ``md``
joins them so that every paragraph is a single line in the notebook.
"""
import hashlib
import re
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
REPO = "drgzkr/fmri-basics"
BRANCH = "toolkit-basics"

_BLOCK = re.compile(r"^\s*([-*|#>]|\d+\.\s|```|\[!\[)")


def unwrap(text: str) -> str:
    """Join wrapped lines into one line per paragraph, leaving headings, lists, tables, quotes,
    code fences and badges as they are."""
    out, para = [], []
    for line in text.strip("\n").splitlines():
        if not line.strip() or _BLOCK.match(line):
            if para:
                out.append(" ".join(para))
                para = []
            out.append(line)
        elif out and _BLOCK.match(out[-1]) and out[-1].lstrip().startswith(("-", "*")) and line.startswith("  "):
            out[-1] += " " + line.strip()        # continuation of a bullet
        else:
            para.append(line.strip())
    if para:
        out.append(" ".join(para))
    return "\n".join(out)


def md(s):
    return nbf.v4.new_markdown_cell(unwrap(s))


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

from fmri_basics import show

import numpy as np
import matplotlib.pyplot as plt
'''

SHOW_NOTE = """
Before we use a function from the package for the first time, a cell shows its code, so you can see what you are calling. The plotting and download helpers are folded into one line, which you can click to open. Every function takes and returns plain numpy arrays and DataFrames, so to adapt one to your own aim you can copy its code into a cell, change it, and call your version instead.
"""

DRIVE = '''
# Optional, Colab only. Keeps downloads on Google Drive so they survive the session.
KEEP_ON_DRIVE = False

import os
if KEEP_ON_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    os.environ["FMRI_BASICS_DATA"] = "/content/drive/MyDrive/fmri_basics_data"
'''


MODULES = ("runs", "nifti", "atlas", "roi", "surface", "plotting", "datasets")
_CALL = re.compile(r"\b(" + "|".join(MODULES) + r")\.([A-Za-z]\w*)\s*\(")
_FOLDED_MODULES = {"plotting", "datasets"}
_FOLDED_PREFIXES = ("plot_", "render", "network_colours")


def _is_function(module, name):
    import importlib
    obj = getattr(importlib.import_module(f"fmri_basics.{module}"), name, None)
    return callable(obj) and getattr(obj, "__module__", "").startswith("fmri_basics")


def _show_cell(calls):
    open_ = [f"{m}.{n}" for m, n in calls if not (m in _FOLDED_MODULES or n.startswith(_FOLDED_PREFIXES))]
    folded = [f"{m}.{n}" for m, n in calls if f"{m}.{n}" not in open_]
    lines = []
    if open_:
        lines.append(f"show({', '.join(open_)})")
    if folded:
        lines.append(f"show({', '.join(folded)}, collapsed=True)")
    return nbf.v4.new_code_cell("\n".join(lines))


def with_code_shown(cells):
    """Insert a ``show`` cell before the first use of each package function (after it, when the
    same cell imports the module), and the note that explains these cells after the setup."""
    out, seen = [], set()
    for cell in cells:
        if cell.cell_type != "code" or cell.source in (SETUP.strip("\n"), DRIVE.strip("\n")):
            out.append(cell)
            if cell.cell_type == "code" and cell.source == SETUP.strip("\n"):
                out.append(md(SHOW_NOTE))
            continue
        new = []
        for m, n in _CALL.findall(cell.source):
            if (m, n) not in seen and _is_function(m, n):
                seen.add((m, n))
                new.append((m, n))
        if not new:
            out.append(cell)
        elif "from fmri_basics import" in cell.source:
            out += [cell, _show_cell(new)]
        else:
            out += [_show_cell(new), cell]
    return out


def source_hash(nb) -> str:
    text = "\x00".join(f"{c.cell_type}:{c.source}" for c in nb.cells)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def build(name, cells):
    nb = nbf.v4.new_notebook()
    nb.cells = with_code_shown(cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["colab"] = {"provenance": []}
    nb.metadata["fmri_basics"] = {"built_hash": source_hash(nb)}
    return nb


def edited_since_build(nb) -> bool:
    """True when a notebook's cells differ from the ones it was built with."""
    return nb.metadata.get("fmri_basics", {}).get("built_hash") != source_hash(nb)


def write(name, cells, force=False):
    nb = build(name, cells)
    path = ROOT / "notebooks" / f"{name}.ipynb"
    if path.exists() and not force:
        old = nbf.read(path, as_version=4)
        if edited_since_build(old) and source_hash(old) != source_hash(nb):
            print(f"kept  {path.relative_to(ROOT)}: edited since it was built "
                  "(see tools/notebook_edits.py; --force overwrites)")
            return
    nbf.write(nb, path)
    print("wrote", path.relative_to(ROOT))


NOTEBOOKS = {}   # name -> cell list, filled at the end of this file


# ------------------------------------------------------------------------------------------------
NB00 = [
    md(f"""
# Getting the data

{badge("00_getting_the_data")}

Every notebook in this series runs on open data that it downloads itself, so we start with the data. Here we look at where open naturalistic fMRI datasets live, how to fetch only the files you need, and how to keep them between Colab sessions. None of it needs an account.

**Contents**
- Where the data lives
- Keeping downloads in Colab
- The Pixar movie data, with a first look
- Narratives, over plain HTTP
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

Data that is already preprocessed and in MNI space is the easiest place to start, because an atlas in MNI space then applies to it directly. Raw data would first have to go through fMRIPrep, which this series does not cover.

The datasets differ a lot in how much of a person's brain activity they capture. The lengths below are approximate, per participant.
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

Colab forgets its files when the session ends. If you mount Google Drive and point the download folder there, everything is still there next time. On your own computer, files go to `~/fmri_basics_data` unless the environment variable `FMRI_BASICS_DATA` says otherwise.
"""),
    code(DRIVE),
    code('''
from fmri_basics import datasets
print("Downloads go to:", datasets.data_dir().name)
'''),
    md("""
## The Pixar movie data

nilearn ships a small sample of the Richardson et al. (2018) data, in which children and adults watched Pixar's "Partly Cloudy". It is already preprocessed with fMRIPrep and in MNI space, so we can use it straight away, and one participant is only about 6 MB.

The TR is 2 s. The file headers say 1, with no units, which is wrong; `datasets.pixar` returns the right value, and the notebook on NIfTI files shows how to catch this kind of problem.
"""),
    code('''
pixar = datasets.pixar(n_subjects=1)
print("BOLD file:", pixar["bold"][0].split("/")[-1])
print("TR:", pixar["tr"], "s")
'''),
    md("""
### A first look

Before any analysis, I like to take three quick looks at a new scan. The mean image tells us whether there is a brain and whether it is the right way up, the average signal over time shows any sudden jumps, and the head motion that fMRIPrep estimated (it comes with the data, in a table of 'confound regressors') shows whether those jumps line up with movement.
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
print(f"{(conf['framewise_displacement'] > 0.5).sum()} volumes move more than 0.5 mm")
'''),
    md("""
## Narratives

The Narratives collection (Nastase et al., 2021) has hundreds of people listening to spoken stories, preprocessed and in MNI space, and the files come straight from a public Amazon S3 bucket. One scan is 100 to 200 MB, so the download takes a while. You can switch the cell off with `GET_NARRATIVES = False`. It also plots the mean image and the mean signal.
"""),
    code('''
GET_NARRATIVES = True

if GET_NARRATIVES:
    story = datasets.narratives(sub="sub-151", task="sherlock")
    sv = nifti.load(story["bold"])
    print(story["bold"].name, sv.data.shape, "TR", story["tr"], "s")
    fig, axes = plt.subplots(2, 1, figsize=(12, 5))
    plotting.montage(sv.data.mean(-1), ax=axes[0], title="Narratives, mean image")
    axes[1].plot(np.arange(sv.n_timepoints) * story["tr"], sv.data[nifti.brain_mask(sv.data)].mean(0))
    axes[1].set_xlabel("time (s)")
    plt.show()
'''),
    md("""
## Any OpenNeuro dataset, file by file

OpenNeuro keeps every dataset in a public S3 bucket, which we can list and download one file at a time. Here we list the files of the first StudyForrest participant's movie session. The listing is quick, but the BOLD runs are large, so we only download a small file. The listing gives the size of each file as stored, which for `.gz` files is the zipped size. A gzip file ends with its unzipped size, so `datasets.gunzipped_size` reads only those last four bytes, and we get the size each file will take once loaded without downloading it.
"""),
    code('''
files = datasets.openneuro_files("ds000113", "sub-01/ses-movie/func/")
sizes = pd.DataFrame(files, columns=["path", "bytes"])
sizes["MB"] = sizes["bytes"] / 1e6
sizes["kind"] = sizes["path"].str.extract(r"_(bold|events|defacemask|physio|recording-[a-z]+)")[0]
sizes["run"] = sizes["path"].str.extract(r"run-(\\d)")[0]
print(len(sizes), "files,", f"{sizes['MB'].sum() / 1000:.1f} GB in total")
zipped = sizes["path"].str.endswith(".gz")
sizes["unzipped MB"] = sizes["MB"]
sizes.loc[zipped, "unzipped MB"] = [datasets.gunzipped_size(datasets.openneuro_url("ds000113", p)) / 1e6
                                    for p in sizes.loc[zipped, "path"]]
print(f"{sizes['unzipped MB'].sum() / 1000:.1f} GB once unzipped")
sizes.groupby("kind")[["MB", "unzipped MB"]].sum().round(1)
'''),
    code('''
bold = sizes[sizes["path"].str.endswith("bold.nii.gz")]
fig, ax = plt.subplots(figsize=(8, 3))
x = np.arange(len(bold))
ax.bar(x - 0.2, bold["MB"], width=0.4, color="tab:green", label="zipped")
ax.bar(x + 0.2, bold["unzipped MB"], width=0.4, color="tab:olive", label="unzipped")
ax.set_xticks(x, bold["run"])
ax.legend(fontsize=8)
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

Many large datasets are distributed with [DataLad](https://www.datalad.org), which works on top of git and git-annex. Cloning a dataset fetches only its file tree, and `datalad get` then fetches the content of the files you ask for. This suits naturalistic data well, since you often need a few runs of a few participants out of terabytes.

In Colab, DataLad needs git-annex, which pip cannot install. The [datalad-installer](https://github.com/datalad/datalad-installer) route below follows the DataLad knowledge base (KBI0020). It takes a minute or two and has to be rerun after every runtime restart. It is switched off by default, and I have not tested it in Colab yet.

**StudyForrest.** Every OpenNeuro dataset is also a DataLad dataset on GitHub (`OpenNeuroDatasets/<id>`). The StudyForrest team also distributes BOLD data aligned to each participant's own template on GIN (`gin.g-node.org/studyforrest/aligned-mri`); those data are not in MNI space.

**CNeuroMod.** The Courtois NeuroMod data is distributed through DataLad. Three participants (sub-01, sub-03 and sub-05) share their data openly through the CONP portal, and the full databank needs a data access request and an agreement between institutions. The project's [access page](https://courtois-neuromod-docs.readthedocs.io/en/latest/ACCESS.html) has the current instructions.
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

In *NIfTI files as numpy arrays* we open the Pixar file and turn it into numpy arrays.
"""),
]

# ------------------------------------------------------------------------------------------------
NB01 = [
    md(f"""
# NIfTI files as numpy arrays

{badge("01_nifti_as_numpy")}

A NIfTI file is a 3-D or 4-D array plus a header. Everything in this series works on the array directly with numpy, and nibabel only reads and writes the files. In this notebook we cover:

- reading the header without loading the data, and checking it
- loading the data and the 'affine', which maps voxel indices to millimetres
- masks, and going from a 4-D volume to a voxels by time matrix and back
- first summaries (carpet plots, temporal SNR and the global signal)
- writing a result back to a NIfTI file

One convention holds for the whole series. Arrays are **features by time**, `(n_features, T)`, so voxels, parcels or networks are in the rows and timepoints in the columns.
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

The header describes what is in the file before any data is read, such as the shape, the voxel size, the TR and the data type. It is worth checking against the dataset's documentation. Here the header gives a TR of 1 s, where the dataset description says 2 s.
"""),
    code('''
for key, value in nifti.header_summary(BOLD).items():
    print(f"{key:>18}: {value}")
'''),
    md("""
A wrong TR halves every duration, and anything built on seconds, such as the haemodynamic response function (HRF), ends up in the wrong place. Below, the same canonical HRF is placed on the volumes once with the header's TR and once with the true one.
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

`nifti.load` reads the data into memory as float32, which takes half the memory of float64 and is precise enough for BOLD, and returns it together with the affine and the header's TR.
"""),
    code('''
vol = nifti.load(BOLD)
vol.tr = TR               # replace the wrong header value
print("data:", vol.data.shape, vol.data.dtype, f"{vol.data.nbytes / 1e6:.0f} MB")
print("affine:\\n", np.round(vol.affine, 1))
'''),
    md("""
The affine maps voxel indices `(i, j, k)` to millimetre coordinates `(x, y, z)` in MNI space, as `xyz = affine[:3, :3] @ ijk + affine[:3, 3]`. Its diagonal tells us the voxels are 4 mm wide. Going the other way, with the inverse of the affine, we can find the voxel nearest to MNI (0, 0, 0), which the crosshair below marks.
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

The values of one voxel across the volumes are its time series. Voxels in the brain and in the background behave differently, so we plot a few of each.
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

Most analyses work on a `(n_voxels, T)` matrix, so we need to pull the voxels we want out of the 4-D volume. A boolean mask picks them, `nifti.to_2d` pulls them out, and `nifti.from_2d` puts any per-voxel result back into a volume. A quick mask keeps the bright voxels (mean signal above a fifth of the near-maximum), which separates brain from background in BOLD data in scanner units. For z-scored data, where the mean is zero everywhere, an atlas makes a better mask (see *Atlases*).

The histogram shows why the threshold works, since background and brain voxels form two separate groups.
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

With voxels in the rows and time in the columns, the whole scan fits in one image, which is called a 'carpet plot'. Each row is z-scored, so the image shows when voxels go up or down together. Vertical stripes are moments when the whole brain changes at once, often because of head motion, so we plot the motion trace underneath for comparison.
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

Any value computed per voxel goes back into the volume with `nifti.from_2d`. We look at three common ones. The standard deviation over time shows where the signal fluctuates most, the 'temporal signal-to-noise ratio' (tSNR, the mean divided by the SD) flags noisy or dropped-out regions with low values, and the correlation of each voxel with the global signal shows how much of its activity is shared with the whole brain.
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
    md("""
## Writing a result

`nifti.save` writes any 3-D or 4-D array with the affine of the data, and reading it back gives the same values.
"""),
    code('''
sd_volume = nifti.from_2d(X.std(axis=1), mask)
out = nifti.save(sd_volume, vol.affine, datasets.data_dir() / "results" / "voxel_sd.nii.gz")
check = nifti.load(out)
print("saved", out.name, check.data.shape, "| identical after reading back:",
      np.allclose(check.data[mask], sd_volume[mask]))
'''),
    md("""
## Coordinates

`nifti.voxel_coordinates` gives the millimetre position of every voxel in a mask, which we will need for distances, searchlights and plots. Seen from above and from the side, the mask voxels trace the outline of the brain.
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
    md("""
In *Atlases* we put a parcellation on the same grid as these data.
"""),
]

# ------------------------------------------------------------------------------------------------
NB02 = [
    md(f"""
# Atlases

{badge("02_atlases")}

In this series an atlas is an integer volume, with 0 outside any parcel and `k` inside parcel `k`. Parcel `k` is row `k - 1` of every parcel-level array, and row `k - 1` of the parcel table. In this notebook we cover:

- fetching the Schaefer 2018 atlas and its parcel table
- putting the atlas on the grid of the data, by nearest neighbour through the two affines
- parcel sizes, and what a coarser grid does to them
- networks, in the volume and on the surface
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

The parcel table is a pandas DataFrame with one row per parcel. Each parcel's label carries its hemisphere and network, so `7Networks_LH_Vis_1` is parcel 1 of the left visual network. We count the parcels per network and hemisphere, using the atlas's own network colours.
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

Each parcel has its own label. Drawn with a colour map that cycles, neighbouring parcels stand out from each other (the colours repeat across the brain). In the second row every voxel is coloured by its network.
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
                 title="networks (" + ", ".join(net_names) + ")")
plt.tight_layout()
plt.show()
'''),
    md("""
## On the data's grid

The atlas comes at 2 mm and the Pixar data at 4 mm, so before we can use one with the other, the labels have to be resampled onto the grid of the data. `atlas.to_data_grid` does this by nearest neighbour, so for every data voxel, the atlas voxel whose centre is nearest in millimetres gives the label. Labels cannot be interpolated (the average of parcels 3 and 5 is not parcel 4), which leaves nearest neighbour as the only sensible choice. Below is the same slice at both resolutions, and the resampled labels over the data.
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

A 4 mm voxel holds eight times the volume of a 2 mm voxel, so each parcel keeps about an eighth of its voxels on the coarser grid, and the smallest parcels are left with only a handful.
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

`atlas.network_masks` gives a boolean index over parcels for every network, which we use to average a parcel-level result within networks or to pick out a network's rows. On the cortical surface the networks look like this (*Maps on the cortical surface* explains how these maps are drawn).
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

The parcels that end up small on the 4 mm grid are mostly on the medial surface and in deep folds.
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

Every voxel with a label is in the cortex, so `labels > 0` gives a cortical mask. It does not depend on the signal, which makes little difference for raw BOLD and a large one for z-scored data. Here it is next to the intensity mask from *NIfTI files as numpy arrays*.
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
    ax=ax, title="intensity mask only (blue), both (orange), atlas only (red)")
plt.show()
print("cortical voxels:", cortex.sum(), "| of which outside the intensity mask:", (cortex & ~bright).sum())
'''),
    md("""
In *Region data* we use these labels to extract region time series.
"""),
]

# ------------------------------------------------------------------------------------------------
NB03 = [
    md(f"""
# Region data

{badge("03_region_data")}

Once the data and the labels are on the same grid, getting region data comes down to indexing. In this notebook we cover:

- the voxels of one region, as `(n_voxels, T)`, and how alike they are
- the mean time series of every region at once, as `(n_regions, T)`
- region by region and time by time correlations
- what happens to regions without data (they become NaN rows, and nothing is filled in)
- runs, kept concatenated with their edges or as a list of arrays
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

`roi.roi_voxels` returns the voxels of one parcel, leaving out voxels without signal (constant or not finite) by default. The heatmap shows every voxel over time, and the line plot shows a few voxels with their average, which is what the region mean is.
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
How alike are the voxels of one region? We look at the correlations between every pair of voxels, and compare their distribution with two other regions.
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

`roi.roi_means` averages every parcel in a single pass over the data. The loop below masks the volume once per parcel and gives the same values; it is there only to show the difference in time.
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
Sorted by network, the region means of the whole film form a carpet plot of the cortex. The coloured strip on the left marks the networks, and below it is the mean of each network over time.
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

The same `(n_regions, T)` matrix gives two different views. Correlating its rows gives 'functional connectivity', which shows which regions rise and fall together over the film. Correlating its columns gives the time by time matrix, which shows which moments of the film look alike across the cortex. Blocks along its diagonal are stretches of stable patterns, and later notebooks segment these into 'neural states'.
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

A parcel can have no voxels with signal, for example when it falls outside the field of view. Its row is then NaN. Nothing is filled in, so the gap stays visible. Some older code filled such rows with small random noise, which then shows up as weak correlations that look like data.

To see what happens downstream, we empty one parcel on purpose. Its row is grey in the carpet plot, and its row and column stay grey in the correlation matrix.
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
plotting.carpet(Z_gap[:20], ax=axes[0], tr=TR, title="first 20 parcels, with parcel 5 emptied")
im = axes[1].imshow(fc_gap[:20, :20], cmap=plotting.cmap_with_nan("RdBu_r"), vmin=-1, vmax=1)
axes[1].set_title("its correlations stay empty", loc="left", fontsize=10)
plt.colorbar(im, ax=axes[1])
plt.show()
'''),
    md("""
## Runs

Data from several runs can be kept as a list of arrays, or concatenated with `edges`, which hold the `[start, stop)` of each run. Anything that works along time takes the edges, so that it never mixes runs. Here the two Pixar participants stand in for two runs. If we z-score across the concatenated data, the difference in mean between runs stays in, and z-scoring per run removes it.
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
axes[1].set_title("z-scored across both runs (the step between them stays)", loc="left", fontsize=10)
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

Both participants watched the same film, so we can compare their region time series directly. A region that follows the film should rise and fall at the same moments in both. This is the idea behind 'inter-subject correlation', which a later notebook treats properly, with nulls; here it is simply the correlation per region.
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

`roi.values_to_volume` paints one value per parcel into the label volume, for example to save it as a NIfTI file. Below the volume we also project that volume onto the cortical surface, next to the parcel values painted straight onto the surface. The two should look alike, and where they differ the projection has sampled the wrong parcel. *Maps on the cortical surface* explains why painting parcel values directly is the more accurate of the two.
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

fig, axes = plt.subplots(2, 1, figsize=(12, 7))
surface.plot_vertices(surface.volume_to_vertices(vol_map, vol.affine), ax=axes[0], cmap="RdBu_r",
                      vmin=-0.7, vmax=0.7, label="r", title="the volume, projected onto the surface")
surface.plot_parcels(r_pair, ax=axes[1], cmap="RdBu_r", vmin=-0.7, vmax=0.7, label="r",
                     title="the parcel values, painted directly")
plt.tight_layout()
plt.show()
'''),
    md("""
## Searchlights

A 'searchlight' analysis repeats an analysis in a small sphere around every voxel. `roi.searchlight_indices` finds the neighbours of every voxel in a mask once, as indices into the `(n_voxels, T)` matrix, so the analysis loop itself is plain indexing. As an example, we ask how well each voxel's time series agrees with those of its neighbours. A searchlight map is a voxel map, so for the surface view we project it with `surface.volume_to_vertices`.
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

local_map = nifti.from_2d(local, cortex)
fig, ax = plt.subplots(figsize=(12, 3.5))
surface.plot_vertices(surface.volume_to_vertices(local_map, vol.affine), cmap="viridis",
                      vmin=0, vmax=0.6, label="r", ax=ax,
                      title="mean r with neighbours, on the surface")
plt.show()
'''),
    md("""
In *Maps on the cortical surface* we draw parcel and voxel maps on the cortex.
"""),
]

# ------------------------------------------------------------------------------------------------
NB05 = [
    md(f"""
# Maps on the cortical surface

{badge("05_surface_maps")}

There are two kinds of brain map, and they need different routes to the surface.

- **Parcel maps**, with one value per parcel, are painted through the parcellation's own surface files. Schaefer et al. released their atlas both as a volume and as 'annotation' files for the fsaverage surface.
- **Voxel maps**, with one value per voxel, are sampled from the volume onto the surface mesh.

A common shortcut treats a parcel map as a voxel map, painting it into the volumetric atlas and then projecting that volume onto the surface. In this notebook we measure what that shortcut costs and where it goes wrong, and then draw both kinds of map in several ways.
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

`surface.volume_parcel_mismatch` projects the volumetric atlas onto the fsaverage surface with nilearn's `vol_to_surf`, and marks every cortical vertex that ends up with a different parcel from the annotation file. The volume and surface versions of the atlas were drawn separately, and a ribbon of voxels does not fall cleanly onto a mesh, so the two disagree on a large share of vertices. The first call downloads fsaverage and the annotation files.
"""),
    code('''
mismatch = surface.volume_parcel_mismatch(schaefer.data, schaefer.affine, N_ROIS, NETWORKS)
allv = np.concatenate([mismatch["left"], mismatch["right"]])
print(f"vertices with the right parcel through vol_to_surf: {1 - np.nanmean(allv):.1%}")

fig, ax = plt.subplots(figsize=(9, 4))
surface.plot_vertices(mismatch, ax=ax, cmap="Reds", vmin=0, vmax=1.5, colorbar=False,
                      title="vertices the shortcut gives the wrong parcel or none (red)")
plt.show()
'''),
    md("""
The errors are not spread at random. They sit along parcel borders and in deep folds, where the cortical ribbon is thin compared with a voxel. Below is the share of wrong vertices per parcel and per network.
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
In a real map the shortcut leaks values across borders and leaves holes. Here are the same parcel values (the signal at one TR) drawn both ways.
"""),
    code('''
proj = surface.projected_labels(schaefer.data, schaefer.affine)
values = M[:, 50]
shortcut = {h: np.where((proj[h] > 0) & (proj[h] <= N_ROIS), values[np.clip(proj[h] - 1, 0, N_ROIS - 1)],
                        np.nan) for h in ("left", "right")}
fig, axes = plt.subplots(1, 2, figsize=(16, 4))
surface.plot_vertices(shortcut, ax=axes[0], vmin=-2.5, vmax=2.5, title="shortcut (volume projected)")
surface.plot_parcels(values, ax=axes[1], vmin=-2.5, vmax=2.5, title="annotation route")
plt.show()
'''),
    md("""
With the shortcut, about three in ten vertices would show another parcel's value, or none at all. For this reason, parcel maps in this series always go through the annotation files.

## Parcel maps

`surface.plot_parcels` takes one value per parcel. The first call renders the four views once and caches them, so later maps are quick. NaN parcels and the medial wall show the grey anatomy, and thin dark lines mark the parcel borders (`borders=False` switches them off).
"""),
    code('''
fig, axes = plt.subplots(1, 2, figsize=(16, 4))
surface.plot_parcels(M[:, 50], ax=axes[0], title="TR 50, with borders", label="z")
surface.plot_parcels(M[:, 50], ax=axes[1], title="without borders", label="z", borders=False)
plt.show()
'''),
    md("""
Drawing a map is a lookup per pixel, so many brains fit in one figure. Here is the film every 40 s.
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

A diverging colour map with a symmetric range suits values with a meaningful zero (z-scores, correlations, differences), and a sequential one suits values that only go one way (variances, counts). Thresholding hides small values by setting them to NaN.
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
    md("""
## Networks and parcel numbers

The networks, and the parcel numbers, which run from 1 to 200 on the left hemisphere and from 201 to 400 on the right.
"""),
    code('''
from matplotlib.colors import ListedColormap
net_names = list(colours)
net_id = np.array([net_names.index(n) for n in table["network"]], float)
fig, axes = plt.subplots(1, 2, figsize=(16, 4))
surface.plot_parcels(net_id, ax=axes[0], cmap=ListedColormap([colours[n] for n in net_names]),
                     vmin=-0.5, vmax=len(net_names) - 0.5, colorbar=False,
                     title=", ".join(net_names))
surface.plot_parcels(np.arange(1, N_ROIS + 1, dtype=float), ax=axes[1], cmap="nipy_spectral",
                     vmin=1, vmax=N_ROIS, title="parcel number (left 1 to 200, right 201 to 400)")
plt.show()
'''),
    md("""
## Voxel maps

A voxel map has no annotation to go through, so `surface.volume_to_vertices` samples it from the volume onto the pial surface with `vol_to_surf` (linear interpolation within 3 mm). The parcel problem above does not arise here, because neighbouring voxels blend into each other smoothly and carry no labels. A figure made this way should still say how it was made.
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
Side by side, a voxel map and its average within parcels show that the parcel map is the voxel map smoothed within each parcel.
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
    md("""
## Saving a figure

Every plot is an ordinary matplotlib figure, so `savefig` works as usual.
"""),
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


NOTEBOOKS.update({
    "00_getting_the_data": NB00,
    "01_nifti_as_numpy": NB01,
    "02_atlases": NB02,
    "03_region_data": NB03,
    "05_surface_maps": NB05,
})

if __name__ == "__main__":
    force = "--force" in sys.argv
    for name, cells in NOTEBOOKS.items():
        write(name, cells, force=force)
