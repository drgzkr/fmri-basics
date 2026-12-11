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


MODULES = ("runs", "nifti", "atlas", "roi", "clean", "qc", "states", "nulls", "stats", "surface", "plotting",
           "animate", "interactive", "datasets")
_CALL = re.compile(r"\b(" + "|".join(MODULES) + r")\.([A-Za-z]\w*)\s*\(")
_FOLDED_MODULES = {"plotting", "datasets", "animate", "interactive"}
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
    for i, cell in enumerate(nb.cells):      # stable ids, so a rebuild changes only what changed
        cell.id = hashlib.sha1(f"{name}:{i}:{cell.source}".encode()).hexdigest()[:8]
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
In *Cleaning and quality checks* we look at what else is in these time series besides the film, and remove what we can.
"""),
]

# ------------------------------------------------------------------------------------------------
NB04 = [
    md(f"""
# Cleaning and quality checks

{badge("04_cleaning_and_qc")}

Preprocessing with fMRIPrep aligns every volume, moves the data into a standard space and estimates a table of 'confounds', but it leaves the signal itself as it was recorded. Head motion, slow scanner drift and breathing are all still in there, and together they can account for more of the variance than the film does. In this notebook we look at what is in the signal before we remove anything, and then remove what we can estimate, one step at a time, with a figure for each step. We cover:

- head motion and framewise displacement
- how motion shows up in the signal (pattern change, DVARS, the carpet plot) and temporal SNR
- slow drifts, removed with a polynomial or a cosine basis
- confound regression, and how much variance regressors explain by chance
- why filtering and confound regression belong in one model
- band-pass filtering, and what it costs
- what filtering does to a result, and how to choose a filter or depart from the conventions
- scrubbing frames with too much motion
- doing all of this within runs
- when to z-score

We use one of the children from the Pixar data, since children move more than adults and the effects of motion are easier to see.
"""),
    code(SETUP),
    md("## Configuration"),
    code('''
import pandas as pd
from fmri_basics import atlas, clean, datasets, nifti, plotting, qc, roi, runs, surface

N_ROIS = 400
FD_THRESHOLD = 0.5    # mm, for scrubbing
CUTOFF_S = 128        # high-pass cutoff in seconds

child = datasets.pixar(n_subjects=1, age_group="child")
TR = child["tr"]
vol = nifti.load(child["bold"][0])
confounds = pd.read_csv(child["confounds"][0], sep="\\t")
schaefer, table = atlas.fetch_schaefer(N_ROIS, 7)
labels = atlas.to_data_grid(schaefer, vol)
colours = surface.network_colours(N_ROIS, 7)
idx, sorted_nets = plotting.network_order(table["network"])

M = roi.roi_means(vol.data, labels, N_ROIS)      # (400, T), raw BOLD, not yet cleaned
t = np.arange(vol.n_timepoints) * TR
print("region data:", M.shape, "| confounds:", confounds.shape)
'''),
    md("""
## Head motion

fMRIPrep estimates six motion parameters for every volume, three translations in millimetres and three rotations in radians, relative to a reference volume. 'Framewise displacement' (FD; Power et al., 2012) sums how much each of them changed since the previous volume, turning rotations into millimetres on a sphere of 50 mm, roughly the distance from the centre of the head to the cortex. `qc.framewise_displacement` computes it from the six parameters, and it matches fMRIPrep's column. The first value of a run has no previous volume, so fMRIPrep leaves it empty.
"""),
    code('''
confounds.head()
'''),
    code('''
motion = confounds[clean.MOTION]
fd = confounds["framewise_displacement"].fillna(0).to_numpy()
fd_ours = qc.framewise_displacement(motion)

fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
axes[0].plot(t, motion[["trans_x", "trans_y", "trans_z"]])
axes[0].legend(["x", "y", "z"], fontsize=8, ncol=3)
axes[0].set_ylabel("translation (mm)")
axes[1].plot(t, motion[["rot_x", "rot_y", "rot_z"]] * 180 / np.pi)
axes[1].set_ylabel("rotation (degrees)")
axes[2].plot(t, fd, color="k", label="fMRIPrep")
axes[2].plot(t, fd_ours, color="tab:orange", ls="--", label="qc.framewise_displacement")
axes[2].axhline(FD_THRESHOLD, color="tab:red", lw=1)
axes[2].set_ylabel("FD (mm)")
axes[2].set_xlabel("time (s)")
axes[2].legend(fontsize=8)
fig.suptitle("Head motion of one child during the film", x=0.12, ha="left")
plt.show()
print(f"{(fd > FD_THRESHOLD).sum()} of {len(fd)} volumes move more than {FD_THRESHOLD} mm; "
      f"largest jump {fd.max():.1f} mm")
'''),
    md("""
## Motion in the signal

Motion leaves traces in the data that we can measure without the motion parameters. 'Pattern change' is 1 minus the correlation between the brain-wide pattern at one volume and at the next, and 'DVARS' is how much the signal changes from one volume to the next on average over regions. Both are aligned with FD, so value `t` describes the step from volume `t - 1` to volume `t`. We compute both on z-scored region means, for reasons that *When to z-score* at the end of this notebook shows.

The figure below stacks FD, both measures and a 'carpet plot' of every cortical voxel (Power, 2017), sorted by network. A jump in FD comes with a vertical stripe through the carpet, as the whole brain changes at once.
"""),
    code('''
cortex = (labels > 0) & roi.has_signal(vol.data)
X = nifti.to_2d(vol.data, cortex)                  # (n_voxels, T)
voxel_net = table["network"].to_numpy()[labels[cortex] - 1]
v_order, v_nets = plotting.network_order(voxel_net)

pc = qc.pattern_change(runs.zscore(M))
dv = qc.dvars(runs.zscore(M))

fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True,
                         gridspec_kw={"height_ratios": [1, 1, 1, 4]})
axes[0].plot(t, fd, color="k")
axes[0].axhline(FD_THRESHOLD, color="tab:red", lw=1)
axes[0].set_ylabel("FD (mm)")
axes[1].plot(t, pc, color="tab:purple")
axes[1].set_ylabel("pattern\\nchange")
axes[2].plot(t, dv, color="tab:green")
axes[2].set_ylabel("DVARS")
plotting.carpet(runs.zscore(X)[v_order][::5], ax=axes[3], tr=TR, groups=v_nets[::5],
                group_colours=colours, colorbar=False)
axes[3].set_ylabel("cortical voxels")
plt.show()
'''),
    md("""
## Temporal SNR

'Temporal signal-to-noise ratio' (tSNR) divides each voxel's mean by its standard deviation over time. It is low where the signal is weak (near air and bone, as in orbitofrontal and inferior temporal cortex) or noisy, and it only makes sense on raw BOLD, since cleaning and z-scoring remove the mean. A region with low tSNR can still be analysed, but its results deserve less trust, so a tSNR map is worth showing next to a result map.
"""),
    code('''
tsnr_vox = qc.tsnr(vol.data)                       # (x, y, z)
tsnr_vox[~roi.has_signal(vol.data)] = np.nan
tsnr_parcel = qc.tsnr(M)                           # (400,), of the region means

fig, ax = plt.subplots(figsize=(13, 2.8))
_, im = plotting.montage(vol.data.mean(-1), n_slices=8, overlay=np.where(cortex, tsnr_vox, np.nan),
                         overlay_cmap="magma", overlay_vmin=0, overlay_vmax=120, overlay_alpha=1,
                         ax=ax, title="tSNR of every cortical voxel")
plt.colorbar(im, ax=ax, fraction=0.02)
plt.show()

fig = plt.figure(figsize=(14, 4))
ax1 = fig.add_subplot(1, 2, 1)
surface.plot_vertices(surface.volume_to_vertices(np.where(cortex, tsnr_vox, np.nan), vol.affine),
                      ax=ax1, cmap="magma", vmin=0, vmax=120, label="tSNR",
                      title="voxel tSNR, projected onto the surface")
ax2 = fig.add_subplot(1, 2, 2)
plotting.network_bars(tsnr_parcel, table["network"], ax=ax2, colours=colours,
                      title="tSNR of the region means, per network", xlabel="tSNR")
plt.tight_layout()
plt.show()
'''),
    md("""
## Slow drifts

The scanner's signal drifts slowly over a run, and so does the physiology. Most analyses remove everything slower than a cutoff. `clean.detrend` fits polynomials (a line, a parabola) and `clean.highpass` fits a 'discrete cosine basis', a set of cosines slower than the cutoff, which is what SPM and fMRIPrep use. With a 128 s cutoff and a 336 s run there are five cosines. Both remove the fit by least squares and keep each region's mean.
"""),
    code('''
B = clean.cosine_basis(vol.n_timepoints, TR, CUTOFF_S)      # (T, k)
P = clean.polynomial_basis(vol.n_timepoints, order=2)

fig, axes = plt.subplots(1, 2, figsize=(13, 3.5))
axes[0].plot(t, B + np.arange(B.shape[1]) * 0.25)
axes[0].set_title(f"the {B.shape[1]} cosines slower than {CUTOFF_S} s", loc="left", fontsize=10)
axes[0].set_xlabel("time (s)")
axes[0].set_yticks([])
axes[1].plot(t, P)
axes[1].legend(["linear", "quadratic"], fontsize=8)
axes[1].set_title("polynomial trends", loc="left", fontsize=10)
axes[1].set_xlabel("time (s)")
axes[1].set_yticks([])
plt.show()
'''),
    code('''
slopes = np.polyfit(t, M.T, 1)[0] / M.mean(axis=1)      # trend relative to the mean
k = int(np.argmax(np.abs(slopes)))
hp = clean.highpass(M, TR, CUTOFF_S)
lin = clean.detrend(M, order=1)
f, pow_raw = qc.power_spectrum(M, TR)
_, pow_hp = qc.power_spectrum(hp, TR)

fig, axes = plt.subplots(1, 2, figsize=(14, 4), gridspec_kw={"width_ratios": [3, 2]})
axes[0].plot(t, M[k], color="0.6", label="raw")
axes[0].plot(t, M[k] - hp[k] + M[k].mean(), color="tab:red", label=f"cosine fit ({CUTOFF_S} s)")
axes[0].plot(t, M[k] - lin[k] + M[k].mean(), color="tab:blue", ls="--", label="linear fit")
axes[0].set_title(f"{table.loc[k, 'short_name']}, the region with the steepest trend", loc="left", fontsize=10)
axes[0].set_xlabel("time (s)")
axes[0].legend(fontsize=8)
axes[1].semilogy(f, np.nanmean(pow_raw, 0), color="0.4", label="raw")
axes[1].semilogy(f, np.nanmean(pow_hp, 0), color="tab:red", label="high-passed")
axes[1].axvline(1 / CUTOFF_S, color="k", ls=":", lw=1)
axes[1].set_xlabel("frequency (Hz)")
axes[1].set_ylabel("power, mean over regions")
axes[1].legend(fontsize=8)
axes[1].set_title("the spectrum loses its slowest part", loc="left", fontsize=10)
plt.tight_layout()
plt.show()
'''),
    md("""
## Confound regression

The confounds table holds the six motion parameters, the mean signal in white matter and in cerebrospinal fluid (CSF), and 'aCompCor' components, the main components of the signal in white matter and CSF (Behzadi et al., 2007). None of these should carry the film, so whatever they explain in grey matter we treat as noise and remove. `clean.expand` adds the derivatives and squares of the motion parameters, giving the common 24-parameter motion model, and `clean.regress_out` removes what ordinary least squares fits from all of them.

Each regressor also uses up a degree of freedom. To see how much a set of regressors explains by chance, we also fit as many columns of random noise.
"""),
    code('''
conf = confounds.fillna(0)
models = {
    "24 motion": clean.expand(conf[clean.MOTION]),
}
models["+ WM and CSF"] = pd.concat([models["24 motion"], conf[["white_matter", "csf"]]], axis=1)
models["+ aCompCor"] = pd.concat([models["+ WM and CSF"], conf.filter(like="a_comp_cor")], axis=1)
rng = np.random.default_rng(0)
n_full = models["+ aCompCor"].shape[1]
models[f"{n_full} random columns"] = rng.normal(size=(M.shape[1], n_full))

r2 = {name: clean.variance_explained(M, C) for name, C in models.items()}
fig, ax = plt.subplots(figsize=(10, 3.5))
for i, vals in enumerate(r2.values()):
    ax.scatter(vals, i + rng.uniform(-0.25, 0.25, len(vals)), s=4, alpha=0.4, color="0.3")
    ax.plot([np.nanmedian(vals)] * 2, [i - 0.35, i + 0.35], color="tab:red", lw=2)
ax.set_yticks(range(len(r2)), [f"{n} ({np.shape(models[n])[1]})" for n in r2])
ax.set_xlabel("share of each region's variance explained (red, the median)")
ax.set_title("What each confound model explains, and what noise explains", loc="left")
plt.show()
'''),
    code('''
C = models["+ aCompCor"]
cleaned = clean.regress_out(M, C)
Zr, Zc = runs.zscore(M), runs.zscore(cleaned)

fig = plt.figure(figsize=(14, 4))
ax = fig.add_subplot(1, 1, 1)
surface.plot_parcels(r2["+ aCompCor"], ax=ax, cmap="viridis", vmin=0, vmax=1, label="R²",
                     title="variance the confounds explain, per region")
plt.show()

fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
plotting.carpet(Zr[idx], ax=axes[0], tr=TR, groups=sorted_nets, group_colours=colours,
                title="region means, z-scored, before confound regression")
plotting.carpet(Zc[idx], ax=axes[1], tr=TR, groups=sorted_nets, group_colours=colours,
                title="after")
plt.show()
'''),
    code('''
fc_raw, fc_clean = np.corrcoef(Zr), np.corrcoef(Zc)
iu = np.triu_indices(N_ROIS, 1)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), gridspec_kw={"width_ratios": [1, 1, 1.2]})
plotting.matrix_by_network(fc_raw, table["network"], ax=axes[0], colours=colours,
                           title="correlations before", colorbar=False)
plotting.matrix_by_network(fc_clean, table["network"], ax=axes[1], colours=colours,
                           title="after confound regression")
axes[2].hist(fc_raw[iu], bins=60, alpha=0.6, color="0.4", label=f"before, mean {fc_raw[iu].mean():.2f}")
axes[2].hist(fc_clean[iu], bins=60, alpha=0.6, color="tab:blue", label=f"after, mean {fc_clean[iu].mean():.2f}")
axes[2].set_xlabel("r between two regions")
axes[2].legend(fontsize=8)
axes[2].set_title("after regression, correlations move towards 0", loc="left", fontsize=10)
plt.tight_layout()
plt.show()

'''),
    md("""
The carpet after regression has near-empty columns at the largest jumps. The 24 motion regressors include derivatives and squares, which all spike at the same few volumes, so least squares can fit those volumes almost exactly, and what is left there is close to zero rather than clean signal. Below, DVARS no longer rises with motion and even falls, while pattern change still rises with it. Either way, the volumes with the most motion are still unlike the rest, which is one reason to remove them altogether, as we do in *Scrubbing*.
"""),
    code('''
pc_clean, dv_clean = qc.pattern_change(Zc), qc.dvars(Zc)
fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
pairs = ((pc, pc_clean, "pattern change", "tab:purple"), (dv, dv_clean, "DVARS", "tab:green"))
for row, (y_before, y_after, name, c) in enumerate(pairs):
    for col, (y, when) in enumerate(((y_before, "before"), (y_after, "after regression"))):
        ax = axes[row, col]
        ax.scatter(fd[1:], y[1:], s=12, color=c, alpha=0.7)
        ax.set_title(f"{name} {when}, r = {np.corrcoef(fd[1:], y[1:])[0, 1]:.2f}", loc="left", fontsize=10)
        ax.set_ylabel(name)
for ax in axes[1]:
    ax.set_xlabel("FD (mm)")
plt.tight_layout()
plt.show()
'''),
    md("""
## One model, not a sequence

It is tempting to clean in steps, first high-passing the data and then regressing out the confounds. The confounds still contain the slow drifts that the high-pass removed from the data, so the second step puts them back (Lindquist et al., 2019). The cure is to fit the cosine basis and the confounds together in one model, which gives exactly the same result as high-passing the confounds too. The same holds for every filter, a band-pass included.
"""),
    code('''
one_model = clean.regress_out(M, np.column_stack([C, B]))
in_steps = clean.regress_out(clean.highpass(M, TR, CUTOFF_S), C)
filtered_too = clean.regress_out(clean.highpass(M, TR, CUTOFF_S), clean.highpass(np.asarray(C, float).T, TR, CUTOFF_S).T)
print("one model and filtering the confounds too agree to",
      f"{np.nanmax(np.abs(one_model - filtered_too)):.1e}")

fig, ax = plt.subplots(figsize=(9, 4))
for x, name, c in ((M, "raw", "0.6"), (one_model, "one model", "tab:blue"), (in_steps, "high-pass, then confounds", "tab:red")):
    f, p = qc.power_spectrum(x, TR)
    ax.semilogy(f, np.nanmean(p, 0), color=c, label=name)
ax.axvspan(0, 1 / CUTOFF_S, color="0.9")
ax.set_xlabel("frequency (Hz)")
ax.set_ylabel("power, mean over regions")
ax.set_title("cleaning in steps brings the slow drifts back (grey band)", loc="left")
ax.legend(fontsize=8)
plt.show()
'''),
    md("""
## Band-pass filtering

Studies of resting-state connectivity often keep only 0.01 to 0.1 Hz, with a 'band-pass' filter. `clean.bandpass` applies a Butterworth filter forwards and backwards, so that nothing is shifted in time. A film drives the brain at more than one speed, though, and part of the response to it can be faster than 0.1 Hz. The map below shows how much of each region's variance, after confound regression, sits above 0.1 Hz, which is what a low-pass at 0.1 Hz would remove.
"""),
    code('''
from scipy.signal import butter, sosfreqz

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
sos = butter(4, [0.01, 0.1], btype="bandpass", fs=1 / TR, output="sos")
w, h = sosfreqz(sos, worN=512, fs=1 / TR)
axes[0].plot(w, np.abs(h) ** 2, color="tab:green", label="band-pass 0.01 to 0.1 Hz")
# what the cosine high-pass removes, as the share of a pure sine's power left after regression
freqs = np.linspace(0.001, 0.25, 120)
kept = [np.var(clean.highpass(np.sin(2 * np.pi * fr * t)[None], TR, CUTOFF_S)) / np.var(np.sin(2 * np.pi * fr * t)) for fr in freqs]
axes[0].plot(freqs, kept, color="tab:red", label=f"cosine high-pass, {CUTOFF_S} s")
axes[0].set_xlabel("frequency (Hz)")
axes[0].set_ylabel("share of power kept")
axes[0].legend(fontsize=8)
axes[0].set_title("what each filter keeps", loc="left", fontsize=10)

f, p = qc.power_spectrum(one_model, TR)
above = np.nansum(p[:, f > 0.1], 1) / np.nansum(p, 1)
surface.plot_parcels(above, ax=axes[1], cmap="viridis", vmin=0, vmax=np.nanpercentile(above, 98),
                     label="share", title="share of each region's power above 0.1 Hz")
plt.tight_layout()
plt.show()
print(f"median over regions: {np.nanmedian(above):.0%} of the power lies above 0.1 Hz")
'''),
    md("""
## What filtering does to a result

A filter decides which part of the signal counts as data, and that decision carries into everything we compute afterwards. The common conventions each come from a particular kind of study. The 0.01 to 0.1 Hz band comes from resting-state connectivity, where correlated slow fluctuations between regions were first described (Biswal et al., 1995) and found to sit mostly below 0.1 Hz (Cordes et al., 2001). The 128 s high-pass is SPM's default for task designs, and suits designs whose conditions alternate faster than that. Neither was chosen with a film in mind. Below we look at three consequences of filtering, for the size of chance correlations, for how alike neighbouring moments are, and for the connections we find between regions.

A filter removes variance, and with it some of the independent information in a series. Two unrelated series of noise still correlate by chance, and how far those chance correlations spread depends on how many independent samples the series hold. After a band-pass, the 168 volumes of this film behave like far fewer, so chance correlations grow, and a test that treats every volume as independent finds too many significant correlations. A null built from the data keeps whatever the filter did, as long as we build it from the filtered data. The 'phase-randomised nulls' later in this series do this, since they are series with the same power spectrum as the data and random phases.
"""),
    code('''
rng = np.random.default_rng(1)
noise = rng.normal(size=(2000, vol.n_timepoints))      # 1000 pairs of unrelated series
filters = {
    "unfiltered": noise,
    f"high-pass, {CUTOFF_S} s": clean.highpass(noise, TR, CUTOFF_S),
    "low-pass, 0.1 Hz": clean.bandpass(noise, TR, low=None, high=0.1),
    "band-pass, 0.01 to 0.1 Hz": clean.bandpass(noise, TR),
}
fig, ax = plt.subplots(figsize=(9, 4))
for (name, x), c in zip(filters.items(), ["0.3", "tab:red", "tab:orange", "tab:green"]):
    r = np.array([np.corrcoef(x[i], x[i + 1000])[0, 1] for i in range(1000)])
    bound = np.percentile(np.abs(r), 95)
    ax.hist(r, bins=50, histtype="step", lw=1.5, color=c, label=f"{name}, 95% within ±{bound:.2f}")
ax.set_xlabel("r between two unrelated noise series")
ax.set_ylabel("pairs")
ax.set_title("A low-pass widens the range of chance correlations", loc="left")
ax.legend(fontsize=8)
plt.show()
'''),
    md("""
A low-pass also smooths each series in time, so neighbouring moments become more alike. In the time-by-time correlation matrices below, the band along the diagonal widens after the band-pass. Methods that look for the moments when the brain-wide pattern changes, such as GSBS, then see each change spread over more volumes, so the filter can change how many boundaries they find and where. The red squares in the corners of the band-passed matrix most likely come from the edges of the run, where the filter has data on one side only.
"""),
    code('''
banded = clean.bandpass(one_model, TR)                       # 0.01 to 0.1 Hz
ok = ~np.isnan(one_model).any(axis=1)

def next_volume_r(x):
    """Correlation of every region's series with itself one volume later, averaged over regions."""
    return np.mean([np.corrcoef(row[:-1], row[1:])[0, 1] for row in x[ok]])

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, x, name in ((axes[0], one_model, "cleaned"), (axes[1], banded, "cleaned and band-passed")):
    im = ax.imshow(np.corrcoef(runs.zscore(x[ok]).T), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_title(f"time by time, {name}\\nr with the next volume {next_volume_r(x):.2f}", loc="left", fontsize=10)
    ax.set_xlabel("time (TR)")
plt.colorbar(im, ax=axes, fraction=0.03)
plt.show()
'''),
    md("""
Each frequency band also carries its own pattern of connections. Below we compute the correlations between regions within 0.01 to 0.04 Hz, within 0.04 to 0.1 Hz and above 0.1 Hz, after the same cleaning. In every band, the fastest included, regions in the same network correlate more than regions in different networks, but the three matrices agree with one another only in part. A connection found in one band need not hold in another, and a study that keeps only one band answers a question about that band. The slowest band holds only a few cycles in a 336 s run, so its matrix is also the noisiest, for the reason the first figure showed.
"""),
    code('''
bands = {"0.01 to 0.04 Hz": (0.01, 0.04), "0.04 to 0.1 Hz": (0.04, 0.1), "above 0.1 Hz": (0.1, None)}
fc_band = {name: np.corrcoef(runs.zscore(clean.bandpass(one_model, TR, low=lo, high=hi)))
           for name, (lo, hi) in bands.items()}
nets = table["network"].to_numpy()
same_net = (nets[:, None] == nets[None, :])[iu]

fig, axes = plt.subplots(1, 4, figsize=(16, 4.4), layout="constrained")
for i, (name, fc) in enumerate(fc_band.items()):
    within, between = np.nanmean(fc[iu][same_net]), np.nanmean(fc[iu][~same_net])
    plotting.matrix_by_network(fc, table["network"], ax=axes[i], colours=colours, vmin=-0.6, vmax=0.6,
                               colorbar=(i == 2), title=f"{name}\\nwithin networks {within:.2f}, between {between:.2f}")
names = list(fc_band)
agree = np.array([[np.corrcoef(fc_band[a][iu], fc_band[b][iu])[0, 1] for b in names] for a in names])
axes[3].imshow(agree, cmap="viridis", vmin=0, vmax=1)
for a in range(3):
    for b in range(3):
        axes[3].text(b, a, f"{agree[a, b]:.2f}", ha="center", va="center", color="w" if agree[a, b] < 0.7 else "k")
axes[3].set_xticks(range(3), names, rotation=30, ha="right", fontsize=8)
axes[3].set_yticks(range(3), names, fontsize=8)
axes[3].set_title("agreement between the bands (r)", loc="left", fontsize=10)
plt.show()
'''),
    md("""
Some high-pass is almost always needed, since scanner drift would otherwise dominate every correlation, and the 0.01 to 0.1 Hz band is a sensible default for a study that compares its connectivity with resting-state work. A filter is part of the analysis in the same way the choice of confounds is, and a few habits help when choosing one, and when departing from the conventions on purpose.

- Decide on the filter before looking at the results, and give the reason in terms of the question. A study of fast responses to cuts in the film, for instance, has a reason to keep everything above 0.1 Hz.
- Report the filter in full (its type, order and cutoffs) and whether it was fitted in one model with the confounds.
- Apply the same filter to everything that is compared, the confounds (see *One model, not a sequence*) and the nulls included.
- Keep a copy cleaned only of drift and confounds, so that any result can be checked without the filter.
- When the question is about frequency itself, show the result in each band or across a range of cutoffs, so that the reader sees how it depends on the choice.
- Filter each run on its own, before scrubbing, since a filter needs evenly spaced volumes and behaves worst at the edges of a run, where it has data on one side only.
"""),
    md("""
## Scrubbing

Regression removes what the confounds can describe, but a large jump can also leave effects that no regressor captures, such as 'spin history' effects, where the moved tissue gives a different signal for several volumes afterwards. 'Scrubbing' drops those volumes. `clean.scrub_mask` marks every volume with FD above a threshold, together with one volume before it and two after it (Power et al., 2014), and `runs.select` keeps the rest and works out the new run edges. Filtering needs evenly spaced timepoints, so we scrub after filtering, never before.

For this child, a 0.5 mm threshold removes a third of the film, which is a common reason for excluding a participant altogether.
"""),
    code('''
keep = clean.scrub_mask(fd, FD_THRESHOLD, before=1, after=2)
scrubbed, scrub_edges = runs.select(one_model, runs.single_run(len(keep)), keep)
scrubbed = runs.zscore(scrubbed, scrub_edges)     # z-score after scrubbing, so dropped volumes do not count
print(f"kept {keep.sum()} of {len(keep)} volumes; new edges {scrub_edges.tolist()}")

fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True, gridspec_kw={"height_ratios": [1, 3]})
axes[0].plot(t, fd, color="k")
axes[0].axhline(FD_THRESHOLD, color="tab:red", lw=1)
for i in np.flatnonzero(~keep):
    for ax in axes:
        ax.axvspan(t[i] - TR / 2, t[i] + TR / 2, color="tab:red", alpha=0.15, lw=0)
axes[0].set_ylabel("FD (mm)")
masked = runs.zscore(one_model)[idx].copy()
masked[:, ~keep] = np.nan
plotting.carpet(masked, ax=axes[1], tr=TR, groups=sorted_nets, group_colours=colours,
                title="cleaned region data, scrubbed volumes in red", colorbar=False)
plt.show()
'''),
    code('''
fc_one = np.corrcoef(runs.zscore(one_model))
fc_scrub = np.corrcoef(scrubbed)
diff = fc_scrub - fc_one

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
plotting.matrix_by_network(diff, table["network"], ax=axes[0], colours=colours, vmin=-0.3, vmax=0.3,
                           title="change in correlation after scrubbing", label="Δr")
axes[1].scatter(fc_one[iu], fc_scrub[iu], s=1, alpha=0.2, color="0.3")
axes[1].plot([-1, 1], [-1, 1], color="tab:red", lw=1)
axes[1].set_xlabel("r, all volumes")
axes[1].set_ylabel("r, scrubbed")
axes[1].set_title(f"agreement between the two, r = {np.corrcoef(fc_one[iu], fc_scrub[iu])[0, 1]:.2f}",
                  loc="left", fontsize=10)
plt.tight_layout()
plt.show()
'''),
    md("""
## Within runs

Every function in `clean` and `qc` takes `edges`, and then fits, filters and measures each run on its own. Without them, a trend fitted over two concatenated runs treats the jump in signal between the runs as part of the drift. Here two children stand in for two runs.
"""),
    code('''
two = datasets.pixar(n_subjects=2, age_group="child")
per_run = [roi.roi_means(nifti.load(p).data, labels, N_ROIS) for p in two["bold"]]
data, edges = runs.concat(per_run)
across = clean.detrend(data, order=1)
within = clean.detrend(data, edges, order=1)

r = 0
fig, ax = plt.subplots(figsize=(12, 3.5))
ax.plot(data[r], color="0.6", label="two runs, concatenated")
ax.plot(data[r] - across[r] + data[r].mean(), color="tab:red", label="one line over both runs")
run_means = np.array([s.mean() for s in runs.split(data[r], edges)])[runs.run_index(edges)]
ax.plot(data[r] - within[r] + run_means, color="tab:blue", label="a line per run (with edges)")
ax.axvline(edges[1, 0], color="k", ls="--")
ax.set_xlabel("time (TR)")
ax.set_title(f"{table.loc[r, 'short_name']}: the trend fitted across runs and within runs", loc="left", fontsize=10)
ax.legend(fontsize=8)
plt.show()
'''),
    md("""
## When to z-score

z-scoring sets every row's mean to 0 and its standard deviation to 1. Whether it changes a result depends on what the analysis compares.

A correlation between two regions over time does not change at all, because Pearson's r z-scores both series itself. A correlation between two moments in time, across regions, changes completely. Without z-scoring, every pattern is dominated by the differences in mean signal between regions, which stay the same all film long, so every pair of moments looks almost identical. Analyses of patterns over time, such as state segmentation with GSBS, need the rows z-scored first.

Whether we z-score voxels before averaging them into regions, or the region means afterwards, makes less difference. Averaging raw voxels gives brighter voxels more weight, and for most regions the two give nearly the same time series. Whether to z-score per run or across runs is shown in *Region data*.
"""),
    code('''
Z = runs.zscore(one_model)
same_fc = np.allclose(np.corrcoef(one_model), np.corrcoef(Z))
tt_raw, tt_z = np.corrcoef(M.T), np.corrcoef(runs.zscore(M).T)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, mat, name in ((axes[0], tt_raw, "raw region means"), (axes[1], tt_z, "z-scored region means")):
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-1, vmax=1)
    off = mat[np.triu_indices_from(mat, 1)].mean()
    ax.set_title(f"time by time, {name}, mean r = {off:.2f}", loc="left", fontsize=10)
    ax.set_xlabel("time (TR)")
plt.colorbar(im, ax=axes, fraction=0.03)
plt.show()
print("region by region correlations identical with and without z-scoring:", same_fc)
'''),
    code('''
zvox = runs.zscore(vol.data)                     # every voxel z-scored over time
zvox[~roi.has_signal(vol.data)] = 0
M_vox_first = roi.roi_means(zvox, labels, N_ROIS)
agree = np.array([np.corrcoef(a, b)[0, 1] for a, b in zip(runs.zscore(M), M_vox_first)])

fig = plt.figure(figsize=(13, 4))
ax1 = fig.add_subplot(1, 2, 1)
ax1.hist(agree, bins=40, color="0.4")
ax1.set_xlabel("r between the two region time series")
ax1.set_ylabel("regions")
ax1.set_title("z-score voxels first, or the means after", loc="left", fontsize=10)
ax2 = fig.add_subplot(1, 2, 2)
surface.plot_parcels(agree, ax=ax2, cmap="viridis", vmin=np.nanmin(agree), vmax=1, label="r",
                     title="where the two disagree")
plt.tight_layout()
plt.show()
'''),
    md("""
## The order of the steps

Putting the steps together, the cleaned region data for one run come from one model holding the confounds and the cosine basis, followed by scrubbing and then z-scoring, so that the dropped volumes do not count towards the mean and SD. With several runs, pass the `edges` to every step.

```python
C = clean.expand(confounds[clean.MOTION].fillna(0))          # plus WM, CSF, aCompCor as needed
B = clean.cosine_basis(T, TR, CUTOFF_S, edges)
cleaned = clean.regress_out(M, np.column_stack([C, B]), edges)
keep = clean.scrub_mask(fd, FD_THRESHOLD)
data, edges = runs.select(cleaned, edges, keep)
data = runs.zscore(data, edges)
```

Which confounds to include, and whether to scrub at all, depends on the analysis and on the data, and different choices change the results more than one might hope (Parkes et al., 2018).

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
    md("""
In *Animations and interactive figures* we put these maps in motion and make figures to explore by hand.
"""),
]

# ------------------------------------------------------------------------------------------------
NB06B = [
    md(f"""
# Animations and interactive figures

{badge("06b_animations_and_interactive")}

A film unfolds over time, and so does the brain's response to it, but a printed figure shows one moment or one average. In this notebook we put brain maps in motion and make figures that can be explored by hand. We cover:

- drawing many surface maps quickly, as small multiples or as the frames of a movie
- a movie of the response to the film on the cortical surface, shown in the notebook and saved as MP4 or GIF
- movies of anything else, from a function that draws one frame
- sliders and play buttons with ipywidgets
- hover and zoom with plotly
- figures of a state segmentation, rewritten from the plots in the GSBS object of the `statesegmentation` package

We use the Pixar data again, averaged over ten adults, since the shared response to the film is clearer in a group average than in one person.
"""),
    code(SETUP),
    md("## Configuration"),
    code('''
import pandas as pd
from fmri_basics import animate, atlas, clean, datasets, interactive, nifti, plotting, roi, runs, surface

N_ROIS = 400
N_SUBJECTS = 10
CUTOFF_S = 128

pixar = datasets.pixar(n_subjects=N_SUBJECTS, age_group="adult")
TR = pixar["tr"]
schaefer, table = atlas.fetch_schaefer(N_ROIS, 7)
colours = surface.network_colours(N_ROIS, 7)

per_subject = []
for bold, conf_path in zip(pixar["bold"], pixar["confounds"]):
    vol = nifti.load(bold)
    labels = atlas.to_data_grid(schaefer, vol)
    conf = pd.read_csv(conf_path, sep="\\t").fillna(0)
    C = pd.concat([clean.expand(conf[clean.MOTION]), conf[["white_matter", "csf"]],
                   conf.filter(like="a_comp_cor")], axis=1)
    M = roi.roi_means(vol.data, labels, N_ROIS)
    B = clean.cosine_basis(M.shape[1], TR, CUTOFF_S)
    per_subject.append(runs.zscore(clean.regress_out(M, np.column_stack([C, B]))))

G = runs.zscore(np.nanmean(per_subject, axis=0))   # (400, T), the group average, z-scored
T = G.shape[1]
print("group average:", G.shape)
'''),
    md("""
Each participant's region data are cleaned in one model with the confounds and a cosine high-pass, as in *Cleaning and quality checks*, z-scored, and averaged over participants.

## Many surface maps, quickly

`surface.plot_parcels` works out the colour of every pixel from the mesh each time it is called. `surface.parcel_painter` does the work that is the same for every map once, which pixel shows which parcel, and returns a function that only has to look up each parcel's colour. That makes it fast enough to draw every volume of a scan. Its colour scale is fixed when it is made, so that all the maps it draws can be compared.

A grid of maps at regular intervals, as below, is the printed equivalent of a movie.
"""),
    code('''
import time

paint = surface.parcel_painter(N_ROIS, 7, cmap="RdBu_r", vmin=-2, vmax=2, height=150)
start = time.time()
image = paint(G[:, 0])
print(f"one frame in {1000 * (time.time() - start):.0f} ms, image {image.shape}")

moments = np.linspace(0, T - 1, 12).astype(int)
fig, axes = plt.subplots(3, 4, figsize=(15, 7), layout="constrained")
for ax, t in zip(axes.flat, moments):
    ax.imshow(paint(G[:, t]))
    ax.set_title(f"{t * TR:.0f} s", loc="left", fontsize=9)
    ax.set_axis_off()
fig.suptitle("The group response at twelve moments of the film (z)", x=0.01, ha="left")
plt.show()
'''),
    md("""
## A movie on the surface

`animate.surface_movie` draws one frame per volume, with a trace below the brain and a cursor that marks the current moment. Here the trace is the mean of the visual network. `animate.to_html` shows the movie in the notebook, as an MP4 video when ffmpeg is installed (as it is in Colab). Making the frames takes about a quarter of a second each.
"""),
    code('''
visual = (table["network"] == "Vis").to_numpy()
anim = animate.surface_movie(G, tr=TR, trace=G[visual].mean(axis=0), trace_label="visual\\nnetwork",
                             vmin=-2, vmax=2, height=160, fps=8, title="Partly Cloudy, group average")
animate.to_html(anim)
'''),
    md("""
`animate.save` writes the same movie to a file, as an MP4 for talks and the web or as a GIF, which is larger but plays anywhere, slides included. Here we save the first minute as a GIF.
"""),
    code('''
results = datasets.data_dir() / "results"
results.mkdir(parents=True, exist_ok=True)
mp4 = animate.save(anim, results / "pixar_surface.mp4")
first_minute = animate.surface_movie(G, tr=TR, trace=G[visual].mean(axis=0), vmin=-2, vmax=2,
                                     height=120, fps=8, frames=range(30))
gif = animate.save(first_minute, results / "pixar_surface_first_minute.gif", dpi=70)
for path in (mp4, gif):
    print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB")
'''),
    md("""
## A movie of anything

`animate.movie` turns any figure into a movie, given a function that updates the figure for frame `t`. As an example, we follow how strongly the networks correlate with one another in a window of 20 volumes (40 s) that slides through the film. A 'sliding-window' estimate like this is noisy, since 20 volumes give few independent samples (see *What filtering does to a result*), so the movie is a way of looking at the data rather than a result.
"""),
    code('''
WINDOW = 20
nets = table["network"].to_numpy()
names = list(dict.fromkeys(nets))
starts = np.arange(0, T - WINDOW + 1)
blocks = np.array([plotting.block_means(np.corrcoef(G[:, s:s + WINDOW]), nets)[1] for s in starts])

fig, (ax_m, ax_t) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained",
                                 gridspec_kw={"width_ratios": [1, 1.4]})
im = ax_m.imshow(blocks[0], cmap="RdBu_r", vmin=-0.5, vmax=0.5)
ax_m.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=8)
ax_m.set_yticks(range(len(names)), names, fontsize=8)
fig.colorbar(im, ax=ax_m, fraction=0.046, label="mean r")
centre = (starts + WINDOW / 2) * TR
ax_t.plot(centre, blocks[:, names.index("Vis"), names.index("Default")], color="0.3")
ax_t.set_xlabel("window centre (s)")
ax_t.set_ylabel("visual with default, mean r")
span = ax_t.axvspan(0, WINDOW * TR, color="tab:red", alpha=0.15)

def draw(i):
    im.set_data(blocks[i])
    span.set_x(starts[i] * TR)
    ax_m.set_title(f"window {starts[i] * TR:.0f} to {(starts[i] + WINDOW) * TR:.0f} s", loc="left", fontsize=10)

animate.to_html(animate.movie(fig, draw, len(starts), fps=8))
'''),
    md("""
## Sliders

A movie runs at its own pace. `interactive.time_slider` shows the same surface maps with a slider and a play button, so that one can stop at a moment and step back and forth around it. Sliders need a running kernel, so they do not show in a notebook viewed on GitHub.
"""),
    code('''
interactive.time_slider(G, tr=TR, trace=G[visual].mean(axis=0), trace_name="visual network",
                        vmin=-2, vmax=2, height=180)
'''),
    md("""
## Hover and zoom

With 400 parcels, a matrix or a set of time series has more detail than a printed figure can label. The plotly figures from `interactive.matrix` and `interactive.lines` show the names under the cursor, zoom into a drawn rectangle (double-click to zoom out), and hide or show a line when its name in the legend is clicked.
"""),
    code('''
fc = np.corrcoef(G)
interactive.matrix(fc, table["name"], networks=table["network"],
                   title="Correlations between regions, group average (hover for names)")
'''),
    code('''
net_means = np.array([G[nets == n].mean(axis=0) for n in names])
interactive.lines(net_means, names, tr=TR, title="Mean of every network over the film", ytitle="z")
'''),
    md("""
## Figures of a state segmentation

GSBS (greedy state boundary search; Geerligs et al., 2021) divides a series of brain patterns into 'neural states', periods in which the pattern stays relatively stable, separated by boundaries where it changes. The GSBS object in the `statesegmentation` package has two plotting methods of its own, a summary of the whole fit and a time-by-time correlation matrix with the states drawn on it, ready for a paper. We use them first, straight from the fitted object. `plotting.time_by_time` and `plotting.segmentation` then redo the same figures on plain arrays, so that they work with any segmentation, whether it comes from GSBS, another method or an annotation of the film.

Fitting GSBS and choosing its settings have a notebook of their own later in the series. Here we fit it once, on the parcels of the visual network, to have something to draw. GSBS expects time by features, so we pass the transpose.
"""),
    code('''
try:
    from statesegmentation import fast_GSBS
except ImportError:
    %pip install -q "statesegmentation @ git+https://github.com/drgzkr/statesegmentation.git"
    from statesegmentation import fast_GSBS

gsbs = fast_GSBS(kmax=T // 2, x=G[visual].T)
gsbs.fit(showProgressBar=False)
print(f"{gsbs.nstates} states in {T} volumes")
'''),
    md("""
### The plots that come with GSBS

`plot_summary` needs no arguments. It draws the fit for every number of states, the time-by-time matrix with a white box on each state, the data with a red bar for each boundary's strength, and the data with every volume replaced by its state's mean pattern. The axes are in volumes and the colours are matplotlib's defaults, which makes it a quick look at a fit more than a figure for a paper. It also shows the figure itself and returns nothing, so to keep a copy, save it from the notebook's output.
"""),
    code('''
gsbs.plot_summary()
'''),
    md("""
`plot_time_by_time_corr_mtx` is the one for papers. It draws the time-by-time matrix alone, small and at high resolution, with time in minutes, a diverging colour map fixed at ±1 and thin boxes on the states, and it can save the figure as it draws it. Its arguments set the title, the size (`scale`), the font size, the colour and width of the boxes, the colour map, the TR, how often a time label appears (`time_tick_fraction`, every nth volume), a window of volumes to show (`from_time` and `until_time`, which default to the first 200), and the file to save to. Saving uses a transparent background, which suits a figure that goes into a layout program.
"""),
    code('''
gsbs.plot_time_by_time_corr_mtx(title="Visual network", tr_in_seconds=TR,
                                time_tick_fraction=30, until_time=T,
                                save_figures=True, save_path=results / "gsbs_visual_tbt.png",
                                dpi=300)
'''),
    md("""
The window is useful in a long run, where boxes of a few volumes are too small to see. Here it zooms in on the first two minutes, with the boxes in a colour that stands out against both ends of the colour map.
"""),
    code('''
gsbs.plot_time_by_time_corr_mtx(title="First two minutes", tr_in_seconds=TR,
                                time_tick_fraction=15, from_time=0, until_time=60,
                                line_color="limegreen", line_width=0.4)
'''),
    md("""
### The same figures on plain arrays

The methods above draw what the object holds, the data it was fitted on and its best solution. To draw another number of states, another set of data with the same boundaries (the whole brain cut at the visual network's boundaries, say), boundaries from somewhere other than GSBS, or a panel inside a larger figure, the toolkit's versions take the data and the boundaries as arguments, and `time_by_time` draws on an axis you give it.

The time-by-time matrix correlates the pattern at every volume with the pattern at every other. Volumes in the same state correlate more with one another than with their neighbours in other states, which shows as squares along the diagonal, and each box marks one state.
"""),
    code('''
fig, ax = plt.subplots(figsize=(6.5, 5.5))
plotting.time_by_time(G[visual], gsbs.bounds, ax=ax, tr=TR,
                      title=f"visual network, {gsbs.nstates} states")
plt.show()
'''),
    md("""
`plotting.segmentation` draws the four panels of `plot_summary`, with time in minutes and the colour maps of the rest of the series. The fit for every number of states is the 't-distance', the difference between the correlations within and between states, which GSBS maximises, and a boundary's strength is 1 minus the correlation between the mean patterns before and after it. The last panel is what the segmentation keeps of the data, and comparing it with the panel above shows what it leaves out.
"""),
    code('''
fig = plotting.segmentation(G[visual], gsbs.bounds, gsbs.strengths, gsbs.tdists, tr=TR,
                            title="GSBS on the visual network")
plt.show()
'''),
    md("""
GSBS also keeps the boundaries for every number of states it tried, in `gsbs.all_bounds`. `interactive.segmentation_slider` steps through them, which shows how the states split as their number grows. With its default settings GSBS can add two boundaries in one step, so a solution may hold one state more than its number suggests, and the title gives the number actually found.
"""),
    code('''
interactive.segmentation_slider(G[visual], gsbs.all_bounds, gsbs.tdists, tr=TR)
'''),
    md("""
## Saving and sharing

Movies saved by `animate.save` are ordinary files, and the static figures are matplotlib figures, saved with `savefig`, apart from the two GSBS methods, which show their figure and close it (`plot_time_by_time_corr_mtx` saves through its own `save_figures` and `save_path`). Plotly figures save as standalone HTML pages with `fig.write_html("name.html")`, which open in any browser without Python. Sliders live in the notebook only.
"""),
]


NB14 = [
    md(f"""
# Nulls

{badge("14_nulls")}

Almost every result from naturalistic data is a comparison with chance, and in naturalistic data chance has to be built. A null is a copy of the data, or of a result, in which the one thing the claim is about has been destroyed and everything else has been kept. Which thing that is depends on the question and on the measure that answers it, so the same data can need a different null for every question we ask of them, and a null that suits one question can be useless for the next. In this notebook we build nulls from questions. We cover:

- the recipe, from the claim and the measure to what the null has to destroy and what it has to keep
- what each null keeps and destroys, side by side on the same data
- a time course against the film, and two networks against each other, with circular shifts within runs, phase-randomised nulls, and why shuffling the timepoints is too easy to beat
- a null that keeps the thing being tested
- neural state boundaries against event boundaries, with the boundaries shifted, the states shuffled, and boundaries placed at random
- a null for a narrower question, events beyond cuts
- phase-randomised nulls for a segmentation into states
- writing down what was nulled and why

We use StudyForrest (Hanke et al., 2016), in which 15 people watched the film Forrest Gump in eight runs. The data are the group average prepared for Gözükara et al. (2026), which was denoised, normalised to MNI space, z-scored, hyperaligned and averaged over participants. Run 4 was used to fit the hyperalignment and is left out, which leaves seven runs and 3111 volumes of two seconds. They come with annotations of the film, among them the cuts (Häusler & Hanke, 2016) and the boundaries between narrative events marked by independent raters (Ben-Yakov & Henson, 2018).
"""),
    code(SETUP),
    code(DRIVE),
    md("## Configuration"),
    code('''
import pandas as pd
from fmri_basics import datasets, nulls, plotting, qc, runs, states

sf = datasets.studyforrest_group(n_rois=400, networks=7)
TR, edges, table, ann = sf["tr"], sf["edges"], sf["table"], sf["annotations"]
X = runs.zscore(sf["data"], edges)        # (400, T), every parcel z-scored within each run
nets = table["network"].to_numpy()
T = X.shape[1]

print(X.shape, "in", len(edges), "runs of", (edges[:, 1] - edges[:, 0]).tolist(), "volumes")
print("parcels without data:", table.loc[~runs.valid_rows(X), "name"].tolist())
'''),
    md("""
The first time, this downloads a prepared file of about 14 MB from the public folder the data are shared in, with the averages of the 400 Schaefer parcels, the voxels of eight regions and the annotations of every run, and later runs of the notebook read them from disk. The full data are about 1 GB of voxels per run. Asking for another atlas resolution or other regions streams every run and averages it as it arrives, which takes ten minutes or so and keeps only the averages on disk. In Colab, `KEEP_ON_DRIVE` in the cell near the top keeps what was downloaded between sessions. Two parcels at the edge of the brain have no voxels in the data and stay NaN.

Before we use the annotations we check their timing. The paper describes them as delayed by 4.5 s for the haemodynamic response, and if that is true, the pattern in the visual network should change most at the volume a cut is marked on. We correlate the cuts with the pattern change of the visual network (1 minus the correlation between neighbouring volumes, from *Cleaning and quality checks*) at a range of lags, without letting any lag cross from one run into the next.
"""),
    code('''
change = qc.pattern_change(X[nets == "Vis"], edges)
cuts = ann["shot"].astype(float)
lags = np.arange(-4, 6)
r_lag = []
for lag in lags:
    t = np.arange(T)
    ok = runs.within_run(t - lag, t, edges) & np.isfinite(change)
    r_lag.append(np.corrcoef(change[ok], cuts[(t - lag)[ok]])[0, 1])

fig, ax = plt.subplots(figsize=(6, 3))
ax.bar(lags * TR, r_lag, width=1.5, color="0.4")
ax.set(xlabel="pattern change this many seconds after the marked cut", ylabel="r")
plt.show()
'''),
    md("""
The peak is at 0 and 2 s, so the delay is already in the annotations, and we use them as they are.

## Start from the question

A null answers one question, what the measure would look like if the claim were false and everything else about the data were as it is. Building one therefore starts from the claim and the measure, not from a list of methods. We write down:

- the claim, in one sentence (the state boundaries of the angular gyrus fall at narrative event boundaries)
- the measure that carries it (the share of event boundaries with a neural boundary within one volume)
- everything other than the claim that moves the measure (how many neural boundaries there are, how long the states last, how slowly the signal changes, where the runs start and stop)
- the null, which destroys the claim and keeps the rest of that list.

The third line is where nulls go wrong. Whatever the null destroys beyond the claim becomes part of what the test detects, so a null that keeps too little is easy to beat and finds effects that are not there, and a null that keeps too much (the claim itself, at worst) can find nothing. Neither mistake shows in the p-value. The only protection is to say, next to every result, what was destroyed, what was kept, and why that matches the question.

## What each null keeps and destroys

The `nulls` module has three nulls for time series and three for boundaries. The figure shows the time-series nulls on the first 150 volumes of the film, for the mean of the visual network; the boundary nulls are shown once we have boundaries, further down.
"""),
    code('''
vis = X[nets == "Vis"].mean(axis=0)
first = runs.edges_from_lengths([150])
piece = vis[:150]
rng = np.random.default_rng(0)
series = {
    "data": piece,
    "circular shift": nulls.circular_shift(piece, first, rng),
    "phase-randomised": nulls.phase_randomise(piece, first, rng),
    "shuffled timepoints": nulls.shuffle_timepoints(piece, first, rng),
}

fig, axes = plt.subplots(4, 1, figsize=(10, 6), sharex=True, sharey=True)
for ax, (name, y) in zip(axes, series.items()):
    ax.plot(np.arange(150) * TR, y, color="0.2", lw=1)
    ax.set_ylabel(name, rotation=0, ha="right", va="center")
    ax.set_yticks([])
axes[-1].set_xlabel("time (s)")
fig.suptitle("visual network, first 150 volumes")
plt.show()
'''),
    md("""
The circular shift is the same series, started somewhere else and wrapped around, with one seam where the end meets the start. The phase-randomised copy is a new series with the same spectrum, so it rises and falls as slowly as the data, but its peaks fall at other times. Shuffling the timepoints keeps the values and loses their order, and the result changes far faster than any brain signal.

The table lists what each null keeps and destroys. 'Spectrum' here stands for everything that follows from it, autocorrelation and the slowness of the signal included.
"""),
    code('''
kept = pd.DataFrame([
    ("circular_shift", "time series", "values, spectrum (but one seam per run), correlations between rows, runs",
     "alignment with anything outside these data"),
    ("phase_randomise (shared)", "time series", "mean, variance, spectrum, correlations between rows, runs",
     "alignment with anything outside; changes over time in how rows relate (states); non-Gaussian values"),
    ("phase_randomise (independent)", "time series", "each row's mean, variance and spectrum, runs",
     "all of the above, and the correlations between rows"),
    ("shuffle_timepoints", "time series", "values, correlations between rows at the same timepoint",
     "order in time, and so the autocorrelation"),
    ("shift_bounds", "boundaries", "number per run, state durations in their order",
     "timing relative to anything outside (one state is split, two are joined)"),
    ("shuffle_states", "boundaries", "number per run, state durations",
     "timing relative to anything outside, the order of the durations"),
    ("random_bounds", "boundaries", "number per run", "timing, and the state durations"),
], columns=["null", "for", "keeps", "destroys"])
kept.style.hide(axis="index").set_properties(**{"text-align": "left"})
'''),
    md("""
## A time course and the film

The first question is whether activity in the visual network follows how much the picture changes from one moment to the next. The measure is the correlation between the mean of the visual network and the picture-change annotation (`normdiff`), over all seven runs.

What has to be destroyed is the alignment between the brain and the film, since that is the claim. What has to be kept is everything else that sets how large a correlation can be by chance. The main thing is autocorrelation, since two slow series have fewer independent samples than volumes, so they correlate by chance more than two fast ones (see *What filtering does to a result*). The runs need keeping too, because each run starts afresh.

A circular shift of the annotation within each run does this. The brain data stay as they are, the annotation keeps its own autocorrelation apart from one seam per run, and only their alignment is lost. Shifting the brain data instead gives the same null for a correlation; shifting the annotation leaves the brain untouched, so one set of shifted annotations can serve every parcel. We compare it with the other two time-series nulls.
"""),
    code('''
N_NULL = 1000
picture = ann["normdiff"]

def r_vis(stimulus):
    return np.corrcoef(vis, stimulus)[0, 1]

observed = r_vis(picture)
dists = {
    "shuffled timepoints": nulls.distribution(r_vis, lambda g: nulls.shuffle_timepoints(picture, edges, g), N_NULL),
    "circular shift": nulls.distribution(r_vis, lambda g: nulls.circular_shift(picture, edges, g), N_NULL),
    "phase-randomised": nulls.distribution(r_vis, lambda g: nulls.phase_randomise(picture, edges, g), N_NULL),
}

def p_upper(obs, null):
    """Share of null copies at least as large as the observation, counting the observation itself."""
    return (np.sum(null >= obs - 1e-12) + 1) / (len(null) + 1)   # 1e-12: ties up to rounding count

def null_panels(dists, observed, xlabel, title, colours=("0.6", "C0", "C3", "C2")):
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for (name, d), c in zip(dists.items(), colours):
        label = f"{name} (95th: {np.percentile(d, 95):.3f})"
        if np.ptp(d) < 1e-9:          # every copy gives the same value: draw it as a line
            ax.axvline(d[0], color=c, lw=4, alpha=0.6, label=label)
        else:
            ax.hist(d, bins=40, histtype="step", lw=1.6, color=c, label=label)
    ax.axvline(observed, color="k", lw=2, label=f"observed: {observed:.3f}")
    ax.set(xlabel=xlabel, ylabel="null copies", title=title)
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    plt.show()

null_panels(dists, observed, "r", "visual network and picture change")
print(f"lag-one autocorrelation: picture change {np.corrcoef(picture[1:], picture[:-1])[0, 1]:.2f}, "
      f"visual network {np.corrcoef(vis[1:], vis[:-1])[0, 1]:.2f}")
'''),
    md("""
The visual network follows the picture far beyond all three nulls. The nulls also agree with each other here, which is worth understanding rather than taking as a licence to shuffle. The range of chance correlations depends on the autocorrelation of both series together, and the picture-change annotation has little (its lag-one autocorrelation is 0.12), so destroying it costs little. The p-value here is the smallest that 1000 copies can give; how to compute and correct p-values is the subject of *p-values and corrections*.

## Two networks against each other

The next question has two slow series, and asks whether the default network and the dorsal attention network are coupled while people watch the film. At rest they tend to be anti-correlated (Fox et al., 2005). The measure is the correlation between the two network means.

The claim is the coupling, so the null has to destroy the alignment between the two series and keep everything else, which again means the autocorrelation of each and the runs. Three nulls do that in different ways. One shifts one network circularly within runs, one replaces each network with a phase-randomised copy that has its own phases, and one, for contrast, shuffles the timepoints. A phase-randomised copy with phases shared between the two keeps their correlation, as its docstring says, so we add it as well to see what a null that keeps the claim looks like.
"""),
    code('''
pair = runs.zscore(np.vstack([X[nets == "Default"].mean(axis=0), X[nets == "DorsAttn"].mean(axis=0)]), edges)

def r_pair(p):
    return np.corrcoef(p[0], p[1])[0, 1]

observed = r_pair(pair)
dists = {
    "shuffled timepoints": nulls.distribution(
        r_pair, lambda g: np.vstack([pair[0], nulls.shuffle_timepoints(pair[1], edges, g)]), N_NULL),
    "circular shift of one": nulls.distribution(
        r_pair, lambda g: np.vstack([pair[0], nulls.circular_shift(pair[1], edges, g)]), N_NULL),
    "phase-randomised, own phases": nulls.distribution(
        r_pair, lambda g: nulls.phase_randomise(pair, edges, g, shared=False), N_NULL),
    "phase-randomised, shared phases": nulls.distribution(
        r_pair, lambda g: nulls.phase_randomise(pair, edges, g, shared=True), N_NULL),
}
null_panels(dists, observed, "r", "default and dorsal attention networks")
for name, d in dists.items():
    print(f"{name:32s} two-sided p = {p_upper(abs(observed), np.abs(d)):.3f}")
'''),
    md("""
The two networks are weakly positively correlated during the film, not anti-correlated. With slow series on both sides the nulls now disagree. Shuffling the timepoints gives a range of chance correlations about half as wide as the circular shift and the phase-randomised copies with their own phases, which agree with each other. Here the observed value is beyond both, but a correlation between the two widths would be called significant by the shuffle and not by the others, and with many pairs of regions the shuffle would find coupling everywhere.

The shared phases give the observed value every time. Their null keeps every correlation between the two series, so there is no coupling left to destroy; it is the right null for a different question, which comes below. Nothing in the code warns about this, which is why the justification has to be written by hand.

The group average also shapes what the coupling means. Averaging over 15 people keeps what their brains share, which is mostly the response to the film, so this is coupling between two networks' responses to the film, and a question about coupling within each person would need the individual data and a null across people.

## Boundaries and events

Now the question from the recipe, whether the state boundaries of the angular gyrus, a region of the default network, fall at the boundaries between narrative events. GSBS is fitted to the voxel patterns of a region, here one parcel of the Schaefer atlas, of about 100 voxels, whose voxels `studyforrest_group` keeps, and the early visual cortex serves for comparison. A region rather than a whole network, because the timescale of neural states changes within networks as well as between them (see *Neural states with GSBS*). We fit within each run, so that no state crosses from one run into the next; the settings (`kmax` a quarter of each run) are discussed in that notebook.
"""),
    code('''
try:
    import statesegmentation
except ImportError:
    %pip install -q "statesegmentation @ git+https://github.com/drgzkr/statesegmentation.git"

ROIS = ("angular gyrus", "early visual")
bounds = {}
for roi in ROIS:
    fits = states.fit_gsbs(runs.zscore(sf["rois"][roi], edges), edges=edges, kmax=lambda n: n // 4)
    bounds[roi] = np.concatenate([g.deltas > 0 for g in fits])   # one (T,) vector over all runs
    lengths = np.concatenate([np.bincount(g.states)[1:] for g in fits])
    print(f"{roi}: {sf['rois'][roi].shape[0]} voxels, {bounds[roi].sum()} boundaries, "
          f"median state {np.median(lengths) * TR:.0f} s")
'''),
    md("""
The boundary nulls, on the boundaries of the angular gyrus in run 1. Each row is one copy, with a tick at every boundary.
"""),
    code('''
b1 = bounds["angular gyrus"][edges[0, 0]:edges[0, 1]]
e1 = runs.single_run(len(b1))
rng = np.random.default_rng(0)
copies_b = {"data": b1,
            "shift_bounds": nulls.shift_bounds(b1, edges=e1, rng=rng),
            "shuffle_states": nulls.shuffle_states(b1, edges=e1, rng=rng),
            "random_bounds": nulls.random_bounds(b1, edges=e1, rng=rng)}
fig, ax = plt.subplots(figsize=(12, 2.6))
for i, (name, b) in enumerate(copies_b.items()):
    ax.eventplot(np.flatnonzero(b) * TR, lineoffsets=-i, linelengths=0.7, colors="0.2" if i == 0 else "C0")
ax.set_yticks(-np.arange(len(copies_b)), list(copies_b))
ax.set_xlabel("time in run 1 (s)")
plt.show()
'''),
    md("""
The measure is the share of event boundaries that have a neural boundary within one volume. Defining overlap between two sets of boundaries has several reasonable versions, which *Boundary alignment* compares; this one is simple and enough here.

The claim concerns the timing of the neural boundaries relative to the film, so that is what the null destroys. Two other things move the measure. The more neural boundaries there are, the more event boundaries have one nearby by chance, so the number of boundaries in each run has to be kept. And boundaries spread evenly through a run sit near more of the run than boundaries in clumps, so the durations of the states have to be kept as well. We shuffle the neural boundaries and keep the events, which are a fixed property of the film. Four nulls of the neural boundaries keep different amounts:

- `random_bounds`, the same number of boundaries in each run, anywhere
- `shift_bounds`, all boundaries of a run moved together and wrapped around, which keeps the durations in their order
- `shuffle_states`, the states of each run in a random order, which keeps the durations but not their order
- `shuffle_states` with `fix_last=True`, which also keeps the last state of each run in place.
"""),
    code('''
def hits(neural, reference, tolerance=1):
    """Share of reference boundaries with a neural boundary within `tolerance` volumes."""
    near = np.convolve(neural.astype(float), np.ones(2 * tolerance + 1), mode="same") > 0
    return near[reference.astype(bool)].mean()

events = ann["event"].astype(bool)
cuts = ann["shot"].astype(bool)
events[edges[:, 0]] = cuts[edges[:, 0]] = False      # the start of a run is not a boundary

BOUNDARY_NULLS = {
    "random_bounds": lambda b, g: nulls.random_bounds(b, edges=edges, rng=g),
    "shift_bounds": lambda b, g: nulls.shift_bounds(b, edges=edges, rng=g),
    "shuffle_states": lambda b, g: nulls.shuffle_states(b, edges=edges, rng=g),
    "shuffle_states, fix_last": lambda b, g: nulls.shuffle_states(b, edges=edges, rng=g, fix_last=True),
}

rows = []
fig, axes = plt.subplots(2, 2, figsize=(13, 6), sharey=True)
for i, roi in enumerate(ROIS):
    for j, (ref_name, ref) in enumerate((("events", events), ("cuts", cuts))):
        ax = axes[i, j]
        observed = hits(bounds[roi], ref)
        for (name, make), c in zip(BOUNDARY_NULLS.items(), ("0.6", "C0", "C3", "C2")):
            d = nulls.distribution(lambda b: hits(b, ref), lambda g: make(bounds[roi], g), N_NULL)
            ax.hist(d, bins=30, histtype="step", lw=1.6, color=c, label=name)
            rows.append((roi, ref_name, name, observed, d.mean(), np.percentile(d, 95), p_upper(observed, d)))
        ax.axvline(observed, color="k", lw=2)
        ax.set(title=f"{roi} boundaries at {ref_name}", xlabel="share with a neural boundary within 1 volume")
axes[0, 1].legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
fig.tight_layout()
plt.show()

overlap = pd.DataFrame(rows, columns=["region", "reference", "null", "observed", "null mean", "null 95th", "p"])
overlap.round(3)
'''),
    md("""
The boundaries of the angular gyrus fall at event boundaries far more often than any null predicts. They also fall at cuts more often than chance, by less, and those of the early visual cortex fall at both.

The nulls differ in a way the recipe predicts. Boundaries placed at random clump together more than real states allow, so they cover less of the run and the null comes out lower, which makes it easier to beat. In the angular gyrus, whose states are long, the difference is about two percentage points and changes nothing. In the early visual cortex, whose states are short, it is about five points, and at cuts it changes how strong the result looks. Random placement puts the observed share far beyond every copy (p = 0.001), while the nulls that keep the state durations put it just past their 95th percentile (p of about 0.02 to 0.03). The alignment with cuts survives, but it is much weaker than random placement would have us report.

The three nulls that keep the durations agree here. They would part ways in other data. `shift_bounds` keeps the order of the durations, which is needed when states lengthen or shorten over a run, but a run of `n` volumes has fewer than `n` distinct shifts, which limits it in short runs. `shuffle_states` gives many more distinct copies and loses the order. Fixing the last state suits runs whose final stretch is special, such as a closing fade.

We kept the events and shuffled the neural boundaries. Shuffling the events instead, with the same nulls, asks the same question; it is the better choice when many regions are tested against one annotation, because one set of shuffled annotations then serves every region, which is what corrections across regions in *p-values and corrections* need.

## A narrower question: events beyond cuts

Most event boundaries fall on a cut, since a film often cuts when the story moves on. The nulls above destroy the alignment with events and with cuts together, so a significant result could in principle come from the cuts alone. The angular gyrus aligns with cuts as well, so the question deserves its own null, which asks whether its boundaries prefer the cuts that start a new event over other cuts.

The measure is the share of event boundaries on a cut that have a neural boundary nearby. What has to be destroyed is which cuts are event boundaries; what has to be kept is the neural boundaries as they are and the fact that every reference point is a cut. So the null shuffles the annotation, not the brain, and picks in each run the same number of cuts at random from all its cuts.
"""),
    code('''
near_cut = np.convolve(cuts.astype(float), np.ones(3), mode="same") > 0
event_cuts = events & near_cut
print(f"{event_cuts.sum()} of {events.sum()} event boundaries fall on or next to a cut")

def random_cuts(g):
    out = np.zeros(T, bool)
    for a, b in edges:
        k = int(event_cuts[a:b].sum())
        out[a + g.choice(np.flatnonzero(cuts[a:b]), size=k, replace=False)] = True
    return out

observed = hits(bounds["angular gyrus"], event_cuts)
d = nulls.distribution(lambda ref: hits(bounds["angular gyrus"], ref), random_cuts, N_NULL)
null_panels({"the same number of random cuts": d}, observed,
            "share with a neural boundary within 1 volume", "angular gyrus boundaries at cuts that start an event",
            colours=("C0",))
print(f"p = {p_upper(observed, d):.4f}")
'''),
    md("""
The boundaries of the angular gyrus prefer the cuts that start a new event. The same data and the same measure gave a different answer to each question, because each question destroyed a different thing.

## States beyond the spectrum

The last question is about the segmentation itself. GSBS always finds some states, since slow signals produce patterns that stay similar for a while. Is the state structure of the angular gyrus more than what the slow fluctuations of its voxels and the correlations between them would produce on their own? The measure is how well the states fit, the highest t-distance (the difference between the correlations within and between states that GSBS maximises) for up to 60 states, in run 1.

The claim is about changes over time in the pattern across voxels, so the null has to destroy those and keep the spectrum of every voxel and the correlations between voxels. Phase-randomised nulls with shared phases do exactly that. A phase-randomised null gives every voxel new random Fourier phases while keeping its amplitude spectrum, and sharing the phases across voxels keeps their correlations, so what remains is a stationary signal with the data's spectrum and correlation structure (Prichard & Theiler, 1994). Giving every voxel its own phases would also destroy the correlations between voxels, which leaves no stable patterns for states to form from and makes the test much easier to pass. The time-by-time matrices show the difference.
"""),
    code('''
run1 = runs.split(runs.zscore(sf["rois"]["angular gyrus"], edges), edges)[0]
rng = np.random.default_rng(1)
copies = {
    "data": run1,
    "phase-randomised, shared phases": nulls.phase_randomise(run1, rng=rng, shared=True),
    "phase-randomised, own phases": nulls.phase_randomise(run1, rng=rng, shared=False),
}
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
for ax, (name, y) in zip(axes, copies.items()):
    plotting.time_by_time(y, ax=ax, tr=TR, title=name, colorbar=False)
fig.tight_layout()
plt.show()
'''),
    md("""
The shared phases keep the blocks of similar patterns along the diagonal, now at other times, while the copy with its own phases has almost none. To compare the fit, GSBS has to be run again on every copy with the same settings as on the data, since the null has to go through the whole pipeline that produced the measure. That makes each copy cost a GSBS fit, so we use 20 of each, which can only show whether the data lie beyond all of them; a result to report needs many more, run overnight or on a cluster.
"""),
    code('''
N_PHASE = 20
KMAX = 60

def best_fit(data):
    g = states.fit_gsbs(data, kmax=KMAX, warn=False)[0]
    return np.nanmax(g.tdists)

observed = best_fit(run1)
dists = {
    "shared phases": nulls.distribution(best_fit, lambda g: nulls.phase_randomise(run1, rng=g, shared=True), N_PHASE),
    "own phases": nulls.distribution(best_fit, lambda g: nulls.phase_randomise(run1, rng=g, shared=False), N_PHASE),
}
null_panels(dists, observed, f"highest t-distance up to {KMAX} states", "angular gyrus, run 1",
            colours=("C2", "0.6"))
for name, d in dists.items():
    print(f"{name}: {np.sum(d >= observed)} of {N_PHASE} copies fit as well as the data")
'''),
    md("""
With shared phases, two copies in 20 fit as well as the data and most of the others come close, so much of the structure GSBS finds would be there in a stationary signal with the same spectrum and correlations, and 20 copies cannot tell whether the rest is more than chance. Against copies with their own phases the data fit far better than any copy, and reporting that comparison would overstate the case.

Two more points about building nulls apply here. A phase-randomised null keeps the spectrum of the data as they are, after every filter, so it needs no further filtering; a null built from scratch, such as white noise, has to go through the same filters as the data (see *What filtering does to a result*). And phase randomisation works within each run, since a run's spectrum is its own.

## Choosing a null, and writing it down

The table collects the questions of this notebook with their nulls. The last two columns are the part that belongs in a methods section next to every result.
"""),
    code('''
summary = pd.DataFrame([
    ("does the visual network follow picture change?", "r with the annotation",
     "circular shift of the annotation within runs",
     "alignment of brain and film", "both autocorrelations, runs, the brain data untouched"),
    ("are two networks coupled?", "r between their means",
     "circular shift of one, or phase-randomised with own phases",
     "alignment of the two series", "each series' autocorrelation, runs"),
    ("do neural boundaries fall at events?", "share of events with a neural boundary nearby",
     "shift_bounds or shuffle_states of the neural boundaries",
     "timing of the neural boundaries", "number of boundaries per run, state durations, the events"),
    ("do they prefer event cuts over other cuts?", "share of event cuts with a neural boundary nearby",
     "the same number of random cuts per run",
     "which cuts start events", "neural boundaries, that every reference point is a cut"),
    ("is there state structure beyond the spectrum?", "highest t-distance, GSBS refitted",
     "phase-randomised, shared phases",
     "changes over time in the pattern", "every voxel's spectrum, correlations between voxels"),
], columns=["question", "measure", "null", "destroys", "keeps"])
summary.style.hide(axis="index").set_properties(**{"text-align": "left"})
'''),
    md("""
Some habits that follow:

- write the claim and the measure first, then list what else moves the measure, and choose the null from that list
- prefer the null that keeps the most while still destroying the claim, and when two are defensible, run both and report both
- let the null go through everything the data went through, the filters, the z-scoring and the model fit
- keep every null within runs, so that nothing moves from one run into another
- report the null with the result, what it destroyed, what it kept, why, and how many copies were made
- be wary of a null that is easy to beat, since an effect that survives only the weakest null is an effect of what that null destroyed.

How to turn a null distribution into a p-value, with the +1 that keeps it from being zero, and how to correct across many regions, comes next in *p-values and corrections*.
"""),
]


NB15 = [
    md(f"""
# p-values and corrections

{badge("15_p_values")}

A null distribution says what a measure would look like by chance, and turning it into a decision takes two more steps. The first is a p-value, the share of null copies at least as extreme as the data, which depends on how many copies were made and on which direction counts as extreme. The second, as soon as more than one region is tested, is a correction for the number of tests, and the corrections differ in what they control and in how many copies they need before they can find anything at all. In this notebook we cover:

- a permutation p-value, with the +1 that keeps it from being zero
- one-sided and two-sided tests
- how many null copies a p-value needs, and how much it moves from one set of copies to the next
- the correlation at every circular shift at once, which gives the observed value, the lag profile and the null in one pass
- testing all 400 parcels, with Bonferroni, Holm, the false discovery rate and the maximum statistic
- what each correction controls, checked on annotations that have nothing to do with the brain
- confidence intervals for time series with the block bootstrap
- what to report

We use the StudyForrest group average from *Nulls* (Hanke et al., 2016; Gözükara et al., 2026), seven runs and 3111 volumes of two seconds, with annotations of the film. The question throughout is which parts of the cortex follow the changes in the picture, measured as the correlation of each parcel with the picture-change annotation (how much the picture changes from one volume to the next, already delayed for the haemodynamic response, as *Nulls* checks). The null is a circular shift within runs, which *Nulls* justifies for this question, since it destroys the alignment of brain and film and keeps the autocorrelation of both.
"""),
    code(SETUP),
    code(DRIVE),
    md("## Configuration"),
    code('''
import pandas as pd
from fmri_basics import datasets, nulls, plotting, runs, stats

sf = datasets.studyforrest_group(n_rois=400, networks=7)
TR, edges, table, ann = sf["tr"], sf["edges"], sf["table"], sf["annotations"]
X = runs.zscore(sf["data"], edges)                        # (400, T), z-scored within each run
picture = runs.zscore(ann["normdiff"][None], edges)[0]    # (T,), z-scored within each run
nets = table["network"].to_numpy()
tested = runs.valid_rows(X)
print(X.shape, "in", len(edges), "runs;", tested.sum(), "parcels with data")
'''),
    md("""
The first time, this downloads the prepared parcel averages from their public folder, as in *Nulls* (about 14 MB); later runs of the notebook read them from disk. Both the parcels and the annotation are z-scored within each run, so that the correlation over the whole film is the average of the correlations within runs, weighted by their length.

## From a null distribution to a p-value

We start with one series, the mean of the visual network, and the claim that it follows the picture. `stats.shift_test` computes the correlation and 10,000 null copies of it, each with the annotation shifted by its own random offset in every run. It gives the same null as shifting the annotation with `nulls.circular_shift` and correlating again, which we check on 1000 copies, but it is far faster, for a reason that comes further down.
"""),
    code('''
vis = runs.zscore(X[nets == "Vis"].mean(axis=0)[None], edges)[0]
observed, null = stats.shift_test(vis, picture, edges, n=10000)

slow = nulls.distribution(lambda a: np.corrcoef(vis, a)[0, 1],
                          lambda g: nulls.circular_shift(picture, edges, rng=g), n=1000)
print(f"observed r = {observed:.3f}")
print(f"null, 2.5th to 97.5th percentile: shift_test {np.percentile(null, [2.5, 97.5]).round(3)}, "
      f"circular_shift {np.percentile(slow, [2.5, 97.5]).round(3)}")
'''),
    md("""
The p-value counts the copies at least as large as the observed value. `stats.p_value` adds one to that count and one to the number of copies, (1 + k) / (1 + n), because if the null is true the observed value is one more draw from it (Phipson & Smyth, 2010). Without the +1, a value beyond every copy gets p = 0, which no finite number of copies can support, and every p-value is slightly too small, which adds up over many tests. With it, the smallest possible p-value is 1 / (n + 1).
"""),
    code('''
k = int(np.sum(null >= observed))
print(f"copies at least as large as the observed value: {k} of {null.size}")
print(f"p without the +1: {k / null.size:.5f}; with it: {stats.p_value(observed, null):.5f}; "
      f"smallest possible: {1 / (null.size + 1):.5f}")

fig, ax = plt.subplots(figsize=(7, 3))
ax.hist(null, bins=60, color="0.7")
ax.axvline(observed, color="k", lw=2)
ax.set(xlabel="r with the picture change", ylabel="null copies",
       title="visual network: observed (line) and 10,000 circular shifts")
plt.show()
'''),
    md("""
The visual network is beyond every copy, so its p-value is the smallest that 10,000 copies can give. A p-value from a permutation test is never smaller than one over the number of copies, so the number of copies limits the result as well as its precision.

## One-sided or two-sided

For the visual network we predicted the direction, since the visual cortex should respond more when the picture changes more, and the test is one-sided (`tail='greater'`). Across the cortex there is no single prediction. Some regions may respond less when the picture changes, and a test of every parcel has to count both directions as extreme, which makes it two-sided. The direction has to be chosen before looking at the data, since choosing the tail that fits the result halves the p-value without any evidence to support it.

There are two ways to compute a two-sided p-value. `'two-sided'` doubles the smaller of the two one-sided p-values, which makes no assumption about the shape of the null. `'abs'` compares absolute values, which assumes the null is centred on zero, as the null of a correlation under circular shifts is. Here are all four for the parcel with the most negative correlation.
"""),
    code('''
r_all, null_all = stats.shift_test(X, picture, edges, n=10000)
k = np.nanargmin(r_all)
print(f"{table['name'][k]}: r = {r_all[k]:.3f}, null centred on {null_all[:, k].mean():.4f}")
pd.DataFrame({tail: [float(stats.p_value(r_all[k], null_all[:, k], tail))]
              for tail in ("greater", "less", "two-sided", "abs")}, index=["p"]).round(4)
'''),
    md("""
This parcel, in the dorsal attention network, responds less when the picture changes more, and its correlation is beyond every copy in that direction. A one-sided test in the positive direction gives p = 1 and misses it entirely, which is the cost of predicting the wrong direction. The two two-sided versions differ by a factor of two here only because the value lies beyond every copy, and `'two-sided'` doubles the smallest possible p-value; for values inside a null centred on zero they agree closely. Below we use `'abs'`, since the maximum statistic compares absolute values too.

## How many copies

A p-value from null copies is itself an estimate, and a different set of copies gives a slightly different value. The spread is that of a proportion, about the square root of p(1 - p) / n, so it shrinks with the number of copies and is largest, relative to p, for small p. To see it we take the parcel whose p-value is closest to 0.03 and compute its p-value 100 times, each time from a new set of 100, 1000 or 10,000 copies.
"""),
    code('''
p_all = stats.p_value(r_all, null_all, "abs")
j = np.nanargmin(np.abs(p_all - 0.03))
print(f"{table['name'][j]}: r = {r_all[j]:.3f}, p = {p_all[j]:.4f} from 10,000 copies")

fig, ax = plt.subplots(figsize=(7, 3))
for i, n in enumerate([100, 1000, 10000]):
    ps = np.array([stats.p_value(*stats.shift_test(X[j], picture, edges, n=n, seed=s), "abs")
                   for s in range(100)])
    ax.scatter(ps, i + np.random.default_rng(i).uniform(-0.2, 0.2, ps.size), s=8, color="C0", alpha=0.6)
    print(f"{n:>6} copies: p from {ps.min():.3f} to {ps.max():.3f}, above 0.05 in {np.mean(ps > 0.05):.0%} of sets")
ax.axvline(0.05, color="k", lw=1, ls="--")
ax.set_yticks(range(3), ["100 copies", "1000 copies", "10,000 copies"])
ax.set(xlabel="p-value", title="the same parcel, 100 sets of null copies each")
plt.show()
'''),
    md("""
With 100 copies the same parcel comes out anywhere between 0.01 and 0.10, and above 0.05 in about a quarter of the sets, so whether it is reported as significant depends on the seed. The p-values also come in steps of one in 101, which shows as columns in the bottom row. With 1000 copies it stays between 0.02 and 0.05, and with 10,000 between 0.028 and 0.036. A thousand copies is a reasonable minimum for one test near 0.05, and the number of copies, with the seed, belongs in the methods. Many tests need far more, as the next sections show.

## The whole lag profile at once

`stats.shift_test` is fast because it never shifts anything. Within a run, `stats.circular_xcorr` computes the correlation of one series with every circular shift of another from two Fourier transforms, since the cross-correlation of two series is the inverse transform of the product of one transform with the conjugate of the other. One pass gives three things that would otherwise take three loops. The unshifted correlation is the observed value, the shifts close to zero in either direction are the lag profile, and the shifts far from zero are the circular-shift null. `shift_test` draws one shift per run from those far shifts for every copy and averages the runs.

The convention is that position `s` of the result is the correlation with the second series delayed by `s` volumes (`np.roll(b, s)`), so a peak at a small positive `s` means that the first series follows the second, and positions near the end of the result are negative lags. Here is the profile for the visual network in run 1, with the range of the null from shifts beyond a tenth of the run.
"""),
    code('''
a, b = edges[0]
curve = stats.circular_xcorr(vis[a:b], picture[a:b])
n = b - a
lags = np.arange(-8, 9)
far = curve[int(0.1 * n): n - int(0.1 * n)]
lo, hi = np.percentile(far, [2.5, 97.5])

fig, ax = plt.subplots(figsize=(7, 3))
ax.axhspan(lo, hi, color="0.85", label="95% of the null")
ax.plot(lags * TR, curve[lags % n], "o-", color="C0")
ax.axvline(0, color="k", lw=0.8)
ax.set(xlabel="visual network this many seconds after the picture change", ylabel="r", title="run 1")
ax.legend(frameon=False)
plt.show()
'''),
    md("""
The correlation peaks at zero, where the delay in the annotation puts it, and stays above the null for more than ten seconds afterwards. Both series change slowly, so neighbouring lags share much of their correlation, and the profile is broad on both sides of the peak, which makes a peak better read as the centre of a response than as its exact timing. Reading a peak off 17 lags is also 17 tests, which brings us to the next section.

## Many regions

Now every parcel. The two parcels without data stay NaN, get a NaN p-value and are not counted as tests, so the family has 398 members. Because every null copy shifts the annotation by the same offsets for every parcel, the copies keep the correlations between parcels, which the maximum statistic below relies on.
"""),
    code('''
p_unc = stats.p_value(r_all, null_all, "abs")
print(f"uncorrected p < 0.05: {np.sum(p_unc < 0.05)} of {np.isfinite(p_unc).sum()} parcels")
print(f"expected by chance alone if no parcel followed the picture: about {0.05 * np.isfinite(p_unc).sum():.0f}")
'''),
    md("""
At 0.05, each test has a 5% chance of a false positive, so 398 tests of parcels that follow nothing would give about 20 false positives, and almost certainly at least one. A correction adjusts the p-values for the size of the family, and the corrections differ in what they keep under control.

- Bonferroni multiplies every p-value by the number of tests. It controls the family-wise error rate, the probability of at least one false positive, whatever the dependence between tests, and it is conservative when the tests are correlated, as neighbouring parcels are.
- Holm (1979) applies Bonferroni step by step, from the smallest p-value up, and stops at the first test that fails. It controls the same rate under the same conditions and never rejects less than Bonferroni.
- The false discovery rate (Benjamini & Hochberg, 1995) controls something else, the expected share of false positives among the parcels declared significant. At 0.05, about one in twenty of them may be false. It holds for independent or positively correlated tests, and finds more when there are many true effects.
- The maximum statistic (Nichols & Holmes, 2002) compares every parcel with the largest correlation over all parcels in each null copy. It controls the family-wise error rate, like Bonferroni, but through the null itself, so it adapts to the correlations between parcels and gives a single threshold on r that every parcel has to pass.
"""),
    code('''
def corrections(r, null):
    p = stats.p_value(r, null, "abs")
    p_max, threshold = stats.max_statistic(r, null, "abs")
    return {"uncorrected": p, "Bonferroni": stats.bonferroni(p), "Holm": stats.holm(p),
            "FDR": stats.fdr_bh(p), "maximum statistic": p_max}, threshold

few = corrections(r_all, null_all[:1000])
many, threshold = corrections(r_all, null_all)
pd.DataFrame({"1000 copies": {k: int(np.sum(v < 0.05)) for k, v in few[0].items()},
              "10,000 copies": {k: int(np.sum(v < 0.05)) for k, v in many.items()}}).T
'''),
    md("""
Without a correction, 276 parcels pass. With 10,000 copies the two corrections of the family-wise error rate that work from the p-values, Bonferroni and Holm, keep 190 and 198 of them, and the maximum statistic keeps 202; it keeps the most of the three because it uses the correlations between parcels rather than assuming the worst about them. The false discovery rate keeps 267, since with this many true effects it can declare many parcels significant while keeping the share of false ones at 5%.

With 1000 copies, Bonferroni and Holm find nothing at all.

The smallest p-value 1000 copies can give is 1 / 1001, and Bonferroni multiplies it by 398, so no parcel can pass however strong its correlation. Bonferroni needs at least 398 / 0.05, about 8000 copies, before any parcel can pass, and Holm the same, since the smallest p-value is the first one it tests. The maximum statistic and the false discovery rate have no such floor here, but their thresholds are also estimated from the copies, so more copies give a steadier result for every method. The rule of thumb is that the smallest p-value the copies can give, 1 / (n + 1), has to be well below the threshold the correction will apply.

The maps show the correlation of every parcel that passes at 0.05.
"""),
    code('''
maps = np.column_stack([np.where(many[k] < 0.05, r_all, np.nan)
                        for k in ("uncorrected", "Bonferroni", "FDR", "maximum statistic")])
plotting.surface_grid(maps, ["uncorrected", "Bonferroni", "FDR", "maximum statistic"], ncols=4,
                      vmin=-0.3, vmax=0.3, label="r with the picture change")
plt.show()
print(f"maximum statistic: |r| above {threshold:.3f} in any parcel is significant")
'''),
    md("""
All four maps agree on the strongest effects, positive correlations over almost the whole visual network and much of the dorsal attention network, and negative ones mostly in the somatomotor network, and they differ in the parcels with weaker correlations. The threshold of the maximum statistic is a correlation of 0.076, twice the edge of the null for a single series (0.037 for the visual network above), which is the price of looking at 398 parcels at once.

## What each correction controls

A correction is a promise about what happens when there is nothing to find, and the promise can be checked. We make annotations that cannot relate to the brain, phase-randomised copies of the picture-change annotation, which keep its spectrum and so its autocorrelation, and have random timing. Each one goes through the whole procedure, 10,000 circular shifts, p-values for every parcel and every correction, and we count the parcels that pass. Every one of them is a false positive. This takes a minute or two.
"""),
    code('''
N_FAKE = 200
false_pos = {k: [] for k in many}
for i in range(N_FAKE):
    fake = nulls.phase_randomise(picture, edges, rng=1000 + i)
    found, _ = corrections(*stats.shift_test(X, fake, edges, n=10000, seed=i))
    for k, v in found.items():
        false_pos[k].append(int(np.sum(v < 0.05)))

false_pos = pd.DataFrame(false_pos)
pd.DataFrame({"share of fake annotations with any parcel significant": (false_pos > 0).mean(),
              "mean number of significant parcels": false_pos.mean()}).round(3)
'''),
    md("""
Without a correction, 96% of the fake annotations give at least one significant parcel, about 20 on average, the 5% of 398 that chance predicts. With the maximum statistic, 5% of them give a false positive, its nominal rate, and with Bonferroni, Holm and the false discovery rate 1%. When nothing is true, every discovery is false, so the false discovery rate becomes the family-wise error rate and all four corrections keep their promise. The maximum statistic reaches 5% because its null keeps the correlations between parcels; Bonferroni and Holm stay below it because they assume the worst about those correlations, and that is the power they give up in the real data. With 200 fake annotations, these shares are estimates to within about 1.5 percentage points.

When there are true effects, the two kinds of control part ways. Among the 267 parcels the false discovery rate keeps in the real data, about one in twenty, some 13, may be false, and nothing tells us which, while the family-wise corrections keep the chance of even one false positive at 5%. Which to use depends on the claim. A map of where an effect is found can tolerate a few false parcels, and a claim about one particular region cannot.

## Confidence intervals with the block bootstrap

A p-value says whether a value is beyond chance, and a confidence interval says how precisely the value is known. The bootstrap estimates it by resampling the data with replacement and computing the statistic again (Efron & Tibshirani, 1993). The ordinary bootstrap resamples single timepoints, which treats every volume as independent of its neighbours, so for fMRI it gives intervals that are too narrow, for the same reason that shuffling timepoints gives a null that is too narrow. The moving-block bootstrap (Künsch, 1989) resamples blocks of consecutive volumes instead, which keeps the autocorrelation within each block. `stats.block_bootstrap` draws the blocks within runs, the same blocks for every row of the data.

We take the coupling between the default network and the dorsal attention network from *Nulls*, and compute its 95% interval with blocks from one volume (the ordinary bootstrap) to 80.
"""),
    code('''
pair = np.vstack([X[nets == "Default"].mean(axis=0), X[nets == "DorsAttn"].mean(axis=0)])
r_pair = np.corrcoef(pair)[0, 1]
blocks = [1, 2, 5, 10, 20, 40, 80]
intervals = np.array([np.percentile(stats.block_bootstrap(lambda x: np.corrcoef(x)[0, 1], pair, blk,
                                                          edges, n=1000), [2.5, 97.5])
                      for blk in blocks])

fig, ax = plt.subplots(figsize=(7, 3))
ax.vlines(range(len(blocks)), intervals[:, 0], intervals[:, 1], lw=6, color="C0")
ax.axhline(r_pair, color="k", lw=1)
ax.axhline(0, color="0.6", lw=0.8, ls="--")
ax.set_xticks(range(len(blocks)), [f"{b}\\n({b * TR:.0f} s)" for b in blocks])
ax.set(xlabel="block length in volumes", ylabel="r", title="default and dorsal attention networks, 95% intervals")
plt.show()
pd.DataFrame(intervals.round(3), index=blocks, columns=["2.5%", "97.5%"]).T
'''),
    md("""
The ordinary bootstrap gives an interval from 0.056 to 0.126. It widens as the blocks get longer, up to about 20 volumes (40 s), after which it stays at about 0.01 to 0.16. The width stops growing once a block is longer than the stretch over which neighbouring volumes resemble each other, so the plateau is where to choose the block length, and a block that is too short gives the same false precision as shuffling timepoints. With blocks of 20 volumes the interval only just excludes zero, in line with the circular-shift test of the same coupling in *Nulls*.

The interval describes how much the correlation would vary over other stretches of this film, watched by these 15 people, assuming the coupling is the same throughout. It says nothing about other people, which would need the individual data and a bootstrap over participants.

## What to report

A result from a permutation test is complete when a reader could repeat the test from the methods. Some habits that follow:

- report the null as *Nulls* describes, with the number of copies and the seed
- decide between one-sided and two-sided before looking, and say which
- give the p-value with the +1, so that none is zero, and make enough copies for the correction to be able to pass anything (more than the number of tests divided by the threshold for Bonferroni and Holm)
- say which correction was used, whether it controls the family-wise error rate or the false discovery rate, and how many tests the family held, leaving out regions without data
- with the maximum statistic, give the threshold, since it is the value a region had to pass
- report effect sizes with intervals that respect the autocorrelation, alongside the p-values
- remember what the group average allows, which is a statement about this film in these 15 people, not about people in general.

How to compare the boundaries of two segmentations, and which of these tests to use for them, comes next in *Boundary alignment*.
"""),
]


NB16 = [
    md(f"""
# Neural states with GSBS

{badge("16_gsbs")}

Brain activity during a film does not drift smoothly. Patterns across a region tend to stay similar for a while and then change, and GSBS (greedy state boundary search; Geerligs et al., 2021, 2022) finds where those changes happen. It divides a series of patterns into 'neural states', periods in which the pattern is relatively stable, and gives back the boundaries between them, how strong each boundary is, and the mean pattern of every state. In this notebook we fit GSBS and then look at what it found, with most of the attention on the state patterns. We cover:

- fitting GSBS with `fast_GSBS` from the `statesegmentation` package, and what its settings do
- choosing the number of states, and checking that the choice is not at the limit of the search
- what the fitted object holds, and how to use it with arrays of parcels
- state patterns as static figures, along the film, on the cortical surface, compared with one another, and at their boundaries
- state patterns as movies, with the data beside the state it is in, one frame per state, and a slider
- fitting several runs, and what `states.fit_gsbs` takes care of
- regions of interest rather than networks, and how their timescales and boundaries compare

We use the StudyForrest group average introduced in *Nulls* (15 people watching Forrest Gump, hyperaligned and averaged), and the first run of the film, 451 volumes of two seconds, across the whole cortex.
"""),
    code(SETUP),
    code(DRIVE),
    md("## Configuration"),
    code('''
import time
import pandas as pd
from fmri_basics import animate, datasets, interactive, plotting, runs, states, surface

sf = datasets.studyforrest_group(n_rois=400, networks=7)
TR, edges, table = sf["tr"], sf["edges"], sf["table"]
X = runs.zscore(sf["data"], edges)
nets = table["network"].to_numpy()
colours = surface.network_colours(400, 7)

run1 = runs.split(X, edges)[0]          # (400, 451), the first run
T1 = run1.shape[1]
print(run1.shape)
'''),
    md("""
The first time, `studyforrest_group` downloads the prepared parcel averages and region voxels from their public folder (about 14 MB, see *Nulls*); after that it reads them from disk.

## Fitting GSBS

GSBS works greedily. It starts with the whole run as one state and adds boundaries one at a time, each where it best separates the patterns before it from those after it, and it keeps every solution on the way, from one state up to `kmax`. For each number of states it computes the t-distance, a t statistic that compares the correlations between volumes in the same state with the correlations between volumes in neighbouring states, and the number of states with the highest t-distance is the one it chooses. With `statewise_detection=True` (the default) it can also place two boundaries in one step, around a new state inside an old one, and `finetune` lets every boundary move by a volume after each step.

GSBS takes time by features, the transpose of the arrays in this package, and cannot use parcels without data, so we leave those out. `kmax` should be comfortably above the number of states we expect; the authors suggest half the run, and a quarter is faster and, as we check below, enough here.
"""),
    code('''
try:
    from statesegmentation import fast_GSBS
except ImportError:
    %pip install -q "statesegmentation @ git+https://github.com/drgzkr/statesegmentation.git"
    from statesegmentation import fast_GSBS

ok = runs.valid_rows(run1)                 # the two parcels without data are left out
start = time.time()
gsbs = fast_GSBS(kmax=T1 // 4, x=run1[ok].T)
gsbs.fit(showProgressBar=False)
print(f"{gsbs.nstates} states in {T1} volumes ({time.time() - start:.0f} s)")
'''),
    md("""
## How many states

`gsbs.tdists` holds the t-distance for every number of states tried, with index `k` for `k` states. The best is the highest point of the curve. If it lies at or near `kmax`, the true best might lie beyond what was tried, and the fit has to be run again with a larger `kmax`. We count a fit as at its limit when it chose at least 90% of `kmax`.
"""),
    code('''
k = np.arange(len(gsbs.tdists))
fig, ax = plt.subplots(figsize=(7, 3))
ax.plot(k, gsbs.tdists, color="0.3")
ax.axvline(gsbs.nstates, color="tab:red", lw=1)
ax.axvline(gsbs.kmax, color="0.6", ls="--", lw=1)
ax.text(gsbs.kmax, ax.get_ylim()[1], " kmax", va="top", color="0.4", fontsize=8)
ax.set(xlabel="number of states", ylabel="t-distance", title=f"best: {gsbs.nstates} states")
plt.show()
print("at the limit:", gsbs.nstates >= 0.9 * gsbs.kmax)
'''),
    md("""
The curve rises quickly, peaks, and falls slowly, and the peak is far from `kmax`. To see what being at the limit looks like, we fit again with `kmax = 30`. GSBS can return one state more than `kmax`, because with statewise detection its last step can add two boundaries at once.
"""),
    code('''
too_small = fast_GSBS(kmax=30, x=run1[ok].T)
too_small.fit(showProgressBar=False)
print(too_small.nstates, "states with kmax =", too_small.kmax, "| at the limit:", too_small.nstates >= 0.9 * too_small.kmax)
'''),
    md("""
## What the fitted object holds

Everything GSBS found is in the fitted object, for the best number of states and, through the `get_` methods, for any other number it tried.
"""),
    code('''
held = pd.DataFrame([
    ("nstates", gsbs.nstates, "the chosen number of states"),
    ("tdists", gsbs.tdists.shape, "t-distance for every number of states (index k = k states)"),
    ("bounds", gsbs.bounds.shape, "non-zero at the first volume of every state; the value is the step that added it"),
    ("deltas", gsbs.deltas.shape, "the same as True or False"),
    ("states", gsbs.states.shape, "the state of every volume, counting from 1"),
    ("strengths", gsbs.strengths.shape, "1 minus the correlation between the patterns before and after each boundary"),
    ("state_patterns", gsbs.state_patterns.shape, "the mean pattern of every state: states by features"),
    ("all_bounds", gsbs.all_bounds.shape, "the boundaries of every solution (row k = k states)"),
    ("get_bounds(k), get_states(k), get_state_patterns(k), get_strengths(k)", "", "the same for k states"),
], columns=["attribute", "shape or value", "what it is"])
held.style.hide(axis="index").set_properties(**{"text-align": "left"})
'''),
    md("""
Two things need care when using them with the rest of this package. `state_patterns` is states by features, the transpose of our features-by-time convention (a state is a stretch of time), and it has only the parcels GSBS was given, so its rows no longer line up with the atlas table. We transpose it and put it back into the rows it came from, with NaN for the two parcels left out, which gives `(400, n_states)`. Indexing those patterns with `states` (which counts from 1) replaces every volume by its state's pattern and gives `(400, T)`, the data as the segmentation describes them. `deltas` gives the first volume of every new state, and counting the volumes of every state in `states` gives the durations.
"""),
    code('''
P = np.full((len(run1), len(gsbs.state_patterns)), np.nan)
P[ok] = gsbs.state_patterns.T               # (400, n_states), parcels in atlas order
S = P[:, gsbs.states - 1]                   # (400, T1), every volume replaced by its state's pattern
starts = np.flatnonzero(gsbs.deltas)        # first volume of every state but the first
durations = np.bincount(gsbs.states)[1:] * TR
print("patterns", P.shape, "| expanded", S.shape)
print(f"states last {durations.min():.0f} to {durations.max():.0f} s, median {np.median(durations):.0f} s")
'''),
    md("""
## State patterns, static

`plotting.state_patterns` draws the patterns along the film. Below, every state is a column as wide as it lasts, with the parcels sorted by network; above, the mean of every network in every state. The columns show at once how long the states are and which parcels set each one apart.
"""),
    code('''
fig = plotting.state_patterns(P, gsbs.bounds, nets, tr=TR, colours=colours,
                              title=f"StudyForrest run 1, {gsbs.nstates} states")
plt.show()
'''),
    md("""
Many states are carried by a few networks moving together, such as the visual and dorsal attention networks rising or falling as one.

On the cortical surface, every state is one map. `plotting.surface_grid` draws a column of values per map, here every state in order, with its duration above it, on one colour scale so that the maps can be compared.
"""),
    code('''
titles = [f"state {i + 1}, {d:.0f} s" for i, d in enumerate(durations)]
fig = plotting.surface_grid(P, titles, ncols=6, vmin=-1.5, vmax=1.5, label="state pattern",
                            suptitle="Every state of run 1, in order")
plt.show()
'''),
    md("""
States are defined by being different from their neighbours, but a state can resemble one much earlier or later. Correlating every state pattern with every other shows which states recur.
"""),
    code('''
similarity = np.corrcoef(P[ok].T)
fig, ax = plt.subplots(figsize=(6.2, 5.2))
n = len(similarity)
im = ax.imshow(similarity, cmap="RdBu_r", vmin=-1, vmax=1, extent=(0.5, n + 0.5, n + 0.5, 0.5))
ax.set(xlabel="state", ylabel="state", title="correlation between state patterns")
fig.colorbar(im, ax=ax, label="r")
plt.show()

np.fill_diagonal(similarity, np.nan)
i, j = np.unravel_index(np.nanargmax(np.triu(similarity, 2)), similarity.shape)
print(f"most similar states that are not neighbours: {i + 1} and {j + 1}, r = {similarity[i, j]:.2f}")
'''),
    md("""
The checkerboard says the run moves back and forth between a few kinds of pattern rather than through a series of unrelated ones, which is the starting point for clustering states (*State clusters*, later in the series).

A boundary is a change from one pattern to the next, so it can be drawn as the difference between them. Here are the six strongest boundaries, each as the pattern after it minus the pattern before.
"""),
    code('''
strength = gsbs.strengths[starts]
strongest = np.sort(np.argsort(strength)[::-1][:6])
change = P[:, strongest + 1] - P[:, strongest]
fig = plotting.surface_grid(change, [f"{starts[b] * TR:.0f} s, strength {strength[b]:.2f}" for b in strongest],
                            ncols=3, vmin=-2.5, vmax=2.5, label="after minus before",
                            suptitle="The six strongest boundaries")
plt.show()
'''),
    md("""
The fitted object also keeps every coarser solution. `get_state_patterns(8)`, `get_states(8)` and `get_bounds(8)` give the solution with eight states (or nine, as GSBS can add two boundaries at its last step), which shows the run at a coarser grain.
"""),
    code('''
P8 = np.full((len(run1), len(gsbs.get_state_patterns(8))), np.nan)
P8[ok] = gsbs.get_state_patterns(8).T
b8 = gsbs.get_bounds(8)
d8 = np.bincount(gsbs.get_states(8))[1:] * TR
fig = plotting.surface_grid(P8, [f"state {i + 1}, {d:.0f} s" for i, d in enumerate(d8)], ncols=5,
                            label="state pattern", suptitle=f"The same run in {P8.shape[1]} states")
plt.show()
fig = plotting.state_patterns(P8, b8, nets, tr=TR, colours=colours, title=f"{P8.shape[1]} states")
plt.show()
'''),
    md("""
## State patterns, animated

A movie shows the segmentation the way it unfolds. `animate.surface_movie` takes a dict of arrays and shows them one above the other on the same colour scale. With the data and the expanded state patterns, each frame shows the brain at that volume above the state it belongs to, so the data change from volume to volume while the state holds still until a boundary. The trace below is the boundary strength, with a line at every boundary, and the title names the state. Here are the first three minutes.
"""),
    code('''
label = gsbs.states
captions = [f"state {s} of {gsbs.nstates}" for s in label]
anim = animate.surface_movie({"data": run1, "state": S}, tr=TR, trace=gsbs.strengths,
                             trace_label="boundary\\nstrength", marks=starts, captions=captions,
                             frames=np.arange(90), vmin=-2, vmax=2, height=150, fps=6,
                             title="StudyForrest run 1")
animate.to_html(anim)
'''),
    md("""
With one frame per state, the movie becomes a summary of the run, the states in order and held for the same time each. `frames` picks the first volume of every state.
"""),
    code('''
per_state = animate.surface_movie(S, tr=TR, trace=gsbs.strengths, trace_label="boundary\\nstrength",
                                  marks=starts, frames=np.r_[0, starts], vmin=-1.5, vmax=1.5, height=180, fps=2,
                                  captions=[f"state {s}, {durations[s - 1]:.0f} s" for s in label],
                                  title="the states of run 1", label="state pattern")
animate.to_html(per_state)
'''),
    md("""
Both are saved like any movie from `animate`, as MP4 or GIF.
"""),
    code('''
results = datasets.data_dir() / "results"
results.mkdir(parents=True, exist_ok=True)
print(animate.save(per_state, results / "studyforrest_run1_states.mp4"))
'''),
    md("""
A slider lets you go through the states at your own pace. `interactive.time_slider` shows one map per volume of whatever it is given, here the expanded state patterns, with the state number below.
"""),
    code('''
interactive.time_slider(S, tr=TR, trace=label.astype(float), trace_name="state", vmin=-1.5, vmax=1.5)
'''),
    md("""
## Several runs

So far we have fitted one run. A film usually comes in several runs, and they are fitted one at a time, since the end of one run and the start of the next are minutes apart and every run was z-scored on its own, so a state that spans the gap would be an artefact of putting them together. In plain code that is a loop over the run edges.
"""),
    code('''
FIT_RUNS = 3
loop_fits = []
start = time.time()
for a, b in edges[:FIT_RUNS]:
    x = X[:, a:b]
    keep = runs.valid_rows(x)                    # parcels with data in this run
    g = fast_GSBS(kmax=(b - a) // 4, x=x[keep].T)
    g.fit(showProgressBar=False)
    loop_fits.append(g)
print(f"{FIT_RUNS} runs in {time.time() - start:.0f} s:", [int(g.nstates) for g in loop_fits], "states")
'''),
    md("""
The loop works, but it leaves several things to remember every time, and `states.fit_gsbs` is the one function in this package that wraps GSBS, to take care of them. It takes the concatenated data and the run edges, as everything else here does, and returns a list of ordinary `fast_GSBS` objects, one per run, so everything above applies to each of them. What it adds:

- the rows to leave out are those without data anywhere in the data, so every run is fitted on the same parcels and its state patterns line up with those of the other runs, which a loop that checks each run separately does not guarantee
- every object gets `rows`, the boolean index of the parcels it was fitted on, so its `state_patterns` can be put back into atlas order as we did above
- `kmax` can be a function of the run length, since runs differ (here from 338 to 542 volumes) and a single number can be generous for one run and at the limit for another
- it warns when a fit is at its limit, which the loop would pass over in silence
- any other setting goes on to `fast_GSBS` unchanged.
"""),
    code('''
fits = states.fit_gsbs(X[:, :edges[FIT_RUNS - 1, 1]], edges=edges[:FIT_RUNS], kmax=lambda n: n // 4)
pd.DataFrame({"volumes": [len(g.states) for g in fits], "kmax": [g.kmax for g in fits],
              "states": [len(g.state_patterns) for g in fits],
              "parcels": [int(g.rows.sum()) for g in fits],
              "median state (s)": [np.median(np.bincount(g.states)[1:]) * TR for g in fits]},
             index=[f"run {r}" for r in sf["runs"][:FIT_RUNS]])
'''),
    md("""
To work with all runs at once, the boundaries of the fits go back into one vector over the whole data, in the same order as the runs, and the state patterns into one array with a column per state.
"""),
    code('''
all_deltas = np.concatenate([g.deltas for g in fits])          # (T,) over the fitted runs
patterns = []
for g in fits:
    p = np.full((len(X), len(g.state_patterns)), np.nan)
    p[g.rows] = g.state_patterns.T
    patterns.append(p)
all_patterns = np.concatenate(patterns, axis=1)                # (400, states in all runs)
print(all_deltas.shape, int(all_deltas.sum()), "boundaries |", all_patterns.shape)
'''),
    md("""
## Regions of interest

The whole-brain segmentation above is one summary of the cortex, and a useful one, but it mixes regions that change at different speeds. Neural states form a hierarchy of timescales across the cortex, with short states in early sensory regions and long states in association cortex, prefrontal cortex above all (Baldassano et al., 2017; Geerligs et al., 2022). It is tempting to segment each functional network instead, but that hierarchy does not follow the borders of the networks. Regions of the same network tend to share boundaries, yet many networks hold a gradient of timescales of their own, which Geerligs et al. (2022) found in the auditory, sensorimotor, posterior default mode and fronto-parietal networks among others. A segmentation of a whole network's parcels mixes those timescales too, and its boundaries are those of whichever parts change most. For questions about timescales, the unit is a region small enough to sit at one level of the hierarchy.

`studyforrest_group` keeps the voxels of eight parcels of the same Schaefer atlas, chosen in advance, from early visual and auditory cortex to medial prefrontal cortex (`sf["roi_parcels"]` gives their names). Each is the parcel under a typical coordinate for its region and holds about 100 voxels (the motor parcel only 42, since part of it falls outside the data), close to the searchlights of about 100 voxels in that study. Geerligs et al. (2022) moved searchlights across the whole cortex to map the gradients in detail; parcels are coarser, but they come with the atlas we already use, and a parcel's states can be set beside its mean time series and its network without converting anything. We fit GSBS to the voxel patterns of each with `states.fit_gsbs`, within each of the first three runs; set `N_RUNS = 7` to use all of them, which takes about eight minutes instead of three.
"""),
    code('''
N_RUNS = 3
roi_edges = edges[:N_RUNS]
roi_fits = {}
start = time.time()
for name, voxels in sf["rois"].items():
    v = runs.zscore(voxels[:, :roi_edges[-1, 1]], roi_edges)
    roi_fits[name] = states.fit_gsbs(v, edges=roi_edges, kmax=lambda n: n // 4)
print(f"{len(roi_fits)} regions in {N_RUNS} runs, {time.time() - start:.0f} s")

def median_duration(g):
    return np.median(np.bincount(g.states)[1:]) * TR

per_run = pd.DataFrame({name: [median_duration(g) for g in fits] for name, fits in roi_fits.items()},
                       index=[f"run {r}" for r in sf["runs"][:N_RUNS]])
order = per_run.median().sort_values().index
fig, ax = plt.subplots(figsize=(7, 3.6))
for i, name in enumerate(order):
    ax.scatter(per_run[name], np.full(len(per_run), i), color="0.6", s=14)
    ax.plot([per_run[name].median()] * 2, [i - 0.3, i + 0.3], color="k", lw=2)
ax.set_yticks(range(len(order)), [f"{n} ({sf['rois'][n].shape[0]} voxels)" for n in order])
ax.set(xlabel="median state duration (s)", title="one dot per run, line at the median over runs")
plt.show()

parcel_durations = np.full(len(table), np.nan)
for name, parcel in sf["roi_parcels"].items():
    parcel_durations[table.loc[table["name"] == parcel, "id"].item() - 1] = per_run[name].median()
surface.plot_parcels(parcel_durations, cmap="viridis", vmin=10, vmax=30, label="median state duration (s)",
                     title="the eight parcels, coloured by their median state duration")
plt.show()
per_run.median().round(1).sort_values().to_frame("median over runs (s)").T
'''),
    md("""
The auditory and early visual regions change fastest and the medial prefrontal cortex slowest, with the others between, roughly the order the hierarchy predicts, although with three runs most of the middle regions lie within a few seconds of each other. The dots show how much a single run varies, which is why one run alone would be a poor basis for the comparison, and why more runs give a steadier order (with all seven, the early visual region is the fastest, at about 10 s, and the angular gyrus and anterior insula join the medial prefrontal cortex at the slow end). The default network spans much of this range, with the precuneus near the middle, the angular gyrus slower and the medial prefrontal cortex at the top, so its mean would describe none of them.

The boundaries themselves show how the regions relate. Here are the boundaries of every region in run 1, ordered from fast to slow, with the whole-brain boundaries above.
"""),
    code('''
rows_b = {"whole brain": gsbs.bounds > 0}
rows_b.update({name: roi_fits[name][0].bounds > 0 for name in order})
fig, ax = plt.subplots(figsize=(12, 3.8))
for i, (name, b) in enumerate(rows_b.items()):
    ax.eventplot(np.flatnonzero(b) * TR, lineoffsets=-i, linelengths=0.7, colors="0.2" if i == 0 else "C0")
ax.set_yticks(-np.arange(len(rows_b)), list(rows_b))
ax.set_xlabel("time in run 1 (s)")
plt.show()
'''),
    md("""
Many boundaries of the slow regions line up with a boundary in the fast ones, and some fall across several regions at once, while many boundaries of the fast regions appear nowhere else. That is what a partially nested hierarchy looks like, and how to measure it is the subject of *Boundary alignment*.

A region's states are plotted with the same functions as the whole brain's, from `state_patterns.T` directly, since a region's voxels all have data. Without parcels there are no networks to sort by, and the voxels stay in the order they came in, but the comparison of a fast and a slow region shows the difference in grain directly.
"""),
    code('''
for name in ("early visual", "medial prefrontal"):
    g = roi_fits[name][0]
    fig = plotting.state_patterns(g.state_patterns.T, g.bounds, tr=TR,
                                  title=f"{name}, run 1, {g.nstates} states")
    plt.show()
'''),
    md("""
A few runs of one group average, in eight regions, demonstrate the method rather than test the hierarchy; whether differences like these are more than chance needs the nulls from *Nulls*.

The plotting methods that come with the GSBS object itself, `plot_summary` and `plot_time_by_time_corr_mtx`, are shown in *Animations and interactive figures*.
"""),
]


NOTEBOOKS.update({
    "00_getting_the_data": NB00,
    "01_nifti_as_numpy": NB01,
    "02_atlases": NB02,
    "03_region_data": NB03,
    "04_cleaning_and_qc": NB04,
    "05_surface_maps": NB05,
    "06b_animations_and_interactive": NB06B,
    "14_nulls": NB14,
    "15_p_values": NB15,
    "16_gsbs": NB16,
})

if __name__ == "__main__":
    force = "--force" in sys.argv
    for name, cells in NOTEBOOKS.items():
        write(name, cells, force=force)
