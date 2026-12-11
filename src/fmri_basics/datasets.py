"""Getting open naturalistic fMRI data onto disk, with nothing but HTTP.

Every function downloads a file once into ``data_dir()`` and returns its local path. Only
public URLs are contacted and nothing about the user is sent. For datasets distributed with
DataLad (CNeuroMod, StudyForrest's aligned data), see the *Getting the data* tutorial, which shows the DataLad route.

Datasets here:

- ``pixar``: nilearn's development fMRI sample, adults watching Pixar's "Partly Cloudy"
  (Richardson et al., 2018). fMRIPrep, MNI space, 4 mm, 168 volumes at TR 2 s. Small and fast,
  used for the basics.
- ``narratives``: Narratives (Nastase et al., 2021) spoken stories, AFNI-cleaned, MNI space,
  served from the FCP-INDI bucket. Several stories with many listeners each.
- ``openneuro_files`` / ``openneuro_get``: any file of any OpenNeuro dataset (raw BIDS), listed
  through the public S3 bucket. StudyForrest is ``ds000113``.
- ``studyforrest_group``: StudyForrest averaged over 15 participants after hyperalignment, with
  annotations of the film, from a public Google Drive folder; streamed into parcel averages.
"""
from __future__ import annotations

import os
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

PIXAR_TR = 2.0  # from the dataset description; the headers say 1 with no units
NARRATIVES_TR = 1.5
_NARRATIVES = ("https://fcp-indi.s3.amazonaws.com/data/Projects/narratives/derivatives/"
               "afni-nosmooth/{sub}/func/{sub}_task-{task}_space-MNI152NLin2009cAsym_"
               "res-native_desc-clean_bold.nii.gz")
_NARRATIVES_EVENTS = ("https://fcp-indi.s3.amazonaws.com/data/Projects/narratives/"
                      "{sub}/func/{sub}_task-{task}_events.tsv")
_OPENNEURO = "https://s3.amazonaws.com/openneuro.org"


def data_dir() -> Path:
    """Download folder: ``$FMRI_BASICS_DATA`` if set, else ``~/fmri_basics_data``. In Colab,
    point it at a Drive folder to keep downloads between sessions."""
    return Path(os.environ.get("FMRI_BASICS_DATA") or Path.home() / "fmri_basics_data")


def download(url: str, dest, quiet: bool = False) -> Path:
    """Download ``url`` to ``dest`` unless it is already there; partial files never count."""
    dest = Path(dest)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=120) as r:
        if "drive.usercontent.google.com" in url:
            _refuse_html(r, url)
        _save_stream(r, part, dest.name, quiet)
    part.rename(dest)
    return dest


def _save_stream(r, part, name, quiet):
    with open(part, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if not quiet and total:
                print(f"\r{name}: {done / 1e6:.0f} of {total / 1e6:.0f} MB", end="")
    if not quiet and total:
        print()


def pixar(n_subjects: int = 1, age_group: str = "adult") -> dict:
    """nilearn's Pixar movie data: ``{'bold': [paths], 'confounds': [paths], 'tr': 2.0}``.
    ``age_group`` is ``'adult'`` or ``'child'``; children move more, which suits examples of
    motion and scrubbing. Each scan is about 5 MB (4 mm, 168 volumes)."""
    from nilearn import datasets
    if age_group not in ("adult", "child"):
        raise ValueError("age_group is 'adult' or 'child'.")
    for group in (age_group, age_group + "s", age_group + "ren"):  # nilearn versions disagree
        try:
            d = datasets.fetch_development_fmri(n_subjects=n_subjects, age_group=group, verbose=0)
            break
        except ValueError:
            continue
    else:
        raise RuntimeError(f"nilearn rejected every spelling of the age group {age_group!r}.")
    return {"bold": list(d.func), "confounds": list(d.confounds), "tr": PIXAR_TR}


def narratives(sub: str = "sub-151", task: str = "sherlock", events: bool = True) -> dict:
    """One Narratives scan (AFNI-cleaned, MNI): ``{'bold': path, 'events': path or None, 'tr': 1.5}``.

    Example pairs: ``('sub-151', 'sherlock')`` (18 min recall of Sherlock, 724 volumes),
    ``('sub-041', 'tunnel')`` (26 min, 1040 volumes). The participants table on OpenNeuro
    (``ds002345``) lists who heard which story.
    """
    folder = data_dir() / "narratives" / sub
    bold = download(_NARRATIVES.format(sub=sub, task=task), folder / f"{sub}_task-{task}_bold.nii.gz")
    ev = None
    if events:
        try:
            ev = download(_NARRATIVES_EVENTS.format(sub=sub, task=task),
                          folder / f"{sub}_task-{task}_events.tsv", quiet=True)
        except OSError:
            ev = None
    return {"bold": bold, "events": ev, "tr": NARRATIVES_TR}


def openneuro_files(dataset: str, prefix: str = "") -> list[tuple[str, int]]:
    """``(path, size in bytes)`` of every file in an OpenNeuro dataset under ``prefix``
    (e.g. ``openneuro_files('ds000113', 'sub-01/ses-movie/func/')``)."""
    out, token = [], None
    ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
    while True:
        q = {"list-type": "2", "prefix": f"{dataset}/{prefix}"}
        if token:
            q["continuation-token"] = token
        with urllib.request.urlopen(f"{_OPENNEURO}?{urllib.parse.urlencode(q)}", timeout=60) as r:
            root = ET.fromstring(r.read())
        for c in root.findall("s:Contents", ns):
            key = c.find("s:Key", ns).text
            out.append((key[len(dataset) + 1:], int(c.find("s:Size", ns).text)))
        token_el = root.find("s:NextContinuationToken", ns)
        if token_el is None:
            return out
        token = token_el.text


def gunzipped_size(url: str) -> int:
    """Size in bytes of a ``.gz`` file once unzipped, without downloading it. A gzip file ends
    with its unzipped size modulo 4 GiB, so we read only its last four bytes. Files that unzip to
    more than 4 GiB come out wrong."""
    req = urllib.request.Request(url, headers={"Range": "bytes=-4"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return int.from_bytes(r.read()[-4:], "little")


def openneuro_url(dataset: str, path: str) -> str:
    """Public URL of one file of an OpenNeuro dataset."""
    return f"{_OPENNEURO}/{dataset}/{urllib.parse.quote(path)}"


def openneuro_get(dataset: str, path: str, quiet: bool = False) -> Path:
    """Download one file of an OpenNeuro dataset to ``data_dir()/openneuro/<dataset>/<path>``."""
    return download(openneuro_url(dataset, path),
                    data_dir() / "openneuro" / dataset / path, quiet=quiet)


# StudyForrest group average, as shared with the paper on anti-correlated neural states
# (Gözükara et al., eLife reviewed preprint RP109116): one public Google Drive folder.
STUDYFORREST_TR = 2.0
STUDYFORREST_RUNS = (1, 2, 3, 5, 6, 7, 8)   # run 4 fitted the hyperalignment, so it is left out
STUDYFORREST_FOLDER = "https://drive.google.com/drive/folders/19jTSrqx_oRhePIdfASjliNDTiXSAn1ft"
_SF_RUNS = {1: "16XWr-mU_nFb0sUVmvXT-ranbJWZOFJ7B", 2: "1HEFypaqFtBpGThcyjL8k-R5075eJ6Bls",
            3: "1kj70lVyzxd4WbPC7qorCtqgqvVg9_rUB", 4: "1jZk3IN7xrfGNVmkjb17Zq923oZfnjuf_",
            5: "1wDd7AhnY3O84ujhlLYVxTOM0rO1MMw0R", 6: "1rMyYgzZ9uA458OjIxrKrjNmNhJF7YkKO",
            7: "1krNwiKM4CFTqubmuUNT0NjmZXGVvoOL4", 8: "1c5uNFB-h2XcEmK7EP9uQdjgbtLffax4h"}
_SF_ANNOTATIONS = "1n4qkGFjGmkY9YZ2-7VKzZGaeQ2GKd03u"
_SF_REFERENCE = "1Z49j4xcQ_ZQCCD2lTR9aknxYkGw4t50H"   # one hyperaligned run, read for its header only
# The parcel averages (Schaefer 400 x 7) and the voxels of STUDYFORREST_ROIS for every run, in one
# file of about 15 MB, made by tools/make_studyforrest_prepared.py from what studyforrest_group
# computes. When it is set, the loader starts from it instead of streaming 7 GB.
_SF_PREPARED = "1HanBwDpn0jkPozjrcq4gVYHVmjfR5dJB"


def drive_url(file_id: str) -> str:
    """Direct download URL of a publicly shared Google Drive file (no virus-scan page)."""
    return f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"


def _refuse_html(r, url: str) -> None:
    """Google Drive answers with a web page instead of the file when the file's download quota is
    used up, or when it cannot be reached; stop with a message that says so."""
    if "text/html" not in (r.headers.get("Content-Type") or ""):
        return
    page = r.read(20000).decode("utf8", "replace")
    if "Too many users" in page or "Quota exceeded" in page:
        raise OSError(
            "Google Drive refuses this download for now: the file has been downloaded too often "
            "recently (its download quota), which resets within 24 hours. Runs already processed are "
            f"kept in {data_dir()}, so running the cell again later continues where it stopped; in "
            "Colab, set KEEP_ON_DRIVE = True in the cell near the top of the notebook so they survive the "
            "session.")
    raise OSError(f"Expected a file but got a web page from {url}; the link may have changed or "
                  "the file may no longer be shared.")


def _first_bytes(url: str, n: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{n - 1}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        _refuse_html(r, url)
        return r.read(n)


def _read_exactly(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise OSError(f"Download ended early ({len(buf)} of {n} bytes).")
        buf += chunk
    return bytes(buf)


def stream_parcel_means(url: str, labels, n_rois: int, quiet: bool = False, keep=None):
    """Parcel means of a 4-D ``.npy`` array ``(x, y, z, T)`` read straight from ``url``, without
    keeping the file: ``(n_rois, T)``, the number of voxels averaged in each parcel, and, for every
    boolean ``(x, y, z)`` mask in the dict ``keep``, the time series of its voxels with data,
    ``{name: (n_voxels, T)}``.

    A C-ordered array stores each voxel's time series in one piece, so the file is read a block
    of voxels at a time and every block is added into its parcels. Voxels that are zero
    throughout (outside the data's mask) or not finite are left out. ``labels`` is the
    ``(x, y, z)`` atlas on the array's grid, 0 outside the parcels."""
    import numpy as np
    labels = np.asarray(labels).ravel()
    keep = {k: np.asarray(m, bool).ravel() for k, m in (keep or {}).items()}
    kept = {k: [] for k in keep}
    with urllib.request.urlopen(url, timeout=300) as r:
        _refuse_html(r, url)
        version = np.lib.format.read_magic(r)
        read_header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                       else np.lib.format.read_array_header_2_0)
        shape, fortran, dtype = read_header(r)
        if fortran or len(shape) != 4 or int(np.prod(shape[:3])) != labels.size:
            raise ValueError(f"Expected a C-ordered (x, y, z, T) array on the atlas grid, got "
                             f"shape {shape} (fortran order: {fortran}).")
        T = shape[3]
        sums, counts = np.zeros((n_rois, T)), np.zeros(n_rois, int)
        block = max(1, (64 << 20) // (T * dtype.itemsize))
        for start in range(0, labels.size, block):
            stop = min(start + block, labels.size)
            x = np.frombuffer(_read_exactly(r, (stop - start) * T * dtype.itemsize), dtype)
            x = x.reshape(stop - start, T)
            has_data = np.isfinite(x).all(axis=1) & (x != 0).any(axis=1)
            for k, m in keep.items():
                sel = m[start:stop] & has_data
                if sel.any():
                    kept[k].append(x[sel].astype(np.float32))
            lab = labels[start:stop]
            use = (lab > 0) & has_data
            if use.any():
                lab, xs = lab[use], x[use]
                order = np.argsort(lab, kind="stable")
                parcels, first = np.unique(lab[order], return_index=True)
                sums[parcels - 1] += np.add.reduceat(xs[order], first, axis=0)
                counts[parcels - 1] += np.diff(np.r_[first, len(order)])
            if not quiet:
                print(f"\r  {stop / labels.size:4.0%}", end="")
    if not quiet:
        print()
    with np.errstate(invalid="ignore", divide="ignore"):
        means = sums / counts[:, None]
    means[counts == 0] = np.nan
    kept = {k: (np.concatenate(v) if v else np.zeros((0, T), np.float32)) for k, v in kept.items()}
    return means, counts, kept


# Regions of interest kept as voxels by ``studyforrest_group``: parcels of the Schaefer atlas (400
# parcels, 7 networks, left hemisphere), from early sensory to association cortex. Each is the
# parcel under an approximate MNI coordinate for that region.
STUDYFORREST_ROIS = {
    "early visual": "7Networks_LH_Vis_18",
    "auditory": "7Networks_LH_SomMot_2",
    "motor": "7Networks_LH_SomMot_26",
    "anterior insula": "7Networks_LH_SalVentAttn_FrOperIns_5",
    "angular gyrus": "7Networks_LH_Default_Par_4",
    "precuneus": "7Networks_LH_Default_pCunPCC_11",
    "lateral prefrontal": "7Networks_LH_Cont_PFCl_5",
    "medial prefrontal": "7Networks_LH_Default_PFC_9",
}


def _unpack_prepared(path, folder) -> None:
    """Write the per-run cache files of ``studyforrest_group`` from the prepared file, keeping any
    region already cached that the file does not hold."""
    import numpy as np
    with np.load(path) as z:
        per_run = {}
        for k in z.files:
            run, kind, name = k.split("|", 2)
            per_run.setdefault((run, kind), {})[name] = z[k]
    for (run, kind), arrays in per_run.items():
        target = folder / {"parcels": f"{run}_schaefer400x7.npz", "rois": f"{run}_rois.npz",
                           "annotations": f"{run}_annotations.npz"}[kind]
        if kind == "rois" and target.exists():
            with np.load(target) as old:
                arrays = {**{k: old[k] for k in old.files}, **arrays}
        part = target.with_name(target.name + ".part.npz")
        np.savez_compressed(part, **arrays)
        part.rename(target)


def studyforrest_group(n_rois: int = 400, networks: int = 7, runs=STUDYFORREST_RUNS,
                       rois=STUDYFORREST_ROIS, quiet: bool = False) -> dict:
    """StudyForrest (Hanke et al., 2016) averaged over 15 participants who watched Forrest Gump:
    ``{'data': (n_rois, T), 'edges': (n_runs, 2), 'runs', 'tr': 2.0, 'annotations': {name: (T,) or
    (k, T)}, 'table': parcel table, 'voxels': (n_rois,), 'rois': {name: (n_voxels, T)},
    'roi_parcels': {name: parcel name}}``.

    The group average was made for the paper on anti-correlated neural states (Gözükara et al.,
    eLife reviewed preprint RP109116), which describes it in full: denoised by Liu et al. (2019)
    with a 200 s high-pass, normalised to MNI space (3 mm), z-scored per voxel and run,
    hyperaligned on run 4 with searchlight hyperalignment, and averaged. Run 4 is left out, as
    in the paper. It is shared in one public Drive folder (``STUDYFORREST_FOLDER``).

    For the default atlas (400 parcels, 7 networks) and regions, the parcel averages and region
    voxels of every run come from one prepared file of about 15 MB in the same folder. Otherwise,
    or for anything that file does not hold, each run is streamed: a run is a 1 GB voxel array,
    averaged into Schaefer parcels while it downloads
    (``stream_parcel_means``), and the voxels of every region in ``rois`` (``{name: parcel name}``,
    parcels of the same atlas, about 100 voxels each) are kept as they pass, so nothing large is written to disk. Results are kept in ``data_dir()/studyforrest_group/`` and
    later calls read them from there; asking for a region that is not stored streams the runs
    again. Runs are concatenated in order, with ``edges`` marking them; parcels are the plain mean
    of their voxels, and neither they nor the region voxels are z-scored again.

    ``annotations`` holds the stimulus annotations used in that paper, concatenated over the same
    runs: ``event`` (narrative event boundaries from independent raters, Ben-Yakov & Henson,
    2018), ``shot`` (cuts), ``location2`` and ``location3`` (changes of location at two levels;
    these three from Häusler & Hanke, 2016), all 1 at a boundary and 0 elsewhere; ``speech``;
    ``mfcc`` (change in the sound from one volume to the next, Oetringer et al., 2024),
    ``normdiff`` (change in the picture) and ``alexnet`` (change in the eight layers of AlexNet,
    ``(8, T)``). The paper describes them as delayed by 4.5 s for the haemodynamic response;
    check the delay on the data before relying on it."""
    import numpy as np
    from . import atlas as _atlas
    from .runs import edges_from_lengths
    runs = tuple(int(r) for r in runs)
    rois = dict(rois or {})
    folder = data_dir() / "studyforrest_group"
    folder.mkdir(parents=True, exist_ok=True)
    schaefer, table = _atlas.fetch_schaefer(n_rois, networks)
    missing = sorted(set(rois.values()) - set(table["name"]))
    if missing:
        raise ValueError(f"Not parcels of Schaefer {n_rois} x {networks}: {missing}")
    parcel_id = dict(zip(table["name"], table["id"]))
    key = {k: f"{k}|schaefer{n_rois}x{networks}|{rois[k]}" for k in rois}
    grid = None
    per_run, per_roi, voxels = [], {k: [] for k in rois}, None

    def needs_data(run):
        if not (folder / f"run-{run}_annotations.npz").exists():
            return True
        cached = folder / f"run-{run}_schaefer{n_rois}x{networks}.npz"
        roi_file = folder / f"run-{run}_rois.npz"
        if not cached.exists() or (rois and not roi_file.exists()):
            return True
        with np.load(roi_file) as f:
            return any(key[k] not in f.files for k in rois)

    if _SF_PREPARED and (n_rois, networks) == (400, 7) and any(needs_data(r) for r in runs):
        try:
            prepared = download(drive_url(_SF_PREPARED), folder / "StudyForrest_group_prepared.npz",
                                quiet=quiet)
            _unpack_prepared(prepared, folder)
        except OSError as err:
            import warnings
            warnings.warn(f"The prepared file could not be downloaded ({err}); using what is "
                          "already on disk and streaming the rest.", stacklevel=2)
    for run in runs:
        cached = folder / f"run-{run}_schaefer{n_rois}x{networks}.npz"
        roi_file = folder / f"run-{run}_rois.npz"
        have = set()
        if roi_file.exists():
            with np.load(roi_file) as f:
                have = {k for k in rois if key[k] in f.files}
        if not cached.exists() or have != set(rois):
            if grid is None:
                import io
                import nibabel as nib
                hdr = nib.Nifti1Header.from_fileobj(io.BytesIO(_first_bytes(drive_url(_SF_REFERENCE), 352)))
                shape, affine = tuple(hdr.get_data_shape()[:3]), hdr.get_best_affine()
                labels = _atlas.resample_labels(schaefer.data, schaefer.affine, shape, affine)
                grid = (labels, {k: labels == parcel_id[rois[k]] for k in rois})
            if not quiet:
                print(f"run {run}: averaging into {n_rois} parcels while downloading (about 1 GB)")
            means, counts, kept = stream_parcel_means(drive_url(_SF_RUNS[run]), grid[0], n_rois,
                                                      quiet=quiet, keep=grid[1])
            for path, arrays in ((cached, dict(data=means.astype(np.float32), voxels=counts)),
                                 (roi_file, {key[k]: v for k, v in kept.items()})):
                part = path.with_name(path.name + ".part.npz")
                np.savez_compressed(part, **arrays)
                part.rename(path)
        with np.load(cached) as f:
            per_run.append(f["data"].astype(float))
            voxels = f["voxels"] if voxels is None else np.minimum(voxels, f["voxels"])
        if rois:
            with np.load(roi_file) as f:
                for k in rois:
                    per_roi[k].append(f[key[k]].astype(float))
    if not all((folder / f"run-{r}_annotations.npz").exists() for r in runs):
        ann_path = download(drive_url(_SF_ANNOTATIONS), folder / "StudyForrest_annotations.npy", quiet=True)
        raw = np.load(ann_path, allow_pickle=True).item()
        for r in raw:
            np.savez_compressed(folder / f"run-{r}_annotations.npz",
                                **{name: np.asarray(v, float) for name, v in raw[r].items()})
    raw = {}
    for r in runs:
        with np.load(folder / f"run-{r}_annotations.npz") as f:
            raw[r] = {name: f[name] for name in f.files}
    annotations = {name: np.concatenate([np.asarray(raw[r][name], float) for r in runs], axis=-1)
                   for name in raw[runs[0]]}
    for name in ("event", "shot", "location2", "location3", "speech"):
        annotations[name] = (annotations[name] != 0).astype(int)
    rois_out = {}
    for k, parts in per_roi.items():
        n = min(p.shape[0] for p in parts)
        if any(p.shape[0] != n for p in parts):
            raise ValueError(f"Region {k!r} has a different number of voxels with data in different runs.")
        rois_out[k] = np.concatenate(parts, axis=1)
    return {"data": np.concatenate(per_run, axis=1),
            "edges": edges_from_lengths([d.shape[1] for d in per_run]),
            "runs": runs, "tr": STUDYFORREST_TR, "annotations": annotations,
            "table": table, "voxels": voxels, "rois": rois_out, "roi_parcels": rois}
