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
    with urllib.request.urlopen(url, timeout=120) as r, open(part, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if not quiet and total:
                print(f"\r{dest.name}: {done / 1e6:.0f} of {total / 1e6:.0f} MB", end="")
    if not quiet and total:
        print()
    part.rename(dest)
    return dest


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
