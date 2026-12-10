"""Show what was changed by hand in the built notebooks (for example in Colab), cell by cell.

    python tools/notebook_edits.py                  # every notebook edited since it was built
    python tools/notebook_edits.py 03_region_data   # one of them
    python tools/notebook_edits.py --since 7259dbc  # compare with the notebooks at a commit

Each built notebook carries a hash of its cells. For a notebook whose cells no longer match it, we
look back through git for the last commit in which the notebook was still as built, and print the
differences in cell sources (outputs are ignored), followed by any to-do lines. Carry the edits
into tools/build_notebooks.py and rebuild with ``--force``.
"""
import difflib
import subprocess
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from build_notebooks import edited_since_build  # noqa: E402


def cells_as_text(nb) -> list[str]:
    lines = []
    for i, c in enumerate(nb.cells):
        lines.append(f"=== cell {i} ({c.cell_type})")
        lines += c.source.splitlines()
    return lines


def at_commit(rel: str, rev: str):
    try:
        text = subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout
    except subprocess.CalledProcessError:
        return None
    return nbf.reads(text, as_version=4)


def last_built(rel: str):
    revs = subprocess.run(["git", "log", "--format=%h", "--", rel], cwd=ROOT, capture_output=True,
                          text=True, check=True).stdout.split()
    for rev in revs:
        nb = at_commit(rel, rev)
        if nb is not None and "fmri_basics" in nb.metadata and not edited_since_build(nb):
            return rev, nb
    return None, None


def report(path: Path, since: str | None) -> None:
    rel = str(path.relative_to(ROOT))
    nb = nbf.read(path, as_version=4)
    if since:
        rev, base = since, at_commit(rel, since)
    elif edited_since_build(nb):
        rev, base = last_built(rel)
    else:
        return
    if base is None:
        print(f"##### {path.stem}: no built version found; pass --since <commit>")
        return
    diff = list(difflib.unified_diff(cells_as_text(base), cells_as_text(nb),
                                     f"{path.stem} as built ({rev})", f"{path.stem} now",
                                     lineterm="", n=2))
    if not diff:
        return
    print(f"##### {path.stem}")
    print("\n".join(diff))
    todos = [l[1:].strip() for l in diff if l.startswith("+") and not l.startswith("+++")
             and ("todo" in l.lower() or "- [ ]" in l)]
    if todos:
        print("\nTo-dos:\n" + "\n".join(f"  {t}" for t in todos))
    print()


if __name__ == "__main__":
    args = sys.argv[1:]
    since = None
    if "--since" in args:
        i = args.index("--since")
        since = args[i + 1]
        del args[i:i + 2]
    paths = [ROOT / "notebooks" / f"{a}.ipynb" for a in args] or sorted((ROOT / "notebooks").glob("*.ipynb"))
    for p in paths:
        report(p, since)
