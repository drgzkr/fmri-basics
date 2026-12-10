"""Run notebooks top to bottom and report failures, without saving their outputs.

    python tools/run_notebooks.py                     # every notebook in notebooks/
    python tools/run_notebooks.py 01_nifti_as_numpy   # some of them

Outputs are discarded on purpose: committed notebooks carry no outputs (see build_notebooks.py).
Set SAVE_TO=<folder> to keep executed copies elsewhere for a look, and KERNEL=<name> to run them
in a kernel other than python3.
"""
import os
import sys
import time
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def run(path: Path) -> bool:
    nb = nbf.read(path, as_version=4)
    t0 = time.time()
    try:
        NotebookClient(nb, timeout=1200, kernel_name=os.environ.get("KERNEL", "python3"),
                       resources={"metadata": {"path": str(path.parent)}}).execute()
        ok = True
        print(f"ok    {path.name} ({time.time() - t0:.0f} s)")
    except Exception as e:  # report and carry on with the next notebook
        ok = False
        print(f"FAIL  {path.name}: {str(e).strip().splitlines()[-1][:300]}")
    if os.environ.get("SAVE_TO"):
        out = Path(os.environ["SAVE_TO"]) / path.name
        out.parent.mkdir(parents=True, exist_ok=True)
        nbf.write(nb, out)
    return ok


if __name__ == "__main__":
    names = sys.argv[1:]
    paths = [ROOT / "notebooks" / f"{n}.ipynb" for n in names] if names else \
        sorted((ROOT / "notebooks").glob("[0-9]*.ipynb"))
    results = [run(p) for p in paths]
    sys.exit(0 if all(results) else 1)
