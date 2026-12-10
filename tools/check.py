"""Everything to check before a commit, in one command. Offline unless ``--run`` is given.

    python tools/check.py          # tests, docstrings, function index, notebooks, prose
    python tools/check.py --run    # and run every notebook top to bottom (downloads data)

Exits 1 if anything fails; each failure says how to fix it.
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))

import nbformat as nbf  # noqa: E402

import build_api  # noqa: E402
import build_notebooks as bn  # noqa: E402

# Rules for prose in Dora's voice (see the dora-voice skill); code spans are ignored.
PROSE_RULES = [
    (r"—|\s–\s", "em dash or spaced en dash: use a comma, a full stop or brackets"),
    (r"\bvery\b", '"very"'),
    (r"\bclearly\b", '"clearly"'),
    (r"\bmatters\b", 'a sentence built around "matters"'),
    (r"\b(named|naming)\b", '"name" as a verb'),
    (r"\b[Nn]otebooks? \d", "a notebook referred to by number: use its title"),
    (r"\b(color|colors|colored|center|centered|analyze[ds]?|behavior|normalized?|"
     r"organize[ds]?|modeling|labeled|gray)\b", "American spelling"),
]


def prose_problems(text: str):
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    text = re.sub(r"`[^`]*`", "", text)
    text = re.sub(r"\]\([^)]*\)", "]", text)          # link targets
    for pattern, why in PROSE_RULES:
        for m in re.finditer(pattern, text):
            start = max(0, m.start() - 40)
            yield why, text[start:m.end() + 40].replace("\n", " ")


def check_tests():
    r = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, capture_output=True, text=True)
    last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr.strip()
    return [] if r.returncode == 0 else [f"tests: {last} (run pytest)"], last


def check_docstrings():
    out = []
    for module in build_api.MODULES:
        for name, obj in build_api.public_functions(module):
            if not (obj.__doc__ or "").strip():
                out.append(f"docstring missing: {module}.{name}")
    return out


def check_api():
    current = build_api.OUT.read_text() if build_api.OUT.exists() else ""
    return [] if current == build_api.render() else ["docs/API.md is out of date: run python tools/build_api.py"]


def check_notebooks():
    out = []
    for name, cells in bn.NOTEBOOKS.items():
        path = ROOT / "notebooks" / f"{name}.ipynb"
        built = bn.build(name, cells)
        if not path.exists():
            out.append(f"{name}: not built (python tools/build_notebooks.py)")
            continue
        nb = nbf.read(path, as_version=4)
        if bn.source_hash(nb) == bn.source_hash(built):
            if any(c.get("outputs") for c in nb.cells if c.cell_type == "code"):
                out.append(f"{name}: has outputs (saved from a run); python tools/build_notebooks.py strips them")
        elif bn.edited_since_build(nb):
            out.append(f"{name}: edited by hand since it was built (python tools/notebook_edits.py "
                       f"{name}, carry the edits into the builder, then build with --force)")
        else:
            out.append(f"{name}: older than the builder (python tools/build_notebooks.py)")
    return out


def check_prose():
    out = []
    texts = [(f"builder, {name}", c.source) for name, cells in bn.NOTEBOOKS.items()
             for c in cells if c.cell_type == "markdown"]
    texts += [(f, (ROOT / f).read_text()) for f in ("README.md",)]
    for where, text in texts:
        for why, context in prose_problems(text):
            out.append(f"prose ({where}): {why}: ...{context}...")
    return out


if __name__ == "__main__":
    problems, summary = check_tests()
    print(f"tests       {summary}")
    for label, fn in (("docstrings", check_docstrings), ("API index", check_api),
                      ("notebooks", check_notebooks), ("prose", check_prose)):
        found = fn()
        print(f"{label:<11} {'ok' if not found else f'{len(found)} problem(s)'}")
        problems += found
    if "--run" in sys.argv:
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "run_notebooks.py")], cwd=ROOT)
        print(f"{'run':<11} {'ok' if r.returncode == 0 else 'failed'}")
        if r.returncode:
            problems.append("a notebook failed to run (see above)")
    if problems:
        print("\n" + "\n".join(problems))
        sys.exit(1)
