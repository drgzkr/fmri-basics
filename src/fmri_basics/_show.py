"""Print the code of package functions inside a notebook, so readers see what they are calling.

    from fmri_basics import show, roi, plotting
    show(roi.roi_means)                      # code open
    show(plotting.carpet, collapsed=True)    # one line, click to open

Every function here takes and returns plain numpy arrays and DataFrames, so the simplest way to
adapt one is to copy its code into a cell, change it, and call your version instead.
"""
import html
import inspect
from pathlib import Path


def _location(fn) -> str:
    try:
        path = Path(inspect.getsourcefile(fn))
        line = inspect.getsourcelines(fn)[1]
    except (TypeError, OSError):
        return ""
    parts = path.parts
    rel = "/".join(parts[parts.index("fmri_basics"):]) if "fmri_basics" in parts else path.name
    return f"{rel}, line {line}"


def _name(fn) -> str:
    module = fn.__module__.rsplit(".", 1)[-1]
    return f"{module}.{fn.__qualname__}"


def _html(fn, collapsed: bool) -> str:
    source = inspect.getsource(fn)
    try:
        from pygments import highlight
        from pygments.formatters import HtmlFormatter
        from pygments.lexers import PythonLexer
        body = highlight(source, PythonLexer(), HtmlFormatter(noclasses=True, style="default",
                                                               nobackground=True))
    except ImportError:
        body = f"<pre>{html.escape(source)}</pre>"
    summary = (f"<code style='font-weight:bold'>{_name(fn)}</code>"
               f" <span style='color:#888'>{_location(fn)}</span>")
    return (f"<details{'' if collapsed else ' open'} style='margin:0.2em 0'>"
            f"<summary style='cursor:pointer'>{summary}</summary>"
            f"<div style='border-left:3px solid #ccc;padding-left:0.8em;font-size:0.9em'>{body}</div>"
            f"</details>")


def show(*functions, collapsed: bool = False) -> None:
    """Show the source of each function: highlighted HTML in a notebook, plain text elsewhere.
    With ``collapsed=True`` only the function's name shows until it is clicked."""
    try:
        from IPython import get_ipython
        from IPython.display import HTML, display
        in_notebook = get_ipython() is not None and hasattr(get_ipython(), "kernel")
    except ImportError:
        in_notebook = False
    for fn in functions:
        if in_notebook:
            display(HTML(_html(fn, collapsed)))
        else:
            print(f"# {_name(fn)} ({_location(fn)})\n{inspect.getsource(fn)}")
