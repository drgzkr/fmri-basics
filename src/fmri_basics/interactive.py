"""Figures to explore by hand in a notebook: sliders with ipywidgets, hover and zoom with plotly.

Both libraries come with Colab. Elsewhere, ``pip install plotly ipywidgets`` (or
``fmri-basics[interactive]``). Widgets need a live kernel, so in a notebook opened without one
(on GitHub, say) the sliders do not show; the plotly figures do.

Written for this package after the interactive views of GSBS_GUI; nothing is imported from it.
"""
from __future__ import annotations

import io

import numpy as np

from ._check import features_by_time


def _png(rgb) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(buf, format="png")
    return buf.getvalue()


def time_slider(values, tr: float | None = None, trace=None, trace_name: str = "mean",
                cmap="RdBu_r", vmin: float = -2.5, vmax: float = 2.5, height: int = 200,
                n_rois: int = 400, networks: int = 7, fps: float = 6):
    """A surface map of ``(n_rois, T)`` values with a slider and a play button over time.
    Frames are drawn on demand with ``surface.parcel_painter``. Returns the widget."""
    import ipywidgets as widgets
    from .surface import parcel_painter
    x = features_by_time(np.asarray(values, float))
    T = x.shape[1]
    paint = parcel_painter(n_rois, networks, cmap, vmin, vmax, height)
    trace = np.nanmean(x, axis=0) if trace is None else np.asarray(trace, float)
    image = widgets.Image(value=_png(paint(x[:, 0])), format="png")
    slider = widgets.IntSlider(0, 0, T - 1, description="TR", continuous_update=True,
                               layout=widgets.Layout(width="60%"))
    play = widgets.Play(value=0, min=0, max=T - 1, interval=int(1000 / fps))
    widgets.jslink((play, "value"), (slider, "value"))
    info = widgets.HTML()

    def update(change=None):
        t = slider.value
        image.value = _png(paint(x[:, t]))
        when = f"{t * tr:.0f} s" if tr else f"TR {t}"
        info.value = f"<code>{when}, {trace_name} {trace[t]:+.2f}</code>"

    slider.observe(update, names="value")
    update()
    return widgets.VBox([widgets.HBox([play, slider, info]), image])


def matrix(m, labels, networks=None, title: str = "", zmin: float = -1, zmax: float = 1,
           colorscale: str = "RdBu_r"):
    """A square matrix (parcel by parcel) as a plotly heatmap, sorted by network when
    ``networks`` is given, with the two parcels' names on hover. Returns the plotly figure."""
    import plotly.graph_objects as go
    from .plotting import network_order
    m = np.asarray(m, float)
    labels = np.asarray(labels, dtype=str)
    if networks is not None:
        idx, _ = network_order(networks)
        m, labels = m[np.ix_(idx, idx)], labels[idx]
    fig = go.Figure(go.Heatmap(z=m, x=labels, y=labels, zmin=zmin, zmax=zmax,
                               colorscale=colorscale, hovertemplate="%{y}<br>%{x}<br>%{z:.2f}<extra></extra>"))
    fig.update_layout(title=title, width=650, height=600, yaxis_autorange="reversed",
                      xaxis_showticklabels=False, yaxis_showticklabels=False)
    return fig


def lines(data, names, tr: float | None = None, title: str = "", ytitle: str = ""):
    """Every row of ``(n_series, T)`` data as a line, with hover, zoom, and a legend that hides
    or shows a line when clicked. Returns the plotly figure."""
    import plotly.graph_objects as go
    x = features_by_time(np.asarray(data, float))
    t = np.arange(x.shape[1]) * (tr or 1)
    fig = go.Figure([go.Scatter(x=t, y=row, name=str(n), mode="lines") for row, n in zip(x, names)])
    fig.update_layout(title=title, xaxis_title="time (s)" if tr else "time (TR)",
                      yaxis_title=ytitle, height=380, hovermode="x unified")
    return fig


def segmentation_slider(data, all_bounds, tdists=None, tr: float | None = None):
    """The time-by-time correlations of ``(n_features, T)`` data with the states of every
    segmentation in ``all_bounds`` (a ``(k_max + 1, T)`` array whose row k holds the boundaries
    for k states, as ``GSBS.all_bounds``), and a slider over the number of states. Next to it,
    the fit for every number of states (``tdists``) when given. Returns the widget."""
    import ipywidgets as widgets
    import matplotlib.pyplot as plt
    from .plotting import time_by_time
    from .runs import zscore
    x = features_by_time(np.asarray(data, float))
    x = zscore(x[~np.isnan(x).any(axis=1)])
    all_bounds = np.asarray(all_bounds)
    ks = [k for k in range(len(all_bounds)) if all_bounds[k].any()]
    best = int(np.argmax(tdists)) if tdists is not None else ks[0]
    image = widgets.Image(format="png")
    slider = widgets.SelectionSlider(options=ks, value=best if best in ks else ks[0],
                                     description="states", continuous_update=False)

    def update(change=None):
        k = slider.value
        b = all_bounds[k] > 0
        n = 2 if tdists is not None else 1
        fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 4.5), layout="constrained", squeeze=False)
        time_by_time(x, b, ax=axes[0, 0], tr=tr, title=f"{b.sum() + 1} states")
        if tdists is not None:
            td = np.asarray(tdists, float)
            kk = np.flatnonzero(td)
            axes[0, 1].plot(kk, td[kk], color="0.3")
            axes[0, 1].axvline(best, color="tab:red", lw=1, label=f"best, {best}")
            axes[0, 1].axvline(k, color="tab:blue", lw=1, ls="--", label=f"shown, {k}")
            axes[0, 1].set_xlabel("number of states")
            axes[0, 1].set_ylabel("t-distance")
            axes[0, 1].legend(fontsize=8)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=90)
        plt.close(fig)
        image.value = buf.getvalue()

    slider.observe(update, names="value")
    update()
    return widgets.VBox([slider, image])
