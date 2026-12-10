"""Movies of brain data over time, with matplotlib only.

A movie here is a ``matplotlib.animation.FuncAnimation``: a figure and a function that redraws it
for frame ``t``. ``to_html`` shows one in a notebook (as an MP4 video when ffmpeg is installed,
as it is in Colab, otherwise as a series of images with a player), and ``save`` writes an MP4 or
a GIF. Surface frames come from ``surface.parcel_painter``, which draws a parcel map in a few
tens of milliseconds, so a whole film's worth of frames takes seconds rather than minutes.

Written for this package after the surface rasteriser in GSBS_GUI; nothing is imported from it.
"""
from __future__ import annotations

import shutil

import numpy as np

from ._check import features_by_time


def movie(fig, draw, n_frames: int, fps: float = 8):
    """Wrap ``draw(t)``, which updates ``fig`` for frame ``t``, as an animation of ``n_frames``.
    Closes the figure so that a notebook does not also show it as a still."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    anim = FuncAnimation(fig, draw, frames=n_frames, interval=1000 / fps, blit=False)
    plt.close(fig)
    return anim


def surface_movie(values, tr: float | None = None, trace=None, trace_label: str = "",
                  cmap="RdBu_r", vmin: float = -2.5, vmax: float = 2.5, height: int = 200,
                  fps: float = 8, title: str = "", n_rois: int = 400, networks: int = 7,
                  frames=None, label: str = "z"):
    """A movie of one value per parcel per timepoint, ``(n_rois, T)``, on the four surface views.

    Below the brain runs ``trace`` (a ``(T,)`` series such as head motion or a network's mean;
    by default the mean over parcels) with a cursor at the current frame. ``frames`` picks which
    timepoints to show (default all). NaN parcels show the grey anatomy."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from .surface import parcel_painter
    x = features_by_time(np.asarray(values, float))
    T = x.shape[1]
    frames = np.arange(T) if frames is None else np.asarray(frames)
    paint = parcel_painter(n_rois, networks, cmap, vmin, vmax, height)
    trace = np.nanmean(x, axis=0) if trace is None else np.asarray(trace, float)
    t_axis = np.arange(T) * (tr or 1)

    fig = plt.figure(figsize=(8, 5.6), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[4, 1], width_ratios=[40, 1])
    ax_b = fig.add_subplot(grid[0, 0])
    ax_c = fig.add_subplot(grid[0, 1])
    ax_t = fig.add_subplot(grid[1, :])
    img = ax_b.imshow(paint(x[:, frames[0]]), interpolation="nearest")
    ax_b.set_axis_off()
    head = ax_b.set_title("", loc="left", fontsize=10)
    fig.colorbar(mpl.cm.ScalarMappable(mpl.colors.Normalize(vmin, vmax), cmap), cax=ax_c, label=label)
    ax_t.plot(t_axis, trace, color="0.3", lw=1)
    cursor = ax_t.axvline(t_axis[frames[0]], color="tab:red", lw=1.5)
    ax_t.set_xlim(t_axis[0], t_axis[-1])
    ax_t.set_xlabel("time (s)" if tr else "time (TR)")
    ax_t.set_ylabel(trace_label, fontsize=8)

    def draw(i):
        t = frames[i]
        img.set_data(paint(x[:, t]))
        cursor.set_xdata([t_axis[t], t_axis[t]])
        when = f"{t_axis[t]:.0f} s" if tr else f"TR {t}"
        head.set_text(f"{title}  {when}".strip())
        return img, cursor, head

    return movie(fig, draw, len(frames), fps)


def to_html(anim):
    """Show an animation in a notebook: an MP4 video when ffmpeg is available, otherwise a
    player over the frames (larger, and limited by ``matplotlib.rcParams['animation.embed_limit']``)."""
    from IPython.display import HTML
    if shutil.which("ffmpeg"):
        return HTML(anim.to_html5_video())
    return HTML(anim.to_jshtml())


def save(anim, path, fps: float | None = None, dpi: int = 100):
    """Write an animation to ``path``: ``.mp4`` with ffmpeg, ``.gif`` with Pillow (larger
    files, but they play anywhere, slides included). Returns the path."""
    from pathlib import Path
    path = Path(path)
    fps = fps or 1000 / anim._interval
    if path.suffix == ".gif":
        anim.save(path, writer="pillow", fps=fps, dpi=dpi)
    elif path.suffix == ".mp4":
        if not shutil.which("ffmpeg"):
            raise RuntimeError("Saving MP4 needs ffmpeg (in Colab it is installed); save a .gif instead.")
        anim.save(path, writer="ffmpeg", fps=fps, dpi=dpi)
    else:
        raise ValueError(f"Unknown movie format {path.suffix!r}; use .mp4 or .gif.")
    return path
