"""Figure helpers that recur across the tutorials: slice montages, carpet plots, matrices sorted
by network, and per-network summaries. Everything draws on a matplotlib axis and returns it.

NaN is drawn as background in every image, so missing parcels and voxels stay visible.
"""
from __future__ import annotations

import numpy as np


def _axis(ax):
    import matplotlib.pyplot as plt
    return ax if ax is not None else plt.gca()


def cmap_with_nan(cmap, colour="0.85"):
    """A copy of a colour map that draws NaN in ``colour`` (light grey by default)."""
    import matplotlib as mpl
    return (mpl.colormaps[cmap] if isinstance(cmap, str) else cmap).with_extremes(bad=colour)


def montage(volume, n_slices: int = 8, axis: int = 2, overlay=None, ax=None, cmap="gray",
            overlay_cmap="RdBu_r", vmin=None, vmax=None, overlay_vmin=None, overlay_vmax=None,
            overlay_alpha: float = 0.8, slices=None, columns: int | None = None, title=None):
    """Evenly spaced slices of a 3-D ``volume`` tiled into one image, with an optional 3-D
    ``overlay`` drawn on top (NaN and 0 in the overlay are transparent). Slices span the part of
    the volume (or of the overlay, if given) where there is substantial content. ``axis`` 2 gives
    axial slices, 1 coronal, 0 sagittal. Returns the axis and the overlay image (for a colour
    bar), or None."""
    ax = _axis(ax)
    vol = np.asarray(volume, float)
    if slices is None:
        ref = np.abs(np.nan_to_num(np.asarray(overlay, float) if overlay is not None else vol))
        content = ref > 0.2 * np.percentile(ref[ref > 0], 98) if (ref > 0).any() else ref >= 0
        amount = content.sum(axis=tuple(i for i in range(3) if i != axis))
        nz = np.flatnonzero(amount > 0.1 * amount.max())
        lo, hi = (nz[0], nz[-1]) if len(nz) else (0, vol.shape[axis] - 1)
        slices = np.linspace(lo, hi, n_slices).round().astype(int)
    columns = columns or len(slices)
    rows = int(np.ceil(len(slices) / columns))

    def tile(v):
        sl = [np.rot90(np.take(v, s, axis=axis)) for s in slices]
        h, w = sl[0].shape
        out = np.full((rows * h, columns * w), np.nan)
        for i, s in enumerate(sl):
            r, c = divmod(i, columns)
            out[r * h:(r + 1) * h, c * w:(c + 1) * w] = s
        return out

    ax.imshow(tile(vol), cmap=cmap_with_nan(cmap, "black"), vmin=vmin, vmax=vmax,
              interpolation="nearest")
    im = None
    if overlay is not None:
        ov = tile(np.asarray(overlay, float))
        ov = np.where(ov == 0, np.nan, ov)
        im = ax.imshow(ov, cmap=overlay_cmap, vmin=overlay_vmin, vmax=overlay_vmax,
                       alpha=overlay_alpha, interpolation="nearest")
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=10, loc="left")
    return ax, im


def carpet(data, ax=None, edges=None, tr: float | None = None, cmap="RdBu_r", vmin=-2.5,
           vmax=2.5, groups=None, group_colours=None, title=None, colorbar: bool = True):
    """``(n_features, T)`` rows by time as an image (a carpet plot). ``edges`` draws run boundaries; ``groups``
    (one label per row, rows already sorted by group) draws a coloured strip on the left.
    NaN rows show as grey."""
    import matplotlib.pyplot as plt
    ax = _axis(ax)
    from ._check import features_by_time
    data = features_by_time(np.asarray(data, float))
    T = data.shape[1]
    extent = [0, T * tr, data.shape[0], 0] if tr else None
    im = ax.imshow(data, aspect="auto", cmap=cmap_with_nan(cmap), vmin=vmin, vmax=vmax,
                   interpolation="nearest", extent=extent)
    if edges is not None:
        for a, _ in np.asarray(edges)[1:]:
            ax.axvline(a * (tr or 1) - (0 if tr else 0.5), color="k", lw=1)
    if groups is not None:
        _group_strip(ax, groups, group_colours, horizontal=False)
    ax.set_xlabel("time (s)" if tr else "time (TR)")
    if title:
        ax.set_title(title, fontsize=10, loc="left")
    if colorbar:
        plt.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    return ax


def _group_bounds(groups):
    groups = np.asarray(groups)
    change = np.flatnonzero(groups[1:] != groups[:-1]) + 1
    starts = np.r_[0, change]
    stops = np.r_[change, len(groups)]
    return [(groups[a], a, b) for a, b in zip(starts, stops)]


def _group_strip(ax, groups, colours, horizontal):
    from matplotlib.patches import Rectangle
    trans = ax.get_yaxis_transform() if not horizontal else ax.get_xaxis_transform()
    for name, a, b in _group_bounds(groups):
        c = (colours or {}).get(name, "0.5")
        if horizontal:
            ax.add_patch(Rectangle((a - 0.5, 1.0), b - a, 0.03, transform=trans, color=c,
                                   clip_on=False))
        else:
            ax.add_patch(Rectangle((-0.03, a - 0.5), 0.03, b - a, transform=trans, color=c,
                                   clip_on=False))


def network_order(networks):
    """Indices that sort parcels by network (networks in order of first appearance), keeping the
    atlas order within each network; and the sorted network labels."""
    networks = np.asarray(networks)
    first = {n: i for i, n in reversed(list(enumerate(networks)))}
    idx = np.array(sorted(range(len(networks)), key=lambda i: (first[networks[i]], i)))
    return idx, networks[idx]


def matrix_by_network(matrix, networks, ax=None, cmap="RdBu_r", vmin=-1, vmax=1, colours=None,
                      title=None, colorbar: bool = True, label=None):
    """A parcel by parcel matrix sorted by network, with network boundaries and names.
    NaN rows and columns show as grey."""
    import matplotlib.pyplot as plt
    ax = _axis(ax)
    idx, sorted_nets = network_order(networks)
    m = np.asarray(matrix, float)[np.ix_(idx, idx)]
    im = ax.imshow(m, cmap=cmap_with_nan(cmap), vmin=vmin, vmax=vmax, interpolation="nearest")
    ticks = []
    for name, a, b in _group_bounds(sorted_nets):
        ax.axhline(a - 0.5, color="k", lw=0.6)
        ax.axvline(a - 0.5, color="k", lw=0.6)
        ticks.append(((a + b - 1) / 2, name))
    ax.set_xticks([t for t, _ in ticks])
    ax.set_xticklabels([n for _, n in ticks], rotation=90, fontsize=8)
    ax.set_yticks([t for t, _ in ticks])
    ax.set_yticklabels([n for _, n in ticks], fontsize=8)
    if colours:
        _group_strip(ax, sorted_nets, colours, horizontal=False)
    if title:
        ax.set_title(title, fontsize=10, loc="left")
    if colorbar:
        cb = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        if label:
            cb.set_label(label)
    return ax


def network_means(values, networks):
    """Mean of a per-parcel value within each network (NaN parcels ignored):
    ``(names, means, counts of parcels with a value)``."""
    values = np.asarray(values, float)
    networks = np.asarray(networks)
    names = list(dict.fromkeys(networks))
    means = np.array([np.nanmean(values[networks == n]) if np.isfinite(values[networks == n]).any()
                      else np.nan for n in names])
    counts = np.array([np.isfinite(values[networks == n]).sum() for n in names])
    return names, means, counts


def block_means(matrix, networks):
    """Network by network mean of a parcel by parcel matrix (diagonal and NaN left out)."""
    m = np.array(matrix, float)
    np.fill_diagonal(m, np.nan)
    networks = np.asarray(networks)
    names = list(dict.fromkeys(networks))
    out = np.full((len(names), len(names)), np.nan)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            block = m[np.ix_(networks == a, networks == b)]
            if np.isfinite(block).any():
                out[i, j] = np.nanmean(block)
    return names, out


def network_bars(values, networks, ax=None, colours=None, title=None, xlabel=None):
    """Horizontal bars of the per-network mean of a per-parcel value, with each parcel as a dot."""
    ax = _axis(ax)
    values = np.asarray(values, float)
    networks = np.asarray(networks)
    names, means, _ = network_means(values, networks)
    rng = np.random.default_rng(0)
    for i, (n, m) in enumerate(zip(names, means)):
        c = (colours or {}).get(n, "0.5")
        ax.barh(i, m, color=c, alpha=0.7)
        v = values[networks == n]
        ax.scatter(v, i + rng.uniform(-0.25, 0.25, len(v)), s=6, color="k", alpha=0.5, lw=0)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.axvline(0, color="k", lw=0.6)
    if xlabel:
        ax.set_xlabel(xlabel)
    if title:
        ax.set_title(title, fontsize=10, loc="left")
    return ax


def _state_boxes(ax, bounds, T, colour, lw, offset=0.0, scale=1.0):
    from matplotlib.patches import Rectangle
    from .states import edges
    for a, b in edges(bounds, T):
        ax.add_patch(Rectangle(((a - 0.5) * scale + offset, (a - 0.5) * scale + offset),
                               (b - a) * scale, (b - a) * scale, edgecolor=colour,
                               facecolor="none", lw=lw))


def time_by_time(data, bounds=None, ax=None, tr: float | None = None, cmap="RdBu_r",
                 box_colour="k", lw: float = 1.0, title=None, colorbar: bool = True):
    """Correlation between the patterns at every pair of timepoints, ``(T, T)``, drawn from
    ``(n_features, T)`` data, with a box along the diagonal for every state when ``bounds`` is
    given (a ``(T,)`` vector as GSBS returns it, or a list of boundary timepoints). Rows are
    z-scored first, so that the mean differences between features do not dominate; NaN rows are
    left out. Rewritten from ``GSBS.plot_time_by_time_corr_mtx`` in the statesegmentation fork.
    Returns ``(ax, matrix)``."""
    import matplotlib.pyplot as plt
    from ._check import features_by_time
    from .runs import zscore
    ax = _axis(ax)
    x = features_by_time(np.asarray(data, float))
    x = zscore(x[~np.isnan(x).any(axis=1)])
    T = x.shape[1]
    m = np.corrcoef(x.T)
    scale = tr or 1
    extent = [-0.5 * scale, (T - 0.5) * scale, (T - 0.5) * scale, -0.5 * scale]
    im = ax.imshow(m, cmap=cmap, vmin=-1, vmax=1, interpolation="nearest", extent=extent)
    if bounds is not None:
        _state_boxes(ax, bounds, T, box_colour, lw, scale=scale)
    label = "time (s)" if tr else "time (TR)"
    ax.set_xlabel(label)
    ax.set_ylabel(label)
    if title:
        ax.set_title(title, fontsize=10, loc="left")
    if colorbar:
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="r")
    return ax, m


def segmentation(data, bounds, strengths=None, tdists=None, tr: float | None = None,
                 groups=None, group_colours=None, title=None):
    """A summary figure of one segmentation of ``(n_features, T)`` data, after
    ``GSBS.plot_summary`` in the statesegmentation fork, from plain arrays.

    Top left, the fit for every number of states (``tdists``, as ``GSBS.tdists``, where index k
    holds the fit for k states), when given; top right, the time-by-time correlations with a box
    per state; then the data with the boundaries and their strengths; then every timepoint
    replaced by the mean pattern of its state, which is what the segmentation keeps of the data.
    ``strengths`` defaults to ``states.strengths``. Rows are z-scored for display; NaN rows are
    left out. Returns the figure."""
    import matplotlib.pyplot as plt
    from . import states
    from ._check import features_by_time
    from .runs import zscore
    x = features_by_time(np.asarray(data, float))
    ok = ~np.isnan(x).any(axis=1)
    x = zscore(x[ok])
    if groups is not None:
        groups = np.asarray(groups)[ok]
    T = x.shape[1]
    b = states.as_vector(bounds, T)
    s = states.strengths(x, b) if strengths is None else np.asarray(strengths, float)
    lab = states.labels(b)
    fit = states.patterns(x, b)[:, lab - 1]
    scale = tr or 1
    t_bounds = np.flatnonzero(b) * scale - 0.5 * scale

    fig = plt.figure(figsize=(12, 9), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=[2.2, 1, 1])
    ax_k = fig.add_subplot(grid[0, 0])
    ax_tt = fig.add_subplot(grid[0, 1])
    ax_x = fig.add_subplot(grid[1, :])
    ax_p = fig.add_subplot(grid[2, :], sharex=ax_x)
    if tdists is not None:
        td = np.asarray(tdists, float)
        ks = np.arange(len(td))
        keep = td != 0
        ax_k.plot(ks[keep], td[keep], color="0.3")
        best = int(ks[keep][np.argmax(td[keep])])
        ax_k.axvline(best, color="tab:red", lw=1)
        ax_k.axvline(b.sum() + 1, color="tab:blue", lw=1, ls="--")
        ax_k.set_title(f"fit for every number of states (best {best}; shown {b.sum() + 1}, dashed)",
                       loc="left", fontsize=10)
        ax_k.set_xlabel("number of states")
        ax_k.set_ylabel("t-distance")
    else:
        ax_k.set_axis_off()
    time_by_time(x, b, ax=ax_tt, tr=tr, box_colour="k", title=f"time by time, {b.sum() + 1} states")
    for ax, m, name in ((ax_x, x, "data, z-scored"), (ax_p, fit, "each timepoint as its state's mean pattern")):
        carpet(m, ax=ax, tr=tr, groups=groups, group_colours=group_colours, colorbar=False, title=name)
        for tb in t_bounds:
            ax.axvline(tb, color="k", lw=0.6, alpha=0.6)
    right = ax_x.twinx()
    right.vlines(t_bounds, 0, s[b], color="tab:orange", lw=2)
    right.set_ylim(0, max(1.0, float(s.max()) * 1.05) if s.any() else 1)
    right.set_ylabel("boundary\nstrength", color="tab:orange", fontsize=8)
    ax_x.set_xlabel("")
    if title:
        fig.suptitle(title, x=0.01, ha="left")
    return fig


def state_patterns(patterns, bounds, networks=None, tr: float | None = None, colours=None,
                   cmap="RdBu_r", vmin: float = -1.5, vmax: float = 1.5, title=None):
    """The state patterns of one segmentation along time: ``(n_features, n_states)`` patterns
    (``gsbs.state_patterns.T`` for a fitted GSBS) and the ``(T,)`` boundaries they came from.

    Below, every state is a column as wide as the state lasts, with the features sorted by network
    when ``networks`` is given; above, the mean of each network in every state, as steps. NaN rows
    are left out. Returns the figure."""
    import matplotlib.pyplot as plt
    from . import states
    p = np.asarray(patterns, float)
    ok = np.isfinite(p).all(axis=1)
    e = states.edges(bounds)
    if len(e) != p.shape[1]:
        raise ValueError(f"{p.shape[1]} patterns for {len(e)} states.")
    scale = tr or 1
    x_edges = np.r_[e[:, 0], e[-1, 1]] * scale
    fig = plt.figure(figsize=(12, 6.5), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 2.2], width_ratios=[60, 1])
    ax_n = fig.add_subplot(grid[0, 0])
    ax_p = fig.add_subplot(grid[1, 0], sharex=ax_n)
    ax_c = fig.add_subplot(grid[1, 1])
    if networks is not None:
        nets = np.asarray(networks)[ok]
        idx, sorted_nets = network_order(nets)
        shown = p[ok][idx]
        for name in dict.fromkeys(sorted_nets):
            m = np.nanmean(p[ok][nets == name], axis=0)
            ax_n.stairs(m, x_edges, color=(colours or {}).get(name, None), lw=1.6, label=name)
        ax_n.legend(fontsize=7, frameon=False, ncol=1, loc="upper left", bbox_to_anchor=(1, 1))
    else:
        shown, sorted_nets = p[ok], None
        ax_n.stairs(np.nanmean(shown, axis=0), x_edges, color="0.3", lw=1.6)
    ax_n.axhline(0, color="k", lw=0.5)
    ax_n.set_ylabel("network mean")
    ax_n.tick_params(labelbottom=False)
    mesh = ax_p.pcolormesh(x_edges, np.arange(shown.shape[0] + 1) - 0.5, shown, cmap=cmap,
                           vmin=vmin, vmax=vmax)
    ax_p.invert_yaxis()
    if sorted_nets is not None:
        ticks, names = [], []
        for name, a, b in _group_bounds(sorted_nets):
            ax_p.axhline(b - 0.5, color="k", lw=0.5)
            ticks.append((a + b) / 2 - 0.5)
            names.append(name)
        ax_p.set_yticks(ticks, names, fontsize=8)
    else:
        ax_p.set_ylabel("features")
    for t in x_edges[1:-1]:
        ax_p.axvline(t, color="k", lw=0.3, alpha=0.5)
    ax_p.set_xlabel("time (s)" if tr else "time (TR)")
    fig.colorbar(mesh, cax=ax_c, label="state pattern")
    if title:
        fig.suptitle(title, x=0.01, ha="left")
    return fig


def surface_grid(values, titles=None, ncols: int = 6, cmap="RdBu_r", vmin: float = -1.5,
                 vmax: float = 1.5, height: int = 130, n_rois: int = 400, networks: int = 7,
                 suptitle=None, label: str = ""):
    """Small multiples on the surface: one map per column of ``(n_rois, k)`` values (state
    patterns, say), on one colour scale, with ``titles`` above them. Returns the figure."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from .surface import parcel_painter
    v = np.asarray(values, float)
    if v.ndim == 1:
        v = v[:, None]
    k = v.shape[1]
    nrows = int(np.ceil(k / ncols))
    paint = parcel_painter(n_rois, networks, cmap, vmin, vmax, height)
    first = paint(v[:, 0])
    w = 2.6 * first.shape[1] / first.shape[0] * 0.5
    fig, axes = plt.subplots(nrows, ncols, figsize=(w * ncols, 1.45 * nrows + 0.6),
                             layout="constrained", squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.set_axis_off()
        if i < k:
            ax.imshow(first if i == 0 else paint(v[:, i]), interpolation="nearest")
            if titles is not None:
                ax.set_title(titles[i], fontsize=8, loc="left")
    fig.colorbar(mpl.cm.ScalarMappable(mpl.colors.Normalize(vmin, vmax), cmap), ax=axes,
                 shrink=0.6, label=label)
    if suptitle:
        fig.suptitle(suptitle, x=0.01, ha="left")
    return fig
