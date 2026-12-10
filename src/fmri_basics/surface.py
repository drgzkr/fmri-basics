"""Brain maps on the inflated fsaverage surface.

Two routes, for two kinds of map:

- Parcel maps (one value per Schaefer parcel) are painted through the annotation files Schaefer
  et al. released for fsaverage (CBIG repository). Projecting the volumetric atlas with nilearn's
  ``vol_to_surf`` instead gives about a quarter of the vertices the wrong parcel or none, because
  the volume and the surface parcellations were drawn separately and a ribbon of voxels does not
  fall cleanly onto a mesh. The annotation's parcel order is the volumetric atlas's label order,
  so value ``i`` belongs to parcel ``i + 1``.
- Voxel maps (one value per voxel, e.g. a searchlight result) have no annotation to go through,
  so they are sampled from the volume with ``vol_to_surf``. Figures made this way should say so.

Drawing does not use nilearn's 3-D plotting. Each of the four views (left and right, lateral and
medial) is rasterised once into an image of which vertex is visible at every pixel and how it is
lit, and cached on disk; a map is then a lookup per pixel. This is quick enough to draw many
brains in one figure.

Ported from GSBS_GUI (``gsbs_atlas``, ``gsbs_surface``) through BoundaryReinstatement
(``brein.surface``).
"""
from __future__ import annotations

import os
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np

VIEWS = (("left", "lateral"), ("left", "medial"), ("right", "medial"), ("right", "lateral"))
_CAMERA = {("left", "lateral"): (-1, 0, 0), ("left", "medial"): (1, 0, 0),
           ("right", "lateral"): (1, 0, 0), ("right", "medial"): (-1, 0, 0)}
_GAP = 6
_CBIG_URL = ("https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/stable_projects/"
             "brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/FreeSurfer5.3/"
             "{mesh}/label/{hemi}.Schaefer2018_{n}Parcels_{k}Networks_order.annot")


def cache_dir() -> Path:
    """Where rasterised views are kept (``$FMRI_BASICS_CACHE``, else ``~/.cache/fmri_basics``)."""
    base = os.environ.get("FMRI_BASICS_CACHE") or Path(
        os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "fmri_basics"
    return Path(base)


def annot_path(hemi: str, n_rois: int = 400, networks: int = 7, mesh: str = "fsaverage") -> Path:
    """Local copy of a Schaefer annotation file (in nilearn's data folder), downloaded once."""
    from nilearn.datasets import get_data_dirs
    h = {"left": "lh", "right": "rh"}.get(hemi, hemi)
    path = (Path(get_data_dirs()[0]) / "schaefer_2018_fsaverage" / mesh
            / f"{h}.Schaefer2018_{n_rois}Parcels_{networks}Networks_order.annot")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        url = _CBIG_URL.format(mesh=mesh, hemi=h, n=n_rois, k=networks)
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
            f.write(r.read())
        tmp.rename(path)
    return path


@lru_cache(maxsize=8)
def surface_labels(n_rois: int = 400, networks: int = 7, mesh: str = "fsaverage") -> dict:
    """Parcel id of every vertex, per hemisphere: ``{'left': (n_vertices,), 'right': ...}``,
    with ids 1..n_rois as in the volumetric atlas and 0 on the medial wall."""
    import nibabel as nib
    out, offset = {}, 0
    for hemi in ("left", "right"):
        labels, _, names = nib.freesurfer.read_annot(str(annot_path(hemi, n_rois, networks, mesh)))
        out[hemi] = np.where(labels > 0, labels + offset, 0).astype(np.int32)
        offset += len(names) - 1
    if offset != n_rois:
        raise ValueError(f"Annotation has {offset} parcels, expected {n_rois}.")
    return out


@lru_cache(maxsize=8)
def network_colours(n_rois: int = 400, networks: int = 7) -> dict:
    """Yeo network colours as Schaefer's annotation gives them: ``{network: (r, g, b)}``."""
    import nibabel as nib
    out = {}
    for hemi in ("left", "right"):
        _, ctab, names = nib.freesurfer.read_annot(str(annot_path(hemi, n_rois, networks)))
        for name, colour in zip(names[1:], ctab[1:]):
            name = name.decode() if isinstance(name, bytes) else str(name)
            out.setdefault(name.split("_")[2], tuple(colour[:3] / 255))
    return out


def parcels_to_vertices(values, n_rois: int = 400, networks: int = 7, mesh: str = "fsaverage") -> dict:
    """One value per parcel -> one value per vertex: ``{'left': ..., 'right': ...}``, NaN on the
    medial wall and on NaN parcels."""
    values = np.asarray(values, float)
    if values.shape != (n_rois,):
        raise ValueError(f"Expected {n_rois} parcel values, got shape {values.shape}. For "
                         "another Schaefer atlas pass n_rois (and networks); for a time series, "
                         "pass one column.")
    out = {}
    for hemi, lab in surface_labels(n_rois, networks, mesh).items():
        tex = np.full(lab.shape, np.nan)
        tex[lab > 0] = values[lab[lab > 0] - 1]
        out[hemi] = tex
    return out


def volume_to_vertices(volume, affine, mesh: str = "fsaverage", radius: float = 3.0,
                       mask_medial_wall: bool = True) -> dict:
    """A voxel-level 3-D map sampled onto the pial surface with ``vol_to_surf`` (linear
    interpolation, ``radius`` mm). For voxel maps only: parcel maps go through
    ``parcels_to_vertices``. NaN voxels count as 0 in the sampling, and vertices where every
    sample was 0 come back NaN."""
    import nibabel as nib
    from nilearn import datasets, surface
    pial = datasets.load_fsaverage(mesh)["pial"]
    vol = np.asarray(volume, float)
    img = nib.Nifti1Image(np.nan_to_num(vol).astype(np.float32), affine)
    out = {}
    for hemi in ("left", "right"):
        part = pial.parts[hemi]
        tex = surface.vol_to_surf(img, (np.asarray(part.coordinates), np.asarray(part.faces)),
                                  interpolation="linear", radius=radius)
        tex = np.where(np.abs(tex) < 1e-8, np.nan, tex)
        if mask_medial_wall:
            tex[surface_labels(mesh=mesh)[hemi] == 0] = np.nan
        out[hemi] = tex
    return out


def _rasterise(coords, faces, camera, height):
    """Orthographic z-buffered rasterisation: nearest visible vertex per pixel (-1 = none) and
    its Lambert shading."""
    cam = np.asarray(camera, float)
    cam /= np.linalg.norm(cam)
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(up, cam)
    right /= np.linalg.norm(right)
    u, v, depth = coords @ right, coords @ up, coords @ cam
    scale = (height - 4) / (v.max() - v.min())
    px = (u - u.min()) * scale + 2
    py = (v.max() - v) * scale + 2
    width = int(np.ceil(px.max())) + 3

    a, b, c = (coords[faces[:, i]] for i in range(3))
    normal = np.cross(b - a, c - a)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12
    lambert = np.abs(normal @ cam)

    fx, fy = px[faces], py[faces]
    x0 = np.floor(fx.min(1)).astype(int)
    y0 = np.floor(fy.min(1)).astype(int)
    span = int(np.ceil(max((fx.max(1) - x0).max(), (fy.max(1) - y0).max()))) + 1
    oy, ox = (g.ravel() for g in np.mgrid[0:span, 0:span])
    pix_l, dep_l, vert_l, shade_l = [], [], [], []
    for chunk in np.array_split(np.arange(len(faces)), max(1, len(faces) * span * span // 2_000_000)):
        X = x0[chunk, None] + ox + 0.5
        Y = y0[chunk, None] + oy + 0.5
        xa, xb, xc = (fx[chunk, i, None] for i in range(3))
        ya, yb, yc = (fy[chunk, i, None] for i in range(3))
        den = (yb - yc) * (xa - xc) + (xc - xb) * (ya - yc)
        den = np.where(den == 0, 1e-12, den)
        w1 = ((yb - yc) * (X - xc) + (xc - xb) * (Y - yc)) / den
        w2 = ((yc - ya) * (X - xc) + (xa - xc) * (Y - yc)) / den
        w3 = 1 - w1 - w2
        fi, ki = np.nonzero((w1 >= -1e-6) & (w2 >= -1e-6) & (w3 >= -1e-6))
        f = chunk[fi]
        w = np.stack([w1[fi, ki], w2[fi, ki], w3[fi, ki]], 1)
        dep_l.append((w * depth[faces[f]]).sum(1))
        vert_l.append(faces[f, w.argmax(1)])
        pix_l.append((y0[f] + oy[ki]) * width + (x0[f] + ox[ki]))
        shade_l.append(lambert[f])
    pix, dep = np.concatenate(pix_l), np.concatenate(dep_l)
    vert, shade = np.concatenate(vert_l), np.concatenate(shade_l)
    keep = (pix >= 0) & (pix < height * width)
    pix, dep, vert, shade = pix[keep], dep[keep], vert[keep], shade[keep]
    order = np.lexsort((-dep, pix))
    pix, vert, shade = pix[order], vert[order], shade[order]
    first = np.r_[True, pix[1:] != pix[:-1]]
    vimg = np.full(height * width, -1, np.int32)
    simg = np.zeros(height * width, np.float32)
    vimg[pix[first]] = vert[first]
    simg[pix[first]] = shade[first]
    return vimg.reshape(height, width), simg.reshape(height, width)


@lru_cache(maxsize=4)
def _views(height: int = 300, mesh: str = "fsaverage"):
    """The four rasterised views (vertex index, hemisphere, shading, sulcal depth), cached on disk."""
    path = cache_dir() / f"views_{mesh}_h{height}.npz"
    if path.exists():
        d = np.load(path)
        return [tuple(d[f"{k}{i}"] for k in ("v", "h", "s", "c")) for i in range(len(VIEWS))]
    from nilearn import datasets
    surf = datasets.load_fsaverage(mesh)["inflated"]
    sulc = datasets.load_fsaverage_data(mesh=mesh, data_type="sulcal")
    out = []
    for hemi, view in VIEWS:
        part = surf.parts[hemi]
        vimg, simg = _rasterise(np.asarray(part.coordinates), np.asarray(part.faces),
                                _CAMERA[hemi, view], height)
        s = np.asarray(sulc.data.parts[hemi])[np.maximum(vimg, 0)]
        cols = np.flatnonzero((vimg >= 0).any(axis=0))
        sl = slice(cols[0], cols[-1] + 1)
        out.append((vimg[:, sl], np.full(vimg[:, sl].shape, hemi == "right", np.int8), simg[:, sl],
                    np.where(vimg >= 0, s, 0)[:, sl].astype(np.float32)))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{f"{k}{i}": a for i, v in enumerate(out)
                                 for k, a in zip(("v", "h", "s", "c"), v)})
    return out


def render(vertex_values: dict, cmap="RdBu_r", vmin=None, vmax=None, height: int = 300,
           mesh: str = "fsaverage", outlines=None):
    """RGBA image of a per-vertex map: lateral views on top, medial below, left hemisphere on the
    left. NaN vertices show the grey anatomy. ``outlines`` (per-vertex integer labels, e.g. from
    ``surface_labels``) darkens the borders between labels. Returns ``(image, (vmin, vmax))``."""
    import matplotlib as mpl
    cmap = mpl.colormaps[cmap] if isinstance(cmap, str) else cmap
    allv = np.concatenate([np.asarray(vertex_values["left"], float),
                           np.asarray(vertex_values["right"], float)])
    if vmax is None:
        vmax = float(np.nanmax(np.abs(allv))) if np.isfinite(allv).any() else 1.0
    if vmin is None:
        vmin = -vmax
    tiles = []
    for vimg, himg, simg, sulc in _views(height, mesh):
        bg = vimg < 0
        v = np.maximum(vimg, 0)
        right = himg == 1
        val = np.where(bg, np.nan, np.where(right, np.asarray(vertex_values["right"], float)[v],
                                            np.asarray(vertex_values["left"], float)[v]))
        rgb = cmap(np.clip((val - vmin) / ((vmax - vmin) or 1), 0, 1))[..., :3]
        grey = np.where(sulc < 0, 0.80, 0.64)[..., None]
        rgb = np.where(np.isnan(val)[..., None], grey, rgb)
        if outlines is not None:
            lab = np.where(bg, -1, np.where(right, outlines["right"][v], outlines["left"][v]))
            edge = np.zeros(lab.shape, bool)
            edge[:, 1:] |= lab[:, 1:] != lab[:, :-1]
            edge[1:, :] |= lab[1:, :] != lab[:-1, :]
            rgb = np.where((edge & ~bg)[..., None], rgb * 0.8, rgb)
        rgb = rgb * (0.5 + 0.5 * simg)[..., None]
        tile = np.ones(bg.shape + (4,))
        tile[..., :3] = np.where(bg[..., None], 1.0, rgb)
        tile[..., 3] = np.where(bg, 0, 1)
        tiles.append(tile)
    return _compose(tiles, height), (vmin, vmax)


def _compose(tiles, height, fill=0.0):
    """Arrange the four view tiles (in ``VIEWS`` order, each ``(height, w, ...)``) as lateral views
    on top and medial below, left hemisphere on the left, padding with ``fill``."""
    ll, lm, rm, rl = tiles
    extra = ll.shape[2:]
    gap = np.full((height, _GAP) + extra, fill, dtype=ll.dtype)
    top = np.concatenate([ll, gap, rl], axis=1)
    bottom = np.concatenate([lm, gap, rm], axis=1)
    w = max(top.shape[1], bottom.shape[1])

    def pad(x):
        return np.concatenate([x, np.full((height, w - x.shape[1]) + extra, fill, dtype=x.dtype)], axis=1)

    return np.concatenate([pad(top), np.full((_GAP, w) + extra, fill, dtype=ll.dtype), pad(bottom)], axis=0)


def parcel_pixels(n_rois: int = 400, networks: int = 7, height: int = 300, mesh: str = "fsaverage"):
    """Which parcel every pixel of the four-view image shows, for drawing many parcel maps fast.

    Returns ``(parcel, shade, anatomy)``, three ``(H, W)`` arrays laid out as ``render`` lays out
    its image: the parcel id (1..n_rois, 0 on the medial wall, -1 off the brain), the lighting
    (0..1) and the grey of the anatomy (lighter on gyri) to show where there is no value."""
    lab = surface_labels(n_rois, networks, mesh)
    parcel, shade, grey = [], [], []
    for vimg, himg, simg, sulc in _views(height, mesh):
        v = np.maximum(vimg, 0)
        p = np.where(himg == 1, lab["right"][v], lab["left"][v])
        parcel.append(np.where(vimg < 0, -1, p).astype(np.int32))
        shade.append(simg.astype(np.float32))
        grey.append(np.where(sulc < 0, 0.80, 0.64).astype(np.float32))
    return _compose(parcel, height, fill=-1), _compose(shade, height), _compose(grey, height)


def parcel_painter(n_rois: int = 400, networks: int = 7, cmap="RdBu_r", vmin: float = -2.5,
                   vmax: float = 2.5, height: int = 200, borders: bool = True):
    """A function that turns one value per parcel into an RGB image of the four views, about
    100 times faster than ``plot_parcels`` when called again and again (as for the frames of a
    movie). The colour scale is fixed, so that frames can be compared. NaN parcels and the medial
    wall show the grey anatomy.

    >>> paint = parcel_painter(vmin=-2, vmax=2)
    >>> image = paint(values[:, t])        # (H, W, 3), floats in 0..1
    """
    import matplotlib as mpl
    cmap = mpl.colormaps[cmap] if isinstance(cmap, str) else cmap
    parcel, shade, grey = parcel_pixels(n_rois, networks, height)
    off, wall = parcel < 0, parcel == 0
    light = (0.5 + 0.5 * shade)[..., None]
    edge = np.zeros(parcel.shape, bool)
    if borders:
        edge[:, 1:] |= parcel[:, 1:] != parcel[:, :-1]
        edge[1:, :] |= parcel[1:, :] != parcel[:-1, :]
        edge &= ~off
    index = np.maximum(parcel, 1) - 1
    lut = cmap(np.linspace(0, 1, 256))[:, :3]

    def paint(values):
        values = np.asarray(values, float)
        if values.shape != (n_rois,):
            raise ValueError(f"Expected {n_rois} parcel values, got shape {values.shape}; for a "
                             "(n_rois, T) array pass one column, values[:, t].")
        val = values[index]
        missing = wall | np.isnan(val)
        level = np.clip((np.nan_to_num(val) - vmin) / ((vmax - vmin) or 1), 0, 1)
        rgb = lut[(level * 255).astype(int)]
        rgb = np.where(missing[..., None], grey[..., None], rgb)
        rgb = np.where(edge[..., None], rgb * 0.8, rgb) * light
        return np.where(off[..., None], 1.0, rgb)

    return paint


def _draw(img, lo, hi, cmap, ax, title, colorbar, label):
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    ax = ax or plt.gca()
    ax.imshow(img, interpolation="nearest")
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=9, loc="left")
    if colorbar:
        sm = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(lo, hi), cmap=cmap)
        cb = plt.colorbar(sm, ax=ax, fraction=0.03, pad=0.01)
        cb.outline.set_visible(False)
        cb.set_label(label or f"[{lo:.3g}, {hi:.3g}]", fontsize=8)
    return ax


def plot_parcels(values, ax=None, cmap="RdBu_r", vmin=None, vmax=None, title=None,
                 colorbar=True, label=None, n_rois: int = 400, networks: int = 7,
                 borders: bool = True, height: int = 300):
    """One value per Schaefer parcel on the inflated surface, through the annotation files."""
    tex = parcels_to_vertices(values, n_rois, networks)
    lab = surface_labels(n_rois, networks) if borders else None
    img, (lo, hi) = render(tex, cmap, vmin, vmax, height=height, outlines=lab)
    return _draw(img, lo, hi, cmap, ax, title, colorbar, label)


def plot_vertices(vertex_values: dict, ax=None, cmap="RdBu_r", vmin=None, vmax=None, title=None,
                  colorbar=True, label=None, height: int = 300):
    """Any per-vertex map on the inflated surface (e.g. from ``volume_to_vertices``)."""
    img, (lo, hi) = render(vertex_values, cmap, vmin, vmax, height=height)
    return _draw(img, lo, hi, cmap, ax, title, colorbar, label)


def projected_labels(atlas_volume, affine, mesh: str = "fsaverage") -> dict:
    """Parcel id per vertex obtained the shortcut way: the volumetric atlas sampled onto the pial
    surface with ``vol_to_surf`` (most frequent label among the samples). For comparison with
    ``surface_labels`` only; do not use it for figures."""
    import nibabel as nib
    from nilearn import datasets, surface
    pial = datasets.load_fsaverage(mesh)["pial"]
    img = nib.Nifti1Image(np.asarray(atlas_volume, np.float32), affine)
    out = {}
    for hemi in ("left", "right"):
        part = pial.parts[hemi]
        proj = surface.vol_to_surf(img, (np.asarray(part.coordinates), np.asarray(part.faces)),
                                   interpolation="nearest_most_frequent")
        out[hemi] = np.rint(np.nan_to_num(proj)).astype(np.int32)
    return out


def volume_parcel_mismatch(atlas_volume, affine, n_rois: int = 400, networks: int = 7,
                           mesh: str = "fsaverage") -> dict:
    """Per vertex: 1 where the shortcut (``projected_labels``) gives a different parcel from the
    annotation, 0 where it agrees, NaN on the medial wall."""
    truth = surface_labels(n_rois, networks, mesh)
    proj = projected_labels(atlas_volume, affine, mesh)
    return {h: np.where(truth[h] > 0, (proj[h] != truth[h]).astype(float), np.nan)
            for h in ("left", "right")}


def volume_parcel_agreement(atlas_volume, affine, n_rois: int = 400, networks: int = 7,
                            mesh: str = "fsaverage") -> float:
    """Share of cortical vertices that get the right parcel when the volumetric atlas is
    projected with ``vol_to_surf``, against the annotation. This is the check behind the choice
    of the annotation route."""
    mm = volume_parcel_mismatch(atlas_volume, affine, n_rois, networks, mesh)
    allv = np.concatenate([mm["left"], mm["right"]])
    return float(1 - np.nanmean(allv))
