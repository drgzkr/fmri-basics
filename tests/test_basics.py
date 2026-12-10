"""Tests for runs, nifti, atlas and roi on small synthetic volumes (no downloads)."""
import numpy as np
import pytest

from fmri_basics import atlas, nifti, roi, runs


@pytest.fixture
def toy():
    """A 6x5x4 volume, 30 timepoints, three parcels; parcel 3 has no signal (all zeros),
    and one voxel of parcel 1 is all zeros too."""
    rng = np.random.default_rng(0)
    labels = np.zeros((6, 5, 4), np.int32)
    labels[:2] = 1
    labels[2:4] = 2
    labels[4:] = 3
    data = rng.normal(size=labels.shape + (30,)).astype(np.float32)
    data[labels == 3] = 0
    data[0, 0, 0] = 0
    return data, labels


# runs ------------------------------------------------------------------------------------------

def test_concat_split_round_trip():
    rng = np.random.default_rng(1)
    parts = [rng.normal(size=(4, n)) for n in (10, 7, 12)]
    data, edges = runs.concat(parts)
    assert data.shape == (4, 29)
    assert edges.tolist() == [[0, 10], [10, 17], [17, 29]]
    for a, b in zip(parts, runs.split(data, edges)):
        np.testing.assert_array_equal(a, b)
    assert runs.run_index(edges).tolist() == [0] * 10 + [1] * 7 + [2] * 12


def test_bad_edges_are_refused():
    with pytest.raises(ValueError):
        runs.check_edges([[0, 5], [6, 10]], 10)
    with pytest.raises(ValueError):
        runs.concat([np.zeros((3, 4)), np.zeros((2, 4))])


def test_zscore_per_run_and_nan_rows():
    rng = np.random.default_rng(2)
    x = rng.normal(5, 3, size=(3, 20))
    x[1] = np.nan          # no data
    x[2, :10] = 4.0        # constant in run 1
    z = runs.zscore(x, runs.edges_from_lengths([10, 10]))
    np.testing.assert_allclose(z[0, :10].mean(), 0, atol=1e-12)
    np.testing.assert_allclose(z[0, 10:].std(), 1)
    assert np.isnan(z[1]).all()
    assert np.isnan(z[2, :10]).all() and np.isfinite(z[2, 10:]).all()
    from scipy.stats import zscore as sz
    np.testing.assert_allclose(runs.zscore(x[:1]), sz(x[:1], axis=1))


# nifti -----------------------------------------------------------------------------------------

def test_2d_round_trip(toy):
    data, labels = toy
    mask = labels == 2
    rows = nifti.to_2d(data, mask)
    assert rows.shape == (mask.sum(), 30)
    back = nifti.from_2d(rows, mask)
    np.testing.assert_array_equal(back[mask], data[mask])
    assert np.isnan(back[~mask]).all()


def test_save_load_keeps_tr(tmp_path):
    import nibabel as nib
    img = nib.Nifti1Image(np.ones((2, 2, 2, 3), np.float32), np.eye(4))
    img.header.set_zooms((2, 2, 2, 1.5))
    img.header.set_xyzt_units("mm", "sec")
    nib.save(img, tmp_path / "x.nii.gz")
    v = nifti.load(tmp_path / "x.nii.gz")
    assert v.tr == 1.5 and v.data.shape == (2, 2, 2, 3)
    assert nifti.header_summary(tmp_path / "x.nii.gz")["shape"] == (2, 2, 2, 3)


# atlas -----------------------------------------------------------------------------------------

def test_resample_identity_and_downsample():
    labels = np.arange(4 * 4 * 4).reshape(4, 4, 4)
    aff = np.diag([2.0, 2, 2, 1])
    np.testing.assert_array_equal(atlas.resample_labels(labels, aff, (4, 4, 4), aff), labels)
    # a grid of 4 mm voxels picks every other source voxel
    out = atlas.resample_labels(labels, aff, (2, 2, 2), np.diag([4.0, 4, 4, 1]))
    np.testing.assert_array_equal(out, labels[::2, ::2, ::2])
    # target voxels beyond the source get 0
    shifted = np.diag([2.0, 2, 2, 1])
    shifted[:3, 3] = 100
    assert (atlas.resample_labels(labels, aff, (2, 2, 2), shifted) == 0).all()


def test_schaefer_table():
    t = atlas.schaefer_table(["7Networks_LH_Vis_1", "7Networks_RH_Default_PFCm_2"])
    assert t["id"].tolist() == [1, 2]
    assert t["hemi"].tolist() == ["L", "R"]
    assert t["network"].tolist() == ["Vis", "Default"]


# roi -------------------------------------------------------------------------------------------

def test_roi_means_matches_slow_version_and_keeps_empty_parcels_nan(toy):
    data, labels = toy
    m = roi.roi_means(data, labels, n_rois=4)          # parcel 4 does not exist at all
    for k in (1, 2):
        vox = roi.roi_voxels(data, labels, k)
        np.testing.assert_allclose(m[k - 1], vox.astype(float).mean(0), rtol=1e-6, atol=1e-9)
    assert np.isnan(m[2]).all() and np.isnan(m[3]).all()
    assert roi.roi_voxel_counts(data, labels, 4).tolist() == [39, 40, 0, 0]


def test_values_to_volume(toy):
    _, labels = toy
    vol = roi.values_to_volume([1.0, 2.0, np.nan], labels)
    assert (vol[labels == 1] == 1).all() and (vol[labels == 2] == 2).all()
    assert np.isnan(vol[labels == 3]).all()


def test_nan_parcel_flows_through_zscore(toy):
    data, labels = toy
    z = runs.zscore(roi.roi_means(data, labels, 3))
    assert np.isnan(z[2]).all() and np.isfinite(z[:2]).all()
    assert runs.valid_rows(z).tolist() == [True, True, False]


def test_searchlight_neighbourhoods():
    mask = np.ones((3, 3, 3), bool)
    nb = roi.searchlight_indices(mask, 1.0)
    centre = 13  # (1, 1, 1) in C order
    assert len(nb[centre]) == 7 and len(nb[0]) == 4


def test_constant_voxels_have_no_signal(toy):
    data, labels = toy
    data = data.copy()
    data[2, 0, 0] = 7.0                       # a constant voxel inside parcel 2
    assert roi.roi_voxel_counts(data, labels, 3).tolist() == [39, 39, 0]
    assert len(roi.roi_voxels(data, labels, 2)) == 39


# plotting helpers (pure functions) ------------------------------------------------------------

def test_network_order_and_block_means():
    from fmri_basics import plotting
    nets = np.array(["B", "A", "B", "A", "C"])
    idx, sorted_nets = plotting.network_order(nets)
    assert idx.tolist() == [0, 2, 1, 3, 4]
    assert sorted_nets.tolist() == ["B", "B", "A", "A", "C"]
    m = np.arange(25, dtype=float).reshape(5, 5)
    m[4] = np.nan                              # a NaN row is ignored, not propagated
    names, blocks = plotting.block_means(m, nets)
    assert names == ["B", "A", "C"]
    assert blocks[0, 0] == np.mean([m[0, 2], m[2, 0]])
    assert np.isnan(blocks[2, 2])
    _, means, counts = plotting.network_means(np.array([1.0, 2, 3, np.nan, 5]), nets)
    assert means.tolist() == [2.0, 2.0, 5.0] and counts.tolist() == [2, 1, 1]


def test_show_prints_source(capsys):
    from fmri_basics import show, roi
    show(roi.roi_means)
    out = capsys.readouterr().out
    assert "def roi_means" in out and "roi.py" in out


def test_errors_say_what_to_do():
    import pytest
    from fmri_basics import nifti, roi, runs
    rng = np.random.default_rng(0)
    data = rng.normal(size=(4, 4, 4, 10))
    labels = np.ones((4, 4, 4), int)
    with pytest.raises(ValueError, match="atlas.to_data_grid"):
        roi.roi_means(data, np.ones((5, 4, 4), int))
    with pytest.raises(ValueError, match="4-D"):
        roi.roi_means(data[..., 0], labels)
    ts = rng.normal(size=(10, 3))                     # (T, n_features) by mistake
    with pytest.raises(ValueError, match=r"data\.T"):
        runs.zscore(ts, edges=[[0, 5], [5, 10]])
    with pytest.raises(ValueError, match="to_2d"):
        nifti.from_2d(np.zeros(5), labels > 0)


def test_within_run():
    from fmri_basics import runs
    edges = [[0, 5], [5, 10]]
    t0 = np.array([3, 4, 6, 9])
    assert runs.within_run(t0 + 1, t0, edges).tolist() == [True, False, True, False]
    assert runs.within_run(t0 - 4, t0, edges).tolist() == [False, True, False, True]
