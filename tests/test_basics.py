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


def test_clean_and_qc():
    from fmri_basics import clean, qc, runs
    rng = np.random.default_rng(1)
    T, tr = 120, 2.0
    edges = runs.edges_from_lengths([60, 60])
    t = np.arange(T)
    drift = np.where(t < 60, 0.05 * t, 3 - 0.05 * (t - 60))
    conf = rng.normal(size=(T, 2))
    data = rng.normal(size=(5, T)) + drift
    data[1] += 3 * conf[:, 0]
    data[3] = np.nan                                           # a NaN row stays NaN
    res = clean.regress_out(data, conf, edges)
    assert np.isnan(res[3]).all() and np.isfinite(res[[0, 1, 2, 4]]).all()
    assert abs(np.corrcoef(res[1], conf[:, 0])[0, 1]) < 1e-8
    r2 = clean.variance_explained(data, conf, edges)
    assert r2[1] > 0.5 and np.isnan(r2[3])
    # per-run detrending removes the tent-shaped drift
    flat = clean.detrend(drift[None, :] + 10, edges)
    assert all(np.ptp(seg) < 1e-9 for seg in runs.split(flat, edges))   # flat within each run
    assert clean.cosine_basis(T, tr, 128, edges).shape == (T, 2 * int(2 * 60 * tr / 128))
    hp = clean.highpass(data, tr, 128, edges)
    bp = clean.bandpass(data, tr, 0.01, 0.1, edges)
    assert np.isnan(hp[3]).all() and np.isnan(bp[3]).all() and np.isfinite(bp[0]).all()
    keep = clean.scrub_mask(np.r_[np.zeros(10), 1.0, np.zeros(9)], 0.5, before=1, after=2)
    assert keep.tolist() == [True] * 9 + [False] * 4 + [True] * 7
    x, e = runs.select(data, edges, np.r_[np.ones(60, bool), np.zeros(60, bool)])
    assert x.shape == (5, 60) and e.tolist() == [[0, 60]]
    pc = qc.pattern_change(data, edges)
    assert np.isnan(pc[[0, 60]]).all() and np.isfinite(pc[1:60]).all()
    assert np.isnan(qc.dvars(data, edges)[60])
    motion = np.zeros((T, 6)); motion[50:, 3] = 0.01            # 0.01 rad = 0.5 mm at 50 mm
    assert np.isclose(qc.framewise_displacement(motion)[50], 0.5)
    f, p = qc.power_spectrum(data, tr, edges)
    assert p.shape == (5, len(f)) and np.isnan(p[3]).all()
    import pandas as pd
    assert clean.expand(pd.DataFrame(motion, columns=clean.MOTION)).shape == (T, 24)
    with pytest.raises(ValueError, match="fillna"):
        clean.regress_out(data, np.r_[np.nan, np.zeros(T - 1)], edges)


def test_states_from_bounds():
    from fmri_basics import states
    T = 12
    b = np.zeros(T, int); b[[4, 8]] = [2, 3]            # GSBS style: order of detection as values
    assert states.as_vector(b).tolist() == states.as_vector([4, 8], T).tolist()
    assert states.labels(b).tolist() == [1] * 4 + [2] * 4 + [3] * 4
    assert states.edges(b).tolist() == [[0, 4], [4, 8], [8, 12]]
    rng = np.random.default_rng(0)
    p = rng.normal(size=(6, 3))
    data = np.repeat(p, 4, axis=1) + 0.01 * rng.normal(size=(6, T))
    data = np.vstack([data, np.full(T, np.nan)])          # a NaN row
    assert np.allclose(states.patterns(data, b)[:6], p, atol=0.02)
    s = states.strengths(data, b)
    assert (s[[4, 8]] > 0).all() and (np.delete(s, [4, 8]) == 0).all()
    assert np.isclose(s[4], 1 - np.corrcoef(p[:, 0], p[:, 1])[0, 1], atol=0.01)


def test_segmentation_figures():
    import matplotlib
    matplotlib.use("Agg")
    from fmri_basics import plotting
    rng = np.random.default_rng(1)
    data = np.repeat(rng.normal(size=(8, 4)), 10, axis=1) + 0.3 * rng.normal(size=(8, 40))
    data[2] = np.nan
    b = np.zeros(40, int); b[[10, 20, 30]] = 1
    _, m = plotting.time_by_time(data, b)
    assert m.shape == (40, 40)
    tdists = np.r_[0, 0, np.linspace(1, 3, 5), np.linspace(3, 1, 5)]
    fig = plotting.segmentation(data, b, tdists=tdists, tr=2.0)
    assert len(fig.axes) >= 4


def test_nulls_keep_what_they_say():
    from fmri_basics import nulls
    rng = np.random.default_rng(0)
    edges = runs.edges_from_lengths([50, 70])
    x = np.cumsum(rng.standard_normal((3, 120)), axis=1)
    x[1] = np.nan
    # circular shift and shuffle keep each run's values; phase randomisation keeps its spectrum
    for f in (nulls.circular_shift, nulls.shuffle_timepoints):
        y = f(x, edges, rng)
        for a, b in edges:
            assert np.allclose(np.sort(y[[0, 2], a:b]), np.sort(x[[0, 2], a:b]))
    y = nulls.phase_randomise(x, edges, rng)
    assert np.isnan(y[1]).all()
    for a, b in edges:
        assert np.allclose(np.abs(np.fft.rfft(y[[0, 2], a:b])), np.abs(np.fft.rfft(x[[0, 2], a:b])))
    # shared phases keep the correlation between rows exactly, separate phases do not
    for a, b in edges:
        ys = nulls.phase_randomise(x[[0, 2], a:b], rng=rng)
        assert np.isclose(np.corrcoef(ys)[0, 1], np.corrcoef(x[[0, 2], a:b])[0, 1])
    # boundary nulls keep the count per run and never mark a run start
    b = np.zeros(120, bool)
    b[[10, 25, 33, 60, 80, 95, 110]] = True
    durations = lambda v: sorted(np.diff(np.r_[0, np.flatnonzero(v[:50]), 50]))
    for _ in range(100):
        for f in (nulls.shift_bounds, nulls.shuffle_states, nulls.random_bounds):
            nb = f(b, edges=edges, rng=rng)
            assert nb[:50].sum() == 3 and nb[50:].sum() == 4 and not nb[0] and not nb[50]
        assert durations(nulls.shuffle_states(b, edges=edges, rng=rng)) == durations(b)
        assert nulls.shuffle_states(b, edges=edges, rng=rng, fix_last=True)[[33, 110]].all()
    assert nulls.shift_bounds([10, 25, 33, 60, 80, 95, 110], edges=edges, rng=rng).sum() == 7
    d = nulls.distribution(lambda v: v.sum(), lambda g: nulls.random_bounds(b, edges=edges, rng=g), n=5)
    assert d.shape == (5,) and (d == 7).all()


def test_state_patterns_figure():
    import matplotlib
    matplotlib.use("Agg")
    from fmri_basics import plotting
    p = np.arange(12, dtype=float).reshape(4, 3)
    p[1] = np.nan
    b = np.zeros(12, bool)
    b[[4, 8]] = True
    fig = plotting.state_patterns(p, b, networks=["A", "A", "B", "B"], tr=2.0)
    assert len(fig.axes) == 3


def test_fit_gsbs_per_run_with_nan_rows():
    pytest.importorskip("statesegmentation")
    from fmri_basics import states
    rng = np.random.default_rng(0)
    pattern = rng.standard_normal((6, 3))
    x = np.repeat(pattern, 10, axis=1) + 0.1 * rng.standard_normal((6, 30))
    x = np.concatenate([x, x], axis=1)
    x[2] = np.nan
    fits = states.fit_gsbs(x, kmax=6, edges=runs.edges_from_lengths([30, 30]), warn=False)
    assert len(fits) == 2
    for g in fits:
        assert g.rows.tolist() == [True, True, False, True, True, True]
        assert g.state_patterns.shape[1] == 5 and len(g.states) == 30
        assert sorted(np.flatnonzero(g.deltas)) == [10, 20]



def test_p_values_and_corrections():
    from fmri_basics import stats
    null = np.arange(1, 100, dtype=float)          # 99 draws
    assert stats.p_value(100.0, null) == pytest.approx(1 / 100)        # never zero
    assert stats.p_value(50.0, null) == pytest.approx(51 / 100)
    assert np.isnan(stats.p_value(np.nan, null))
    sym = np.r_[-null, null]
    assert stats.p_value(-150.0, sym, "abs") == stats.p_value(150.0, sym, "abs")
    p = np.array([0.01, 0.04, 0.03, np.nan, 0.5])
    np.testing.assert_allclose(stats.bonferroni(p), [0.04, 0.16, 0.12, np.nan, 1.0])
    np.testing.assert_allclose(stats.holm(p), [0.04, 0.09, 0.09, np.nan, 0.5])
    np.testing.assert_allclose(stats.fdr_bh(p), [0.04, 0.16 / 3, 0.16 / 3, np.nan, 0.5])
    rng = np.random.default_rng(0)
    pmax, thr = stats.max_statistic(np.array([0.0, 5.0, np.nan]), rng.standard_normal((999, 3)), "abs")
    assert pmax[1] == pytest.approx(1 / 1000) and np.isnan(pmax[2]) and 1 < thr < 3


def test_shift_test_and_block_bootstrap():
    from fmri_basics import stats
    rng = np.random.default_rng(1)
    a, b = rng.standard_normal((3, 40)), rng.standard_normal(40)
    c = stats.circular_xcorr(a, b)
    assert c[2, 5] == pytest.approx(np.corrcoef(a[2], np.roll(b, 5))[0, 1])
    X, y = rng.standard_normal((4, 110)), rng.standard_normal(110)
    edges = runs.edges_from_lengths([50, 60])
    obs, null = stats.shift_test(X, y, edges, n=20)
    Z, yz = runs.zscore(X, edges), runs.zscore(y[None], edges)[0]
    np.testing.assert_allclose(obs, [np.corrcoef(z, yz)[0, 1] for z in Z])
    assert null.shape == (20, 4)
    d = stats.block_bootstrap(lambda x: x, np.arange(110.0), 7, edges, n=5)
    assert d.shape == (5, 110)
    assert (d[:, :50] < 50).all() and (d[:, 50:] >= 50).all()    # no block crosses runs
