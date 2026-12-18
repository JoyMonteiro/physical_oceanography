import numpy as np
import pytest
from climt_fv.lcs.domain import Domain
from climt_fv.lcs.driver import ModeRun
from matplotlib.contour import ContourSet

from lcs_movies import sea_level_movie, show
from lcs_movies.render import arrow_vectors, velocity_at_centres


@pytest.fixture
def case():
    dom = Domain(lon_w=40.0, lon_e=60.0, lat_s=-10.0, lat_n=10.0, res=1.0, coriolis="equatorial")
    rng = np.random.default_rng(0)
    ny, nx = dom.ny, dom.nx_interior
    frames = {
        "p": rng.normal(size=(3, ny, nx)).astype(np.float32),
        "d": 0.05 * rng.normal(size=(3, ny, nx)).astype(np.float32),
        "u": rng.normal(size=(3, ny, nx + 1)).astype(np.float32),
        "v": rng.normal(size=(3, ny + 1, nx)).astype(np.float32),
    }
    run = ModeRun(t=86400.0 * np.arange(1, 4), frames=[frames], dt=[600.0], steps_per_frame=[144])
    return dom, run


def test_three_frames(case):
    dom, run = case
    anim = sea_level_movie(run, dom, winds=(dom.wind("x", lat_m=0.0, dlat=10.0),))
    assert len(list(anim.new_frame_seq())) == 3


def test_sqrt_arrows_length(case):
    dom, run = case
    anim = sea_level_movie(run, dom, sqrt_arrows=True, arrow_every=1)
    anim.set_frame(2)
    q = anim.quiver
    u, v = velocity_at_centres(run.frames[0]["u"][2], run.frames[0]["v"][2], dom)
    speed = np.hypot(u, v).ravel()
    np.testing.assert_allclose(np.hypot(q.U, q.V).ravel(), np.sqrt(speed), rtol=1e-5)


def test_show_html(case):
    dom, run = case
    html = show(sea_level_movie(run, dom))
    assert "<script" in html.data


@pytest.mark.parametrize("zero_first", [False, True])
def test_arrow_scale_fixed(case, zero_first):
    dom, run = case
    if zero_first:
        run.frames[0]["u"][0] = 0.0
        run.frames[0]["v"][0] = 0.0
    anim = sea_level_movie(run, dom, arrow_every=1)
    q = anim.quiver
    scales = []
    for i in (0, 2):
        anim.set_frame(i)
        q.figure.canvas.draw()
        scales.append(q.scale)
    assert np.isfinite(scales[0]) and scales[0] > 0
    assert scales[0] == scales[1]


def test_all_zero_scale_finite(case):
    dom, run = case
    for k in ("u", "v"):
        run.frames[0][k][:] = 0.0
    anim = sea_level_movie(run, dom)
    anim.quiver.figure.canvas.draw()
    assert np.isfinite(anim.quiver.scale)


def test_show_embed_limit(case, monkeypatch):
    import matplotlib as mpl
    dom, run = case
    anim = sea_level_movie(run, dom)
    seen = {}
    monkeypatch.setattr(anim, "to_jshtml",
                        lambda: seen.setdefault("lim", mpl.rcParams["animation.embed_limit"]) and "<script>")
    before = mpl.rcParams["animation.embed_limit"]
    show(anim, embed_limit=123.0)
    assert seen["lim"] == 123.0
    assert mpl.rcParams["animation.embed_limit"] == before


def test_arrows_drawn_above_shading(case):
    """The shading is redrawn every frame; the arrows must stay on top of it."""
    dom, run = case
    anim = sea_level_movie(run, dom, arrow_every=1)
    anim.set_frame(2)
    ax = anim.quiver.axes
    shading = [a for a in ax.get_children() if isinstance(a, ContourSet)]
    assert shading
    assert all(anim.quiver.get_zorder() > a.get_zorder() for a in shading)


def test_zero_inside_middle_colour_bin(case):
    """Round-off (±1e-14) must not split into two colours: 0 lies inside the middle bin."""
    dom, run = case
    anim = sea_level_movie(run, dom)
    lev = np.asarray(anim.levels)
    assert not np.any(lev == 0.0)
    mid = np.searchsorted(lev, 0.0)
    assert lev[mid - 1] < 0.0 < lev[mid]
    np.testing.assert_allclose(-lev[mid - 1], lev[mid])


def test_figure_height_follows_domain(case):
    dom, run = case   # 20° × 20°
    wide = Domain(lon_w=0.0, lon_e=100.0, lat_s=-10.0, lat_n=10.0, res=1.0, coriolis="equatorial")
    ny, nx = wide.ny, wide.nx_interior
    frames = {"p": np.zeros((2, ny, nx), np.float32), "d": np.zeros((2, ny, nx), np.float32),
              "u": np.zeros((2, ny, nx + 1), np.float32), "v": np.zeros((2, ny + 1, nx), np.float32)}
    run_w = ModeRun(t=86400.0 * np.arange(1, 3), frames=[frames], dt=[600.0], steps_per_frame=[144])
    h_square = sea_level_movie(run, dom).figure.get_figheight()
    h_wide = sea_level_movie(run_w, wide).figure.get_figheight()
    assert h_wide < h_square


def test_velocity_at_centres_periodic():
    """Cyclic in x: u has nx faces and the last centre averages the last face with the first."""
    dom = Domain(lon_w=0.0, lon_e=4.0, lat_s=-2.0, lat_n=2.0, res=1.0, coriolis="equatorial", periodic_x=True)
    u = np.tile(np.array([1.0, 2.0, 3.0, 4.0]), (dom.ny, 1))          # (ny, nx) faces
    v = np.arange((dom.ny + 1) * 4, dtype=float).reshape(dom.ny + 1, 4)
    uc, vc = velocity_at_centres(u, v, dom)
    np.testing.assert_allclose(uc[0], [1.5, 2.5, 3.5, 2.5])
    np.testing.assert_allclose(vc, 0.5 * (v[:-1] + v[1:]))


def test_plain_arrow_length_is_speed(case):
    """Without sqrt_arrows the arrow components are the velocity itself, drawn on the run-wide scale."""
    dom, run = case
    anim = sea_level_movie(run, dom, arrow_every=1)
    anim.set_frame(1)
    u, v = velocity_at_centres(run.frames[0]["u"][1], run.frames[0]["v"][1], dom)
    np.testing.assert_allclose(anim.quiver.U, u.ravel(), rtol=1e-5)
    np.testing.assert_allclose(anim.quiver.V, v.ravel(), rtol=1e-5)
    au, av = arrow_vectors(u, v)
    np.testing.assert_array_equal(au, u)
    np.testing.assert_array_equal(av, v)


def test_wind_key_follows_tau0(case):
    dom, run = case
    anim = sea_level_movie(run, dom, winds=(dom.wind("x", tau0=0.25, lat_m=0.0, dlat=10.0),))
    from matplotlib.quiver import QuiverKey
    labels = [k.text.get_text() for k in anim.figure.axes[0].get_children() if isinstance(k, QuiverKey)]
    assert any("0.25 N m⁻²" in t for t in labels)


def test_wind_patch_missed_by_sampling_draws_cleanly():
    """A wind patch narrower than the arrow spacing gives all-zero wind arrows; the key must still draw."""
    import warnings
    dom = Domain(lon_w=0.0, lon_e=180.0, lat_s=-20.0, lat_n=20.0, res=1.0, coriolis="equatorial")
    ny, nx = dom.ny, dom.nx_interior
    frames = {"p": np.zeros((2, ny, nx), np.float32), "d": np.zeros((2, ny, nx), np.float32),
              "u": np.zeros((2, ny, nx + 1), np.float32), "v": np.zeros((2, ny + 1, nx), np.float32)}
    run = ModeRun(t=86400.0 * np.arange(1, 3), frames=[frames], dt=[600.0], steps_per_frame=[144])
    anim = sea_level_movie(run, dom, winds=(dom.wind("x", lat_m=0.0, dlat=10.0),))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        anim.figure.canvas.draw()
