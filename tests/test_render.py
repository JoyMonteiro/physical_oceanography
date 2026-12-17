import numpy as np
import pytest
from climt_fv.lcs.domain import Domain
from climt_fv.lcs.driver import ModeRun

from lcs_movies import sea_level_movie, show
from lcs_movies.render import velocity_at_centres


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
    anim._func(2)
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
        anim._func(i)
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
    monkeypatch.setattr(anim, "to_jshtml", lambda: seen.setdefault("lim", mpl.rcParams["animation.embed_limit"]) and "<script>")
    before = mpl.rcParams["animation.embed_limit"]
    show(anim, embed_limit=123.0)
    assert seen["lim"] == 123.0
    assert mpl.rcParams["animation.embed_limit"] == before
