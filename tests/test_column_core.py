"""The one-column ocean pasted into the mixed-layer notebooks."""

import re
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from column_core import (
    CP,
    RHO0,
    RULES,
    Forcing,
    Place,
    deep_steady,
    density,
    load_places,
    make_forcing,
    run_column,
    stir,
)

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "notebooks" / "column_core.py"
WOCE_SITES = ROOT / "data" / "woce_sites.nc"
FORCING = ROOT / "data" / "forcing_2011.nc"
FLOOR_WARNING = "The mixed layer reached the bottom of the column: do not trust its depth."


def make_place(name="Test", lat=45.0, T=(15, 12, 8, 4, 2), S=(35, 35, 35, 35, 35),
               heating=None, stress=None):
    """A made-up place: stratified profile, seasonal heating, steady wind."""
    month = np.arange(12)
    if heating is None:
        heating = 30 + 100 * np.cos(2 * np.pi * (month - 6) / 12)
    if stress is None:
        stress = np.full(12, 0.1)
    return Place(name, lat, np.array([0.0, 100, 300, 1000, 4000]), np.array(T, float),
                 np.array(S, float), np.array(heating, float), np.array(stress, float),
                 np.full(12, 50.0))


def stable_column(n=40):
    rng = np.random.default_rng(0)
    T = np.sort(rng.uniform(2, 20, n))[::-1].copy()
    S = np.sort(rng.uniform(34, 36, n)).copy()
    return T, S


def test_density_formula():
    assert density(5.5, 35.0) == pytest.approx(-0.0055 * 100 + 0.77 * 35)


def test_rest_stays_at_rest():
    T, S = stable_column()
    T0, S0 = T.copy(), S.copy()
    assert stir(T, S, 5.0, 0.0) == 1
    np.testing.assert_array_equal(T, T0)
    np.testing.assert_array_equal(S, S0)


def test_stir_conserves():
    T, S = stable_column()
    T0, S0 = T.copy(), S.copy()
    n = stir(T, S, 5.0, 500.0)
    assert n > 1
    assert T.sum() == pytest.approx(T0.sum(), rel=1e-12)
    assert S.sum() == pytest.approx(S0.sum(), rel=1e-12)


@pytest.mark.parametrize("dz,dt", [(5, 3600), (2.5, 3600), (5, 1800)])
def test_energy_budget_depth(dz, dt):
    # uniform 10 C, S 35; 100 W/m2 into the top layer; 0.1 N/m2; constant 0.8; 20 days
    T = np.full(int(round(200 / dz)), 10.0)
    S = np.full_like(T, 35.0)
    energy = 0.8 * RHO0 * (0.1 / RHO0) ** 1.5 * dt
    for _ in range(int(round(20 * 86400 / dt))):
        T[0] += 100 * dt / (RHO0 * CP * dz)
        n = stir(T, S, dz, energy)
    assert n * dz == pytest.approx(41.3, rel=0.06)


def test_partial_mixing_is_used():
    T, S = np.array([15.0, 10.0, 5.0]), np.full(3, 35.0)
    T0 = T.copy()
    cost = 0.5 * 9.81 * (density(T[1], S[1]) - density(T[0], S[0])) * 5.0 * 1 * 5.0
    assert stir(T, S, 5.0, 0.5 * cost) == 1
    assert T0[0] > T[0] > T[1] > T0[1]
    assert T[2] == T0[2]


def test_same_seed_same_storms():
    place = make_place()
    a = make_forcing(place, seed=3)
    b = make_forcing(place, seed=3)
    c = make_forcing(place, seed=4)
    np.testing.assert_array_equal(a.stress, b.stress)
    assert not np.allclose(a.stress, c.stress)


def test_step_does_not_change_the_weather():
    place = make_place()
    hourly = make_forcing(place, dt=3600.0, years=1)
    half = make_forcing(place, dt=1800.0, years=1)
    np.testing.assert_allclose(half.stress[::2], hourly.stress, rtol=1e-12)


def test_storms_double_the_stirring_energy():
    place = make_place()
    stormy = make_forcing(place, years=20)
    calm = make_forcing(place, years=20, storms=False)
    ratio = np.mean(np.abs(stormy.stress) ** 1.5) / np.mean(np.abs(calm.stress) ** 1.5)
    assert ratio == pytest.approx(2.0, rel=0.1)


@pytest.mark.parametrize("lat,first_day,month", [(45.0, 243.5, 8), (-45.0, 60.9, 2)])
def test_start_month_and_interpolation(lat, first_day, month):
    place = make_place(lat=lat, heating=np.arange(12.0))
    forcing = make_forcing(place, storms=False, wind=2.0, heat=3.0)
    assert isinstance(forcing, Forcing)
    assert forcing.day[0] == pytest.approx(first_day, abs=0.1)
    assert len(forcing.day) == 2 * 8766
    # at the start of a month, halfway between the two monthly values
    assert forcing.heating[0] == pytest.approx(3.0 * (month - 0.5))
    np.testing.assert_allclose(forcing.stress, 0.2)


def test_heat_budget_closes(monkeypatch):
    content = []  # temperature summed over the column after every step

    def watched(T, S, *args):
        RULES["energy"](T, S, *args)
        content.append(T.sum())

    monkeypatch.setitem(RULES, "watched", watched)
    place = make_place()
    forcing = make_forcing(place, heat=1.5)
    run_column(place, forcing, "watched")
    year = 8766
    change = RHO0 * CP * 5.0 * (content[-1] - content[-1 - year])
    flux = np.abs(forcing.heating[-year:]).sum() * forcing.dt
    assert abs(change) < 1e-6 * flux


def test_run_shapes_and_monthly_depth():
    place = make_place()
    forcing = make_forcing(place, years=2)
    run = run_column(place, forcing, "energy")
    assert run.depth[0] == 2.5 and run.depth[-1] == 897.5
    assert run.T.shape == run.S.shape == (366, len(run.depth))
    np.testing.assert_array_equal(run.profile_day, forcing.day[-1 - 365 * 24::24])
    np.testing.assert_array_equal(run.day, forcing.day)
    assert run.mld.shape == run.day.shape
    last = slice(-8766, None)
    january = (run.day[last] % 365.25) < 365.25 / 12
    assert run.monthly_mld.shape == (12,)
    assert run.monthly_mld[0] == pytest.approx(run.mld[last][january].mean())
    assert not run.hit_floor


def test_floor_is_reported(capsys):
    place = make_place(T=[10] * 5, heating=np.full(12, -100.0))
    run = run_column(place, make_forcing(place, years=1), "energy")
    assert run.hit_floor
    assert run.mld.max() == 900.0
    assert FLOOR_WARNING in capsys.readouterr().out


def test_no_floor_no_warning(capsys):
    place = make_place()
    run = run_column(place, make_forcing(place, years=1), "energy")
    assert not run.hit_floor
    assert capsys.readouterr().out == ""


def test_fresh_lid_and_salinity():
    place = make_place(S=(35, 35.2, 35.4, 35.6, 35.8), stress=np.zeros(12),
                       heating=np.zeros(12))
    other = make_place(S=(36, 36.2, 36.4, 36.6, 36.8))
    forcing = make_forcing(place, years=1)
    salt = 5.0 * run_column(place, forcing, "energy").S[-1].sum()
    lid = 5.0 * run_column(place, forcing, "energy", fresh_lid=1.0).S[-1].sum()
    assert salt - lid == pytest.approx(100.0)
    swapped = run_column(place, forcing, "energy", salinity=other).S[-1].sum()
    assert 5.0 * swapped - salt == pytest.approx(900.0)
    uniform = run_column(place, forcing, "energy", salinity="uniform").S[-1]
    np.testing.assert_allclose(uniform, 35.0)


@pytest.mark.parametrize("lid", [-0.1, 2.1])
def test_lid_range(lid):
    place = make_place()
    with pytest.raises(ValueError, match="between 0 and 2"):
        run_column(place, make_forcing(place, years=1), "energy", fresh_lid=lid)


def test_unknown_salinity_is_refused():
    place = make_place()
    with pytest.raises(ValueError, match="uniform"):
        run_column(place, make_forcing(place, years=1), "energy", salinity="fresh")


def test_unknown_rule_lists_names():
    place = make_place()
    with pytest.raises(ValueError, match="energy"):
        run_column(place, make_forcing(place, years=1), "magic")


def test_rule_receives_what_it_needs(monkeypatch):
    seen = []

    def rule(T, S, state, dz, dt, stress, lat, stir_const):
        state["calls"] = state.get("calls", 0) + 1
        seen.append((state["calls"], dz, dt, stress, lat, stir_const))

    monkeypatch.setitem(RULES, "spy", rule)
    place = make_place()
    forcing = make_forcing(place, years=1, dt=86400.0)
    for _ in range(2):
        seen.clear()
        run_column(place, forcing, "spy", stir_const=0.3)
        assert seen[0] == (1, 5.0, 86400.0, forcing.stress[0], 45.0, 0.3)
        assert seen[-1][0] == len(forcing.day)


@pytest.fixture
def forcing_file(tmp_path):
    """A made-up forcing file for two of the places in the WOCE file."""
    names = ["North Pacific", "Arabian Sea"]
    values = (("place", "month"), np.ones((2, 12)))
    path = tmp_path / "forcing.nc"
    xr.Dataset(
        {"heating": values, "stress": values, "mld": values},
        coords={"place": names, "month": np.arange(1, 13),
                "lat": ("place", [55.0, 16.0])},
    ).to_netcdf(path)
    return path


def test_load_places(forcing_file):
    places = load_places(WOCE_SITES, forcing_file)
    assert list(places) == ["North Pacific", "Arabian Sea"]
    place = places["Arabian Sea"]
    assert place.name == "Arabian Sea" and place.lat == 16.0
    assert place.depth[0] == 0 and place.depth[-1] == 4250
    assert np.isfinite(place.T).all() and np.isfinite(place.S).all()
    assert place.T.shape == place.S.shape == place.depth.shape
    assert place.heating.shape == place.stress.shape == place.mld.shape == (12,)


def test_unknown_place_lists_names(forcing_file):
    places = load_places(WOCE_SITES, forcing_file)
    with pytest.raises(KeyError, match="North Pacific, Arabian Sea"):
        places["North Pacfic"]


@pytest.mark.skipif(not FORCING.exists(),
                    reason="data/forcing_2011.nc is not in the repository")
def test_real_places_run():
    places = load_places(WOCE_SITES, FORCING)
    assert len(places) == 6
    for place in places.values():
        run = run_column(place, make_forcing(place, years=1, dt=21600.0), "energy")
        assert np.isfinite(run.T).all() and np.isfinite(run.monthly_mld).all()


def test_deep_scale():
    depth, T = deep_steady(10.0, 2.0, 1.0, 1e-4)
    assert (depth[0], depth[-1], len(depth)) == (1000, 4000, 301)
    assert (T[0], T[-1]) == pytest.approx((10.0, 2.0))
    middle = 0.5 * (depth[1:] + depth[:-1])
    slope = np.polyfit(middle, np.log(np.abs(np.diff(T))), 1)[0]
    assert -1 / slope == pytest.approx(864, rel=0.02)


def test_deep_without_upwelling_is_straight():
    depth, T = deep_steady(10.0, 2.0, 0.0, 1e-4)
    np.testing.assert_allclose(T, np.linspace(10, 2, 301))


def test_words_kept_for_the_second_rule():
    text = CORE.read_text()
    text = re.sub(r"# --- visible: pwp ---.*?# --- end visible ---", "", text, flags=re.S)
    assert not re.findall("rotation|coriolis|shear|richardson", text, flags=re.I)
    assert "# --- visible: energy ---" in text and "# --- end visible ---" in text


def test_stored_profiles_are_those_of_their_day(monkeypatch):
    def count(T, S, state, *args):
        state["step"] = state.get("step", -1) + 1
        S[:] = state["step"]

    monkeypatch.setitem(RULES, "count", count)
    place = make_place()
    run = run_column(place, make_forcing(place, years=2), "count")
    np.testing.assert_array_equal(run.S[:, 0], np.arange(17531 - 365 * 24, 17532, 24))


def test_heating_and_cooling_reach_the_right_layers(monkeypatch):
    seen = []
    monkeypatch.setitem(RULES, "nothing", lambda T, *args: seen.append(T.copy()))
    place = make_place(T=[10] * 5)
    # 200 W/m2 of warming, then 100 W/m2 of cooling: the mean, 50 W/m2, is taken back
    # by the source
    forcing = Forcing(np.array([0.0, 1.0]), np.array([200.0, -100.0]),
                      np.zeros(2, complex), 3600.0)
    run_column(place, forcing, "nothing")

    kelvin = 3600.0 / (1026.0 * 3990.0 * 5.0)  # per W/m2 put into one 5 m layer
    top = 5.0 * np.arange(180)
    sunlight = (np.exp(-top / 15.0) - np.exp(-(top + 5.0) / 15.0)) / (1 - np.exp(-60.0))
    source = np.where(top < 300.0, -50.0 / 60, 0.0)
    surface = np.zeros(180)
    surface[0] = 1.0
    np.testing.assert_allclose(seen[0] - 10.0, kelvin * (200.0 * sunlight + source),
                               rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(seen[1] - seen[0], kelvin * (-100.0 * surface + source),
                               rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("dt", [3600.0, 600.0])
def test_energy_rule_supplies_the_wind_energy(dt):
    T, S = stable_column()
    expected_T, expected_S = T.copy(), S.copy()
    stir(expected_T, expected_S, 5.0, 0.2 * 1026 * (1.0 / 1026) ** 1.5 * dt)
    assert not np.array_equal(expected_T, T)
    RULES["energy"](T, S, {}, 5.0, dt, 0.6 + 0.8j, 45.0, 0.2)
    np.testing.assert_allclose(T, expected_T, rtol=1e-12)
    np.testing.assert_allclose(S, expected_S, rtol=1e-12)


def test_default_stirring_constant(monkeypatch):
    seen = []
    monkeypatch.setitem(RULES, "spy", lambda *args: seen.append(args[-1]))
    place = make_place()
    run_column(place, make_forcing(place, years=1, dt=86400.0), "spy")
    assert set(seen) == {0.2}


def test_storms_have_unit_variance_and_two_day_memory():
    place = make_place()
    forcing = make_forcing(place, years=20)
    x = (forcing.stress / 0.1 - 1) / 1.34
    variance = np.mean(np.abs(x) ** 2)
    assert variance == pytest.approx(1.0, abs=0.05)
    later = np.mean(x[48:] * np.conj(x[:-48])).real / variance  # 48 hourly steps
    assert later == pytest.approx(np.exp(-1), abs=0.05)


def test_mixed_layer_depth_on_a_known_profile(monkeypatch):
    monkeypatch.setitem(RULES, "nothing", lambda *args: None)
    depth = 5.0 * np.arange(20) + 2.5
    # density relative to the second layer, kg/m3
    rho = np.r_[-0.02, 0.0, np.full(3, 0.029), np.full(15, 0.031)]
    place = make_place()
    place.depth, place.T, place.S = depth, np.full(20, 10.0), 35 + rho / 0.77
    still = Forcing(np.array([0.0]), np.zeros(1), np.zeros(1, complex), 86400.0)
    run = run_column(place, still, "nothing", bottom=100.0)
    assert run.mld[0] == 27.5


def test_every_month_of_monthly_depth(monkeypatch):
    place = make_place()
    forcing = make_forcing(place, years=1, dt=86400.0)
    month = [int((day % 365.25) // (365.25 / 12)) for day in forcing.day]

    def set_depth(T, S, state, *args):
        k = state["step"] = state.get("step", -1) + 1
        T[:], S[:] = 10.0, 35.0
        S[2 + month[k]:] = 36.0  # January ends at layer 2, February at layer 3, ...

    monkeypatch.setitem(RULES, "months", set_depth)
    run = run_column(place, forcing, "months")
    np.testing.assert_allclose(run.monthly_mld, 5.0 * np.arange(2, 14) + 2.5)


@pytest.mark.parametrize("mixing", [0.0, -1e-4])
def test_deep_needs_mixing(mixing):
    with pytest.raises(ValueError, match="positive"):
        deep_steady(10.0, 2.0, 1.0, mixing)


def test_marker_lines_stand_alone():
    marks = [line for line in CORE.read_text().splitlines()
             if "# --- " in line]
    assert marks and len(marks) % 2 == 0
    for opening, closing in zip(marks[::2], marks[1::2]):
        assert re.fullmatch(r"# --- visible: \w+ ---", opening)
        assert closing == "# --- end visible ---"
