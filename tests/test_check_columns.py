"""The pass criteria of scripts/check_columns.py, on made-up depths."""

import numpy as np
import pytest

import check_columns as check
import column_core


@pytest.mark.parametrize("depths,ok", [
    ((149, 401, 299), True), ((150, 401, 299), False),
    ((149, 400, 299), False), ((149, 401, 300), False),
])
def test_class7_criteria(depths, ok):
    assert check.class7_pass(*depths) is ok


def test_places_criteria():
    depth = {"North Atlantic": 3, "North Pacific": 2,
             "Southeast Pacific": 3, "South of Indian Ocean": 2}
    assert check.places_pass(depth)
    for deep in ("North Atlantic", "Southeast Pacific"):
        assert not check.places_pass({**depth, deep: 1})


def test_sensitivity_criteria():
    coarse = np.array([100.0, 100.0, 100.0, 20.0, 20.0])
    fine = np.array([109.0, 111.0, 89.0, 24.0, 26.0])
    np.testing.assert_array_equal(check.sensitivity_pass(coarse, fine),
                                  [True, False, False, True, False])


def test_steps_that_use_every_pass_are_counted(monkeypatch):
    # A jet in still water: find how many passes the first step needs, then allow just as many
    # (the step uses them all) and one more (it does not).
    def step(most):
        monkeypatch.setattr(column_core, "MOST_PASSES", most)
        T, S = np.full(40, 10.0), 35 + 0.05 * np.arange(40)
        state = {"V": np.zeros(40, complex)}
        state["V"][18:22] = 0.6
        with check.count_full_steps() as count:
            column_core.RULES["pwp"](T, S, state, 5.0, 3600.0, 0j, 45.0, 0.2)
        return count.full, S

    settled = step(200)[1]
    needed = next(most for most in range(1, 200) if np.array_equal(step(most)[1], settled))
    assert needed > 3
    assert [step(most)[0] for most in (needed - 1, needed, needed + 1, 200)] == [1, 1, 0, 0]
    assert "range" not in vars(column_core)


def test_counting_does_not_change_a_run():
    month = np.arange(12)
    place = column_core.Place("Test", 45.0, np.array([0.0, 100, 1000]), np.array([15.0, 10, 5]),
                              np.full(3, 35.0), 100 * np.cos(np.pi * (month - 6) / 6),
                              np.full(12, 0.1), np.full(12, 50.0))
    forcing = column_core.make_forcing(place, years=0.2)
    alone = column_core.run_column(place, forcing, "pwp")
    with check.count_full_steps() as count:
        counted = column_core.run_column(place, forcing, "pwp")
    np.testing.assert_array_equal(alone.T, counted.T)
    np.testing.assert_array_equal(alone.mld, counted.mld)
    assert 0 <= count.full < len(forcing.day)


def test_every_case_is_run():
    assert check.CLASS7_SEEDS == (1, 2, 3, 4, 5) and check.SENSITIVITY_SEEDS == (1, 2, 3)
    for a, b in check.HALVINGS:
        halved = np.array(check.GRIDS[a]) / check.GRIDS[b]
        assert sorted(halved) == [1, 2]


def test_missing_forcing_is_explained(monkeypatch, tmp_path):
    monkeypatch.setattr(check, "FORCING", tmp_path / "forcing_2011.nc")
    monkeypatch.setattr("sys.argv", ["check_columns.py", "places"])
    with pytest.raises(SystemExit, match="forcing_2011.nc is missing"):
        check.main()


def test_failed_check_gives_a_failing_status(monkeypatch, tmp_path):
    (tmp_path / "forcing").touch()
    monkeypatch.setattr(check, "FORCING", tmp_path / "forcing")
    monkeypatch.setattr("sys.argv", ["check_columns.py", "places"])
    for ok, status in [(True, 0), (False, 1)]:
        monkeypatch.setitem(check.CHECKS, "places", lambda workers: ok)
        with pytest.raises(SystemExit) as stop:
            check.main()
        assert stop.value.code == status
