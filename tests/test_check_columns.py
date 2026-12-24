"""The pass criteria of scripts/check_columns.py, on made-up depths."""

import numpy as np
import pytest

import check_columns as check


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
