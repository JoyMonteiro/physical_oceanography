"""The pass criteria of scripts/check_columns.py, on made-up depths and limits."""

import json

import numpy as np
import pytest

import check_columns as check
import column_core


CASES = list(check.CLASS7_CASES)
MADE_UP = {CASES[0]: {"above": 10}, CASES[1]: {"below": 20}, CASES[2]: {"above": 30, "below": 40}}


@pytest.mark.parametrize("depths,ok", [
    ((11, 19, 35), True), ((10, 19, 35), False), ((11, 20, 35), False),
    ((11, 19, 30), False), ((11, 19, 40), False),
])
def test_class7_criteria(depths, ok):
    assert check.class7_pass(dict(zip(CASES, depths)), MADE_UP) is ok


def test_class7_table_uses_the_limits_of_the_file(monkeypatch, tmp_path, capsys):
    path = tmp_path / "reference.json"
    monkeypatch.setattr(check, "REFERENCE", path)
    depth = {("uniform", "North Pacific"): 19, (None, "North Pacific"): 11, (None, "North Atlantic"): 35}
    monkeypatch.setattr(check, "run_all", lambda cases, workers: {
        case: (np.full(12, depth[case[2], case[1]]), False) for case in cases})
    for limits, ok in ((MADE_UP, True), ({**MADE_UP, CASES[1]: {"below": 19}}, False)):
        path.write_text(json.dumps({"class7_limits": limits}))
        assert check.check_class7(1) is ok
    said = capsys.readouterr().out
    assert f"{CASES[1]} below 19, {CASES[2]} above 30 and below 40\n" in said


@pytest.mark.parametrize("content", [
    None, "", "[]", '{"mld_peak": {}}', '{"class7_limits": 3}', '{"class7_limits": {}}',
    json.dumps({"class7_limits": {**MADE_UP, CASES[0]: {}}}),
    json.dumps({"class7_limits": {**MADE_UP, CASES[0]: {"under": 10}}}),
    json.dumps({"class7_limits": {**MADE_UP, CASES[0]: {"above": "10"}}}),
])
def test_missing_limits_are_explained(monkeypatch, tmp_path, content):
    path = tmp_path / "reference_2011.json"
    if content is not None:
        path.write_text(content)
    monkeypatch.setattr(check, "REFERENCE", path)
    monkeypatch.setattr(check, "run_all", lambda *args: pytest.fail("runs were made first"))
    monkeypatch.setattr(check, "FORCING", check.WOCE_SITES)  # any file that is there
    monkeypatch.setattr("sys.argv", ["check_columns.py", "class7"])
    with pytest.raises(SystemExit) as stop:
        check.main()
    message = str(stop.value)
    assert str(path) in message and "class7_limits" in message and "not in the repository" in message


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
