"""Notebook 10, T-S mixing: the formulas, the figures and messages, and a run from top to bottom.

Students can read this file. So it does not state what the notebook asks them to find: the numbers
are for other waters, depths and shares.
"""

import re
import shutil
import subprocess
import sys
import types

import matplotlib

matplotlib.use("Agg")

import build_08_column_energy_budget as build_08
import build_10_ts_mixing as build_10
import column_core
import gsw
import matplotlib.pyplot as plt
import nbformat
import numpy as np
import pytest
from build_10_ts_mixing import (
    TS_PLACES,
    linear_sigma0,
    load_profiles,
    mix,
    to_teos,
)
from test_column_notebooks import (
    ROOT,
    WOCE_SITES,
    Reply,
    execute,
    find_cell,
    printed,
    set_knobs,
)

NOTEBOOK_10 = ROOT / "notebooks" / "10_ts_mixing.ipynb"

TOOLS, FORMULAS, DATA = "#@title The tools", "def linear_sigma0(", "# Find the data"
CHOOSE, MIX, COMPARE = "temperature_1 = ", "0.5 is half and half", "tangent_at = "
PACIFIC, DEEP_SALT, SHALLOW_SALT = "oyashio_depth = ", "aden_depth = ", "place_1 = "
PACIFIC_LOOK = 'show_profiles(profiles, "Subtropical'
ARABIAN_LOOK = 'show_profiles(profiles, "Northern'
SETUP = (TOOLS, FORMULAS, DATA)
LESSONS = (CHOOSE, MIX, COMPARE, PACIFIC_LOOK, PACIFIC, ARABIAN_LOOK, DEEP_SALT, SHALLOW_SALT)

COLD = to_teos(2.0, 34.0, 30, 330)
WARM = to_teos(16.0, 36.9, 30, 330)
HALF = mix(COLD, WARM, 0.5)
OTHER_WATERS = dict(temperature_1=8.0, salinity_1=34.0, temperature_2=27.0, salinity_2=35.0)


# ----------------------------------------------------------------- the formulas


def test_density_of_a_mixture():
    a, b = to_teos(8.0, 34.0, 30, 330), to_teos(27.0, 35.0, 30, 330)
    # worked out with gsw alone
    assert gsw.sigma0(*a) == pytest.approx(26.4903, abs=0.0002)
    assert gsw.sigma0(*b) == pytest.approx(22.7189, abs=0.0002)
    assert gsw.sigma0(*mix(a, b, 0.5)) == pytest.approx(25.0151, abs=0.0002)


def test_ends_nearly_equal():
    sigma_cold, sigma_warm = gsw.sigma0(*COLD), gsw.sigma0(*WARM)
    assert sigma_cold == pytest.approx(27.17, abs=0.01)
    assert sigma_warm == pytest.approx(27.21, abs=0.01)
    assert abs(sigma_warm - sigma_cold) < 0.05


@pytest.mark.parametrize("tangent_at", [0.0, 0.5, 1.0])
def test_linear_has_no_gain(tangent_at):
    tangent = mix(COLD, WARM, tangent_at)
    ends = (linear_sigma0(*COLD, *tangent) + linear_sigma0(*WARM, *tangent)) / 2
    assert abs(linear_sigma0(*HALF, *tangent) - ends) < 1e-10


@pytest.mark.parametrize("point", [COLD, HALF, WARM])
def test_linear_touches_the_real_formula(point):
    assert linear_sigma0(*point, *point) == gsw.sigma0(*point)
    for step in ((0.01, 0), (0, 0.01)):  # and it has the same slopes there
        a, b = [(point[0] + sign * step[0], point[1] + sign * step[1]) for sign in (1, -1)]
        real = gsw.sigma0(*a) - gsw.sigma0(*b)
        assert linear_sigma0(*a, *point) - linear_sigma0(*b, *point) == pytest.approx(real, rel=1e-4)


def test_mixing_conserves_salt_and_heat():
    kg_cold, kg_warm = 3.0, 1.25
    mixture = mix(COLD, WARM, kg_warm / (kg_cold + kg_warm))
    for before_cold, before_warm, after in zip(COLD, WARM, mixture):  # salt, then heat
        assert (kg_cold + kg_warm) * after == pytest.approx(
            kg_cold * before_cold + kg_warm * before_warm, rel=1e-14)


def test_to_teos():
    SA, CT = to_teos(2.0, 34.0, 30, 330)
    assert SA == pytest.approx(gsw.SA_from_SP(34.0, 0, 330, 30), abs=1e-12)
    assert CT == pytest.approx(gsw.CT_from_pt(SA, 2.0), abs=1e-12)
    deep = to_teos(2.0, 34.0, 30, 180, depth=1000)[0]
    assert deep == pytest.approx(gsw.SA_from_SP(34.0, gsw.p_from_z(-1000, 30), 180, 30), abs=1e-12)


# ----------------------------------------------------------------- the file


def test_committed_notebook_is_the_built_one():
    built = nbformat.writes(build_10.build())
    assert NOTEBOOK_10.read_text() == built + "\n" * (not built.endswith("\n"))


def test_committed_notebook_has_no_outputs():
    code = [cell for cell in nbformat.read(NOTEBOOK_10, as_version=4).cells if cell.cell_type == "code"]
    assert len(code) == len(SETUP) + len(LESSONS)
    for cell in code:
        assert cell.outputs == [] and cell.execution_count is None


@pytest.mark.parametrize("word", [r"\bcards?\b", "2011", "forcing", "Coriolis", "def stir", "run_column"])
def test_words_that_do_not_belong(word):
    for cell in build_10.build().cells:
        assert not re.search(word, cell.source, re.IGNORECASE)


def test_woce_finder_is_the_one_of_notebook_08():
    tools = find_cell(build_10.build(), TOOLS).source
    model = build_08.core_cells(["energy"])[0].source
    for name in ("find_woce", "_keep", "_look_for", "_is_woce", "_holds", "_stop"):
        source = re.search(rf"def {name}\(.*?(?=\n\n\n)", tools, re.DOTALL)[0]
        assert source in model


# ----------------------------------------------------------------- cells, one at a time


@pytest.fixture
def cells(tmp_path, monkeypatch):
    """Runs the cells that contain the given texts, in this order, in a folder with the data."""
    folder = tmp_path / "work" / "notebooks"
    folder.mkdir(parents=True)
    monkeypatch.chdir(folder)
    shutil.copy(WOCE_SITES, folder)
    monkeypatch.setattr(plt, "show", lambda: None)
    space = types.ModuleType("notebook_cells")
    monkeypatch.setitem(sys.modules, "notebook_cells", space)
    nb = build_10.build()

    def run(*parts, **knobs):
        plt.close("all")
        for part in parts:
            exec(set_knobs(find_cell(nb, part).source, **knobs), vars(space))

    run.space, run.folder = space, folder
    yield run
    plt.close("all")


def numbers(out, label):
    """The numbers at the end of the line of the table that starts with ``label``."""
    line = next(line for line in out.splitlines() if line.startswith(label))
    return [float(word) for word in line[len(label):].split() if re.fullmatch(r"-?\d+\.\d+", word)]


@pytest.mark.parametrize("lesson", LESSONS)
def test_each_section_needs_only_the_setup(cells, lesson):
    cells(*SETUP)
    cells(lesson)
    assert len(plt.get_fignums()) == 1


@pytest.mark.parametrize("lesson", (DATA, *LESSONS))
def test_tools_cell_skipped(cells, capsys, lesson):
    cells(lesson)
    assert "Set up" in capsys.readouterr().out
    assert not plt.get_fignums()


def stops(cells, capsys, *parts, **knobs):
    """What a student reads when a cell stops gently."""
    capsys.readouterr()
    with pytest.raises(cells.space.Stopped):
        cells(*parts, **knobs)
    return capsys.readouterr().out


@pytest.mark.parametrize("lesson", (DATA, MIX, COMPARE))
def test_formulas_cell_skipped(cells, capsys, lesson):
    cells(TOOLS)
    assert "three formulas" in stops(cells, capsys, lesson)


@pytest.mark.parametrize("lesson", (PACIFIC_LOOK, PACIFIC, ARABIAN_LOOK, DEEP_SALT, SHALLOW_SALT))
def test_data_cell_skipped(cells, capsys, lesson):
    cells(TOOLS, FORMULAS)
    assert "Find the data" in stops(cells, capsys, lesson)


def test_setup_cells_can_be_run_again(cells, capsys):
    cells(*SETUP)
    cells(CHOOSE, temperature_1=5.0)
    cells(TOOLS, PACIFIC)
    capsys.readouterr()
    cells(TOOLS, MIX)
    assert "5 °C" in capsys.readouterr().out  # the chosen waters are still there
    cells(FORMULAS, DATA, TOOLS, COMPARE, SHALLOW_SALT)


KNOBS = {
    CHOOSE: dict(temperature_1=(0, 30), salinity_1=(30, 40), temperature_2=(0, 30), salinity_2=(30, 40)),
    MIX: dict(share=(0, 1)),
    COMPARE: dict(share=(0, 1), tangent_at=(0, 1)),
    PACIFIC: dict(oyashio_depth=(0, 1500), kuroshio_depth=(0, 1500), share=(0, 1)),
    DEEP_SALT: dict(aden_depth=(0, 1500), southern_depth=(0, 1500), share=(0, 1)),
    SHALLOW_SALT: dict(depth_1=(0, 1500), depth_2=(0, 1500), share=(0, 1), compare_depth=(0, 1500)),
}
RANGES = [(lesson, knob, ends) for lesson, knobs in KNOBS.items() for knob, ends in knobs.items()]


@pytest.mark.parametrize("lesson,knob,ends", RANGES)
def test_ends_of_each_knob(cells, capsys, lesson, knob, ends):
    cells(*SETUP)
    low, high = ends
    line = re.search(rf"(?m)^{knob} = .*$", find_cell(build_10.build(), lesson).source)[0]
    assert f"({low} to {high})" in line  # the range that the student reads
    capsys.readouterr()
    for value in ends:
        with np.errstate(all="raise"):
            cells(lesson, **{knob: value})
            if lesson == CHOOSE:  # the choice is carried into the next two sections
                cells(MIX, COMPARE)
        plt.gcf().canvas.draw()
    out = capsys.readouterr().out
    assert "nan" not in out and "inf" not in out and "-0.000" not in out
    step = 0.1 * (high - low)
    for value in (low - step, high + step, "a lot"):
        message = stops(cells, capsys, lesson, **{knob: value})
        assert knob in message and f"{low} to {high}" in message


@pytest.mark.parametrize("value", [float("nan"), float("inf"), None, "0.5"])
def test_check_refuses_what_is_not_a_number(value, capsys):
    with pytest.raises(column_core.Stopped):
        build_10.check("share", value, 0, 1)
    assert "share has to be a number from 0 to 1" in capsys.readouterr().out


@pytest.mark.parametrize("one,two", [
    ((0, 30), (30, 40)), ((0, 40), (30, 30)), ((0, 30), (0, 40)), ((30, 35), (30, 35)),
])
def test_corners_of_the_two_waters(cells, capsys, one, two):
    cells(*SETUP)
    cells(CHOOSE, temperature_1=one[0], salinity_1=one[1], temperature_2=two[0], salinity_2=two[1])
    for tangent_at in (0, 1):
        capsys.readouterr()
        cells(MIX, share=0.5)
        cells(COMPARE, tangent_at=tangent_at)
        plt.gcf().canvas.draw()
        out = capsys.readouterr().out
        assert "nan" not in out and "-0.000" not in out
        assert numbers(out, "mixture minus average")[-1] == 0  # the linear formula


@pytest.mark.parametrize("knob", ["place_1", "place_2", "compare_place"])
def test_places_of_the_shallow_run(cells, capsys, knob):
    cells(*SETUP)
    for place in ("Northern Arabian Sea", "Southern Arabian Sea", "Gulf of Aden"):
        cells(SHALLOW_SALT, **{knob: place})
    message = stops(cells, capsys, SHALLOW_SALT, **{knob: "Gulf of Eden"})
    assert "Gulf of Eden" in message and "Gulf of Aden" in message


def test_a_bad_choice_does_not_replace_the_waters(cells, capsys):
    cells(*SETUP)
    stops(cells, capsys, CHOOSE, temperature_1=99.0)
    cells(MIX)
    assert "2 °C" in capsys.readouterr().out


# ----------------------------------------------------------------- numbers a student reads


def test_numbers_of_section_3(cells, capsys):
    cells(*SETUP)
    cells(CHOOSE, **OTHER_WATERS)
    capsys.readouterr()
    cells(COMPARE)
    out = capsys.readouterr().out
    gain, linear_gain = numbers(out, "mixture minus average")
    assert gain == pytest.approx(0.4105, abs=0.001) and linear_gain == 0  # worked out with gsw alone
    real, linear = numbers(out, "mixture ")[-2:]
    assert real == linear == pytest.approx(25.015, abs=0.001)  # the tangent is taken here


def test_uneven_shares(cells, capsys):
    cells(*SETUP)
    capsys.readouterr()
    cells(COMPARE, share=0.2)
    out = capsys.readouterr().out
    average = 0.8 * gsw.sigma0(*COLD) + 0.2 * gsw.sigma0(*WARM)
    assert numbers(out, "average of the two")[0] == pytest.approx(average, abs=0.001)
    assert numbers(out, "mixture ")[0] == pytest.approx(mix(COLD, WARM, 0.2)[1], abs=0.01)


def ocean_mixture(first, second, share):
    profiles = load_profiles(WOCE_SITES)
    a, b = profiles[first[0]].at(first[1]), profiles[second[0]].at(second[1])
    return a, b, mix(a, b, share)


@pytest.mark.parametrize("depths,share", [((0, 0), 0.5), ((50, 0), 0.0), ((300, 900), 0.35)])
def test_pacific_table(cells, capsys, depths, share):
    cells(*SETUP)
    capsys.readouterr()
    cells(PACIFIC, oyashio_depth=depths[0], kuroshio_depth=depths[1], share=share)
    out = capsys.readouterr().out
    a, b, mixture = ocean_mixture(("Oyashio", depths[0]), ("Kuroshio Extension", depths[1]), share)
    shared = (1 - share) * gsw.sigma0(*a) + share * gsw.sigma0(*b)
    np.testing.assert_allclose(numbers(out, "mixture "), [mixture[1], mixture[0], gsw.sigma0(*mixture),
                                                          shared], atol=0.0051)
    heaviest = re.search(r"straight line: +(\S+) kg", out)
    assert float(heaviest[1]) == pytest.approx(max(gsw.sigma0(*a), gsw.sigma0(*b)), abs=0.0051)
    minimum = numbers(out, "salinity minimum")
    np.testing.assert_allclose(minimum[:3], [6.71, 34.22, 26.716], atol=0.0051)


# The numbers in the next three tests were worked out from woce_sites.nc and gsw without this module.


@pytest.mark.parametrize("depths,share,expected", [
    ((300, 900), 0.35, [2.88, 34.11, 27.060, 27.058]), ((850, 250), 0.45, [7.03, 34.54, 26.924, 26.793])])
def test_pacific_mixture_against_fixed_numbers(cells, capsys, depths, share, expected):
    cells(*SETUP)
    capsys.readouterr()
    cells(PACIFIC, oyashio_depth=depths[0], kuroshio_depth=depths[1], share=share)
    np.testing.assert_allclose(numbers(capsys.readouterr().out, "mixture "), expected, atol=0.0011)


@pytest.mark.parametrize("depths,real,line", [
    ((500, 600), "27.126 kg/m³, at share 0.00", "27.126 kg/m³, at share 0.00"),
    ((300, 600), "26.949 kg/m³, at share 0.11", "26.948 kg/m³, at share 0.00"),
    ((400, 700), "27.052 kg/m³, at share 0.64", "27.049 kg/m³, at share 1.00")])
def test_heaviest_mixture(cells, capsys, depths, real, line):
    cells(*SETUP)
    capsys.readouterr()
    cells(PACIFIC, oyashio_depth=depths[0], kuroshio_depth=depths[1])
    out = capsys.readouterr().out
    assert re.search(rf"real formula: +{re.escape(real)}\n", out)
    assert re.search(rf"straight line: +{re.escape(line)}\n", out)


@pytest.mark.parametrize("first,second,share,depth", [
    (("Southern Arabian Sea", 450), ("Northern Arabian Sea", 320), 0.4, 392),
    (("Gulf of Aden", 150), ("Northern Arabian Sea", 400), 0.25, 200)])
def test_depth_where_the_mixture_lies(cells, capsys, first, second, share, depth):
    cells(*SETUP)
    capsys.readouterr()
    cells(SHALLOW_SALT, place_1=first[0], depth_1=first[1], place_2=second[0], depth_2=second[1], share=share)
    out = capsys.readouterr().out
    assert f"In the Southern Arabian Sea, water as heavy as the mixture lies at about {depth} m." in out


def test_mixture_outside_the_range_of_the_surroundings(monkeypatch, capsys):
    monkeypatch.setattr(plt, "show", lambda: None)
    profiles = load_profiles(WOCE_SITES)
    aden = profiles["Gulf of Aden"]
    top = aden.depth <= 300
    profiles["Gulf of Aden"] = build_10.Profile(aden.depth[top], aden.SA[top], aden.CT[top])
    said = {}
    for depth in (0, 200, 700):  # southern water of 22.4, 26.3 and 27.2, against 23.5 to 26.7
        water = ("Southern Arabian Sea", depth)
        build_10.mix_ocean(profiles, water, water, 0.3, target=water, surroundings="Gulf of Aden")
        said[depth] = capsys.readouterr().out
    plt.close("all")
    assert "The mixture is lighter than all the water of the Gulf of Aden." in said[0]
    assert "In the Gulf of Aden, water as heavy as the mixture lies at about" in said[200]
    assert "The mixture is heavier than all the water of the Gulf of Aden." in said[700]


def test_surface_water_lies_at_its_own_surface(cells, capsys):
    cells(*SETUP)
    for share in np.linspace(0, 1, 11):  # rounding must not make it lighter than itself
        capsys.readouterr()
        cells(SHALLOW_SALT, place_1="Southern Arabian Sea", place_2="Southern Arabian Sea",
              share=float(share))
        assert "lies at about 0 m" in capsys.readouterr().out


@pytest.mark.parametrize("heading,first_run,also", [
    ("## 4", PACIFIC, ("not the tangent of section 3", "right at one point only")),
    ("## 5", DEEP_SALT, ("average",))])
def test_ocean_sections_explain_the_straight_line(heading, first_run, also):
    """Before the first run of the section, in words that match the heading of the column."""
    nb = build_10.build()
    start = next(i for i, cell in enumerate(nb.cells) if cell.source.startswith(heading))
    end = nb.cells.index(find_cell(nb, first_run))
    text = " ".join(" ".join(cell.source for cell in nb.cells[start:end]).split())
    assert "*straight line*" in text and "real densities" in text
    assert all(words in text for words in also)
    later = [cell.source for cell in nb.cells[start:] if cell.cell_type == "markdown"]
    assert not any("linear" in source for source in later)


def test_straight_line_is_the_heading_of_the_column(cells, capsys):
    cells(*SETUP)
    for lesson, heading in ((COMPARE, "tangent"), (PACIFIC, "straight line"),
                            (DEEP_SALT, "straight line"), (SHALLOW_SALT, "straight line")):
        capsys.readouterr()
        cells(lesson)
        assert capsys.readouterr().out.splitlines()[1].endswith(" " + heading)


@pytest.mark.parametrize("lesson,knobs", [
    (PACIFIC, {}), (PACIFIC, dict(oyashio_depth=100, kuroshio_depth=200)), (DEEP_SALT, {}),
    (SHALLOW_SALT, {}), (SHALLOW_SALT, dict(place_2="Northern Arabian Sea", compare_depth=75,
                                          compare_place="Southern Arabian Sea"))])
def test_depth_labels_are_clear_of_the_curves(cells, lesson, knobs):
    cells(*SETUP)
    cells(lesson, **knobs)
    fig = plt.gcf()
    fig.canvas.draw()
    ax = fig.axes[0]
    labels = [text for text in ax.texts if text.get_text() in ("200 m", "1500 m")]
    assert len(labels) >= 2
    for label in labels:
        box = label.get_window_extent()
        for line in ax.lines:
            x, y = ax.transData.transform(line.get_xydata()).T
            steps = np.linspace(0, len(x) - 1, 200 * len(x))
            points = np.column_stack([np.interp(steps, range(len(x)), v) for v in (x, y)])
            assert not any(box.contains(*point) for point in points), (label.get_text(), line)


def test_the_salinity_minimum_is_at_600_m():
    profile = load_profiles(WOCE_SITES)["Subtropical North Pacific"]
    assert profile.depth[np.nanargmin(profile.SA)] == 600


def test_profiles_the_text_describes():
    """What sections 4 and 5 say about the measurements, or take for granted in a question."""
    profiles = load_profiles(WOCE_SITES)
    assert set(profiles) == set(TS_PLACES)
    oyashio, north, south = (profiles[name] for name in (
        "Oyashio", "Northern Arabian Sea", "Southern Arabian Sea"))
    top = oyashio.depth <= 1000  # it is coldest at some depth, not at the surface or far down
    assert 0 < oyashio.depth[top][np.argmin(oyashio.CT[top])] < 300
    # the north is salty in the top 50 m, and has a second, smaller peak near 250 m
    assert north.SA[north.depth <= 50].min() > north.at(250)[0]
    assert north.at(250)[0] > max(north.at(175)[0], north.at(400)[0])
    assert south.depth[np.nanargmax(south.SA)] == 75
    assert south.at(600)[0] - south.at(350)[0] == pytest.approx(0.035, abs=0.005)


def test_the_share_that_matches_a_salinity():
    a, b, _ = ocean_mixture(("Oyashio", 1200), ("Kuroshio Extension", 800), 0)
    target = load_profiles(WOCE_SITES)["Subtropical North Pacific"].at(1000)
    share = (target[0] - a[0]) / (b[0] - a[0])
    assert share == pytest.approx(0.6204, abs=0.0005)  # worked out from the file and gsw alone
    np.testing.assert_allclose(mix(a, b, share), [34.4873, 3.361], atol=0.0006)
    assert target[1] == pytest.approx(3.582, abs=0.0006)


def test_waters_the_text_asks_for():
    """Every search in the text can succeed, and the sensitivities it quotes are right."""
    # section 3: pairs of nearly the same density that gain more than 0.5, or less than 0.05
    T, S = (knob.ravel() for knob in np.meshgrid(np.arange(0.0, 31, 2), np.arange(30.0, 41)))
    waters = np.array(to_teos(T, S, 30, 330))
    a, b = waters[:, :, None], waters[:, None, :]
    gain = gsw.sigma0(*mix(a, b, 0.5)) - (gsw.sigma0(*a) + gsw.sigma0(*b)) / 2
    even = (abs(gsw.sigma0(*a) - gsw.sigma0(*b)) < 0.1) & (T[:, None] != T)
    assert (gain[even] > 0.5).any() and (gain[even] < 0.05).any()
    for warmth, change in ((25, 0.30), (1, 0.07)):
        a, b = (to_teos(warmth + half, 35.0, 30, 330) for half in (-0.5, 0.5))
        assert gsw.sigma0(*a) - gsw.sigma0(*b) == pytest.approx(change, abs=0.006)
    # section 4: two waters lighter than the salinity minimum, and a heavier mixture, somewhere in the
    # range of depths that the text gives
    profiles = load_profiles(WOCE_SITES)
    star = gsw.sigma0(*profiles["Subtropical North Pacific"].at(600))
    a = np.array(profiles["Oyashio"].at(np.arange(100, 151, 5)))[:, :, None, None]
    b = np.array(profiles["Kuroshio Extension"].at(np.arange(400, 501, 10)))[:, None, :, None]
    lighter = np.maximum(gsw.sigma0(*a), gsw.sigma0(*b)) < star
    assert (lighter & (gsw.sigma0(*mix(a, b, np.linspace(0, 1, 21))) > star)).any()
    # section 5: some share gives the salinity of the north at 700 m
    south, north, aden = (profiles[name].at(700)[0] for name in (
        "Southern Arabian Sea", "Northern Arabian Sea", "Gulf of Aden"))
    assert south < north < aden


# ----------------------------------------------------------------- gsw and the data file


@pytest.fixture
def no_gsw(cells, monkeypatch):
    """gsw is missing. Returns a function that sets what a pretended pip does, and its calls."""
    monkeypatch.setitem(sys.modules, "gsw", None)  # makes "import gsw" fail
    calls = []

    def choose(works):
        def run(command, **options):
            calls.append(command)
            if works:
                monkeypatch.setitem(sys.modules, "gsw", gsw)
            return subprocess.CompletedProcess(command, 0 if works else 1, "", "no network")

        monkeypatch.setattr(subprocess, "run", run)
        return calls

    return choose


def test_gsw_is_installed_when_missing(cells, no_gsw, capsys):
    calls = no_gsw(works=True)
    cells(*SETUP)
    assert calls == [[sys.executable, "-m", "pip", "install", "-q", "gsw"]]
    assert "Installing gsw" in capsys.readouterr().out
    assert cells.space.gsw is gsw
    cells(TOOLS)
    assert len(calls) == 1


def test_gsw_cannot_be_installed(cells, no_gsw, capsys):
    calls = no_gsw(works=False)
    with pytest.raises(BaseException) as stopped:
        cells(TOOLS)
    assert type(stopped.value).__name__ == "Stopped"
    out = capsys.readouterr().out
    assert "Could not install gsw" in out and "run this cell again" in out
    assert len(calls) == 1


def test_gsw_is_not_installed_when_present(cells, monkeypatch, capsys):
    monkeypatch.setattr(subprocess, "run", lambda *args, **options: pytest.fail("pip was called"))
    cells(TOOLS)
    assert "Installing" not in capsys.readouterr().out


def test_missing_data_file(cells, monkeypatch, capsys):
    (cells.folder / "woce_sites.nc").unlink()
    cells(TOOLS, FORMULAS)
    cells.space.urlopen = lambda url, **options: Reply(ConnectionError("line dropped"))
    assert "Could not fetch woce_sites.nc" in stops(cells, capsys, DATA)
    asked = []

    def urlopen(url, **options):
        asked.append(url)
        return Reply(WOCE_SITES.read_bytes())

    cells.space.urlopen = urlopen
    cells(DATA, PACIFIC)
    assert asked == [column_core.WOCE_URL]


def test_a_link_to_a_file_that_is_gone_is_left_alone(cells, capsys):
    path = cells.folder / "woce_sites.nc"
    path.unlink()
    path.symlink_to("gone.nc")
    cells(TOOLS, FORMULAS)
    cells.space.urlopen = lambda url, **options: Reply(WOCE_SITES.read_bytes())
    assert str(path) in stops(cells, capsys, DATA)
    assert path.is_symlink() and not (cells.folder / "gone.nc").exists()


# ----------------------------------------------------------------- the whole notebook


def test_notebook_runs(tmp_path):
    shutil.copy(WOCE_SITES, tmp_path)
    nb = execute(build_10.build(), tmp_path)
    outputs = [output for cell in nb.cells for output in cell.get("outputs", [])]
    assert not [output for output in outputs if output.output_type == "error"]
    assert not [output.text for output in outputs if output.get("name") == "stderr"]
    assert len([output for output in outputs if "image/png" in output.get("data", {})]) == len(LESSONS)
    assert "Set up" not in "".join(printed(cell) for cell in nb.cells)


def test_notebook_without_its_data_cell(tmp_path):
    """In a real kernel, a cell that stops shows its message and no traceback."""
    nb = build_10.build()
    nb.cells.remove(find_cell(nb, DATA))
    nb = execute(nb, tmp_path, allow_errors=True)
    shown = {part: printed(find_cell(nb, part)) for part in LESSONS}
    assert not any("Traceback" in text or "Error" in text for text in shown.values())
    for part, text in shown.items():
        assert ('Run the cell "Find the data"' in text) == (part not in (CHOOSE, MIX, COMPARE))
