"""The notebooks built on the one-column ocean: contents, and a run from top to bottom."""

import re
import shutil
import sys
import types
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import build_08_column_energy_budget as build_08
import column_core
import matplotlib.pyplot as plt
import nbformat
import numpy as np
import pytest
from column_core import (
    Place,
    Places,
    Stopped,
    find_data,
    find_woce,
    make_forcing,
    plot_year,
)
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell

ROOT = Path(__file__).resolve().parents[1]
WOCE_SITES = ROOT / "data" / "woce_sites.nc"
FORCING = ROOT / "data" / "forcing_2011.nc"
NOTEBOOK_08 = ROOT / "notebooks" / "08_column_energy_budget.ipynb"
UPLOAD = "Upload forcing_2011.nc (your teacher will share it), then run this cell again."
FLOOR = "reached the bottom of the column"


def execute(nb, folder, **options):
    """Run a copy of the notebook in ``folder`` with a fresh kernel."""
    nb = nbformat.from_dict(nb)
    NotebookClient(nb, timeout=120, kernel_name="python3",
                   resources={"metadata": {"path": str(folder)}}, **options).execute()
    return nb


def printed(cell):
    """What a reader sees below a cell, figures left out."""
    shown = []
    for output in cell.get("outputs", []):
        shown.append(output.get("text", ""))
        shown += output.get("traceback", [])
    return "\n".join(shown)


def find_cell(nb, text):
    """The one code cell that contains ``text``."""
    found = [cell for cell in nb.cells if cell.cell_type == "code" and text in cell.source]
    assert len(found) == 1, f"{len(found)} cells contain {text!r}"
    return found[0]


def cells_from(nb, heading):
    """Code cells after the text cell that starts with ``heading``."""
    start = [i for i, cell in enumerate(nb.cells) if cell.source.startswith(heading)]
    assert len(start) == 1
    return [cell for cell in nb.cells[start[0]:] if cell.cell_type == "code"]


@pytest.fixture
def module(monkeypatch):
    """An empty module to run cells in."""
    alone = types.ModuleType("notebook_cells")
    monkeypatch.setitem(sys.modules, "notebook_cells", alone)
    monkeypatch.setattr(plt, "show", lambda: None)
    yield alone
    plt.close("all")


@pytest.fixture
def empty(tmp_path, monkeypatch):
    """A working folder without data files, two levels down so that ../data is empty too."""
    folder = tmp_path / "work" / "notebooks"
    folder.mkdir(parents=True)
    monkeypatch.chdir(folder)
    return folder


def set_knobs(source, **knobs):
    for name, value in knobs.items():
        source, n = re.subn(rf"(?m)^{name} = \S.*?(?=\s+#)", f"{name} = {value!r}", source)
        assert n == 1, name
    return source


# ----------------------------------------------------------------- the file


def test_committed_notebook_is_the_built_one():
    built = nbformat.writes(build_08.build())
    assert NOTEBOOK_08.read_text() == built + "\n" * (not built.endswith("\n"))


def test_committed_notebook_has_no_outputs():
    nb = nbformat.read(NOTEBOOK_08, as_version=4)
    code = [cell for cell in nb.cells if cell.cell_type == "code"]
    assert code
    for cell in code:
        assert cell.outputs == [] and cell.execution_count is None


@pytest.mark.parametrize("word", ["rotation", "Coriolis", "shear", "Richardson", "pwp"])
def test_words_students_have_not_met(word):
    for cell in build_08.build().cells:
        assert word.lower() not in cell.source.lower()


# ----------------------------------------------------------------- the pasted model


@pytest.mark.parametrize("rules", [["energy"], ["energy", "pwp"]])
def test_core_cells(rules, module):
    plumbing, *visible = build_08.core_cells(rules)
    assert plumbing.metadata["cellView"] == "form"
    assert plumbing.source.startswith("#@title")
    assert len(visible) == len(rules)
    for cell in visible:
        assert "cellView" not in cell.metadata
    assert "def stir(" in visible[0].source and "def stir(" not in plumbing.source
    for cell in [plumbing, *visible]:
        assert "# --- " not in cell.source
        exec(cell.source, vars(module))
    assert list(module.RULES) == rules
    place = Place("Test", 45.0, np.array([0.0, 1000]), np.array([15.0, 5]), np.array([35.0, 35]),
                  np.zeros(12), np.full(12, 0.1), np.full(12, 50.0))
    for rule in rules:
        run = module.run_column(place, module.make_forcing(place, years=0.1), rule)
        assert np.isfinite(run.T).all()


# ----------------------------------------------------------------- finding the data


def test_find_data_order(empty):
    folders = [empty / "data", empty.parent / "data", empty]
    for folder in folders:
        folder.mkdir(exist_ok=True)
        for name in ("woce_sites.nc", "forcing_2011.nc"):
            (folder / name).write_text(str(folder))
    for folder in folders:
        woce, forcing = find_data()
        assert isinstance(woce, Path) and isinstance(forcing, Path)
        assert (woce.name, forcing.name) == ("woce_sites.nc", "forcing_2011.nc")
        assert woce.read_text() == forcing.read_text() == str(folder)
        woce.unlink()
        forcing.unlink()


class Reply:
    def __init__(self, content):
        self.content = content

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read(self):
        if isinstance(self.content, Exception):
            raise self.content
        return self.content


def test_missing_woce_file_is_fetched_once(empty, monkeypatch):
    asked = []

    def urlopen(url, **options):
        asked.append(url)
        return Reply(b"profiles")

    monkeypatch.setattr(column_core, "urlopen", urlopen)
    assert find_woce().read_bytes() == b"profiles"
    assert find_woce().read_bytes() == b"profiles"
    address = "raw.githubusercontent.com/JoyMonteiro/physical_oceanography/main/data/woce_sites.nc"
    assert asked == [f"https://{address}"]


def test_broken_download_leaves_no_file(empty, monkeypatch, capsys):
    monkeypatch.setattr(column_core, "urlopen",
                        lambda url, **options: Reply(ConnectionError("line dropped")))
    with pytest.raises(Stopped):
        find_woce()
    assert "woce_sites.nc" in capsys.readouterr().out
    assert list(empty.iterdir()) == []


def test_missing_forcing_stops_with_a_message(empty, capsys):
    shutil.copy(WOCE_SITES, empty)
    with pytest.raises(Stopped):
        find_data()
    assert capsys.readouterr().out.strip() == UPLOAD


@pytest.mark.parametrize("uploads,found", [
    ({"forcing_2011.nc": b"values"}, True),
    ({"forcing_2011 (1).nc": b"values"}, True),  # a second download gets such a name
    ({"notes.txt": b"wrong file"}, False),
    ({}, False),                                 # the box was closed
])
def test_upload_box_on_colab(empty, monkeypatch, capsys, uploads, found):
    shutil.copy(WOCE_SITES, empty)
    colab = types.ModuleType("google.colab")
    colab.files = types.SimpleNamespace(upload=lambda: uploads)
    monkeypatch.setitem(sys.modules, "google", types.ModuleType("google"))
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    if found:
        assert find_data()[1].read_bytes() == b"values"
    else:
        with pytest.raises(Stopped):
            find_data()
        assert UPLOAD in capsys.readouterr().out
        assert not (empty / "forcing_2011.nc").exists()


def test_asking_for_a_place_before_the_data_are_found(capsys):
    with pytest.raises(Stopped):
        Places()["North Atlantic"]
    assert "Find the data" in capsys.readouterr().out
    find_cell(build_08.build(), "# Find the data")  # the message names a cell that is there


# ----------------------------------------------------------------- the plot


@pytest.mark.parametrize("lat,winter", [(45.0, "March"), (-45.0, "September")])
def test_plot_year(monkeypatch, capsys, lat, winter):
    monkeypatch.setattr(plt, "show", lambda: None)
    place = Place("Test", lat, np.array([0.0, 1000]), np.array([15.0, 5]), np.array([35.0, 35]),
                  30 * np.cos(np.arange(12) * np.pi / 6), np.full(12, 0.1), 50.0 + np.arange(12))
    run = column_core.run_column(place, make_forcing(place, years=1, dt=21600.0), "energy")
    plot_year({"one": run, "two": run}, place)
    year, *profiles = plt.gcf().axes
    assert "Mixed-layer depth" in year.get_title()
    lines = {line.get_label(): line for line in year.lines}
    assert {"one", "two"} < set(lines)
    label = next(name for name in lines if "2011 maps" in name)
    np.testing.assert_array_equal(lines[label].get_ydata(), place.mld)
    np.testing.assert_allclose(lines["one"].get_ydata(), run.monthly_mld)
    np.testing.assert_allclose(lines[label].get_xdata(), lines["one"].get_xdata())
    styles = {(line.get_linestyle(), line.get_color()) for line in map(lines.get, ("one", "two", label))}
    assert len({style for style, _ in styles}) == len({color for _, color in styles}) == 3
    for ax in (year, *profiles):
        low, high = ax.get_ylim()
        assert low > high == 0  # depth increases downwards
    assert all(re.search(r"\(.+\)", ax.get_xlabel()) for ax in profiles)
    assert "(m)" in year.get_ylabel()

    first_winter = next(ax for ax in profiles if ax.get_title().startswith("End of winter")
                        and ax.get_xlabel().startswith("temperature"))
    assert winter[:3] in first_winter.get_title()
    middle = (np.arange(12)[2 if lat > 0 else 8] + 0.5) * 365.25 / 12
    day = np.argmin(np.abs(run.profile_day % 365.25 - middle))
    np.testing.assert_array_equal(first_winter.lines[0].get_xdata(), run.T[day])
    out = capsys.readouterr().out
    assert "61 m in December" in out and "2011 maps" in out
    plt.close("all")


# ----------------------------------------------------------------- notebook 08, run


CLASS_RUNS = ["atlantic_run", "pacific_run", "swapped_run", "uniform_run"]


@pytest.fixture(scope="module")
def executed(tmp_path_factory):
    if not FORCING.exists():
        pytest.skip("data/forcing_2011.nc is not in the repository")
    folder = tmp_path_factory.mktemp("run")
    shutil.copy(WOCE_SITES, folder)
    shutil.copy(FORCING, folder)
    nb = build_08.build()
    nb.cells.append(new_code_cell(f"print([run.hit_floor for run in ({', '.join(CLASS_RUNS)})])"))
    return execute(nb, folder)


def test_08_runs_from_top_to_bottom(executed):
    for cell in executed.cells:
        for output in cell.get("outputs", []):
            assert output.output_type != "error"
            assert output.get("name") != "stderr", output.text
    figures = [output for cell in executed.cells for output in cell.get("outputs", [])
               if "image/png" in output.get("data", {})]
    assert len(figures) >= 6


def test_08_class_runs_stay_off_the_floor(executed):
    assert printed(executed.cells[-1]).strip() == "[False, False, False, False]"
    assert not any(FLOOR in printed(cell) for cell in executed.cells)


def test_08_without_the_forcing_file(empty):
    # The real files are never moved: this runs in a folder that has only the WOCE profiles.
    shutil.copy(WOCE_SITES, empty)
    nb = execute(build_08.build(), empty, allow_errors=True)
    data = printed(find_cell(nb, "# Find the data"))
    assert UPLOAD in data and "Traceback" not in data
    for cell in nb.cells:
        assert "Traceback" not in printed(cell) and "NameError" not in printed(cell)
    # the deep column does not need the file
    for cell in cells_from(nb, "## 5"):
        assert not [output for output in cell.outputs if output.output_type == "error"]


@pytest.mark.parametrize("salinity", [None, "uniform", "Salty"])
def test_08_free_run_passes_every_knob_on(module, monkeypatch, salinity):
    cells = cells_from(build_08.build(), "## 4")
    places = Places({name: Place(name, 45.0, *[np.zeros(12)] * 6) for name in ("Fresh", "Salty")})
    calls = []

    def run_column(place, forcing, rule, **options):
        calls.append((place, forcing, rule, options))

    vars(module).update(places=places, run_column=run_column, plot_year=lambda runs, place: None,
                        make_forcing=lambda place, **options: (place, options))
    exec(set_knobs(cells[0].source, place="Fresh", wind=2.0, heat=0.5, storms=False,
                   fresh_lid=1.5, salinity=salinity, stir_const=0.4), vars(module))
    fresh = places["Fresh"]
    source = places["Salty"] if salinity == "Salty" else salinity
    assert calls[-1] == (fresh, (fresh, dict(wind=2.0, heat=0.5, storms=False)), "energy",
                         dict(fresh_lid=1.5, salinity=source, stir_const=0.4))
    assert calls[0] == (fresh, (fresh, {}), "energy", {})  # the place as it is, to compare with


@pytest.mark.parametrize("upwelling,mixing", [(1.0, 1e-4), (2.0, 1e-4), (1.0, 2e-4), (4.0, 1e-5)])
def test_08_deep_scale_is_the_ratio(empty, module, upwelling, mixing):
    shutil.copy(WOCE_SITES, empty)
    nb = build_08.build()
    exec(build_08.core_cells(["energy"])[0].source, vars(module))  # nothing else runs before it
    deep, check = cells_from(nb, "## 5")
    exec(set_knobs(deep.source, upwelling=upwelling, mixing=mixing), vars(module))
    exec(check.source, vars(module))
    expected = mixing / (upwelling / 100 / 86400)
    assert module.scale == pytest.approx(expected, rel=1e-3)
    assert module.ratio == pytest.approx(expected)


@pytest.mark.parametrize("upwelling,mixing", [(0.0, 1e-4), (0.1, 1e-3), (5.0, 1e-5)])
def test_08_deep_column_at_the_ends_of_the_knobs(empty, module, capsys, upwelling, mixing):
    shutil.copy(WOCE_SITES, empty)
    exec(build_08.core_cells(["energy"])[0].source, vars(module))
    deep, check = cells_from(build_08.build(), "## 5")
    with np.errstate(all="raise"):
        exec(set_knobs(deep.source, upwelling=upwelling, mixing=mixing), vars(module))
        exec(check.source, vars(module))
    assert "nan" not in capsys.readouterr().out
