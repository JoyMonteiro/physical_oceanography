"""The notebooks built on the one-column ocean: contents, and a run from top to bottom."""

import re
import shutil
import sys
import types
from http.client import IncompleteRead
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import build_08_column_energy_budget as build_08
import column_core
import matplotlib.pyplot as plt
import nbformat
import numpy as np
import pytest
import xarray as xr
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

ROOT = Path(__file__).resolve().parents[1]
WOCE_SITES = ROOT / "data" / "woce_sites.nc"
FORCING = ROOT / "data" / "forcing_2011.nc"
NOTEBOOK_08 = ROOT / "notebooks" / "08_column_energy_budget.ipynb"
PLACES = ["North Atlantic", "North Pacific", "Arabian Sea", "Bay of Bengal", "Southeast Pacific",
          "South of Indian Ocean"]
UPLOAD = "Upload forcing_2011.nc (your teacher will share it), then run this cell again."


def write_forcing(path):
    """A made-up forcing file: the same seasons at every place, turned round in the south."""
    lat = np.array([55.0, 55, 16, 16, -55, -55])
    season = -np.cos(2 * np.pi * np.arange(12) / 12) * np.sign(lat)[:, None]
    dims = ("place", "month")
    xr.Dataset({"heating": (dims, 80 * season), "stress": (dims, 0.08 - 0.04 * season),
                "mld": (dims, 60 - 40 * season)},
               coords={"place": PLACES, "month": np.arange(1, 13), "lat": ("place", lat)},
               ).to_netcdf(path)
    return path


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
        shutil.copy(WOCE_SITES, folder)
        write_forcing(folder / "forcing_2011.nc")
    for folder in folders:
        woce, forcing = find_data()
        assert isinstance(woce, Path) and isinstance(forcing, Path)
        assert woce.resolve() == (folder / "woce_sites.nc").resolve()
        assert forcing.resolve() == (folder / "forcing_2011.nc").resolve()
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
        return Reply(WOCE_SITES.read_bytes())

    monkeypatch.setattr(column_core, "urlopen", urlopen)
    assert find_woce().read_bytes() == WOCE_SITES.read_bytes()
    assert find_woce().read_bytes() == WOCE_SITES.read_bytes()
    address = "raw.githubusercontent.com/JoyMonteiro/physical_oceanography/main/data/woce_sites.nc"
    assert asked == [f"https://{address}"]


@pytest.mark.parametrize("reply", [
    ConnectionError("line dropped"),
    IncompleteRead(b"CDF", 14000),      # the line dropped half-way
    b"<html>Please log in to the network</html>",
])
def test_broken_download_leaves_no_file(empty, monkeypatch, capsys, reply):
    monkeypatch.setattr(column_core, "urlopen", lambda url, **options: Reply(reply))
    with pytest.raises(Stopped):
        find_woce()
    assert "woce_sites.nc" in capsys.readouterr().out
    assert list(empty.iterdir()) == []


def test_missing_forcing_stops_with_a_message(empty, capsys):
    shutil.copy(WOCE_SITES, empty)
    with pytest.raises(Stopped):
        find_data()
    assert capsys.readouterr().out.strip() == UPLOAD


GOOD, CUT_SHORT, OTHER = "good", "cut short", "other"


@pytest.fixture
def colab(empty, monkeypatch, tmp_path):
    """Pretend to be on Colab. Returns a function that says what the student will upload."""
    shutil.copy(WOCE_SITES, empty)
    good = write_forcing(tmp_path / "good.nc").read_bytes()
    contents = {GOOD: good, CUT_SHORT: good[:len(good) // 2], OTHER: WOCE_SITES.read_bytes()}
    boxes = []

    def choose(uploads, meanwhile=lambda: None):
        def upload():  # like Colab's: saves the files in the working folder, under free names
            boxes.append(uploads)
            meanwhile()  # what else happens while the box is open
            for name, kind in uploads.items():
                saved = Path(name)
                if saved.exists():
                    saved = saved.with_stem(saved.stem + " (1)")
                saved.write_bytes(contents[kind])
            return {name: contents[kind] for name, kind in uploads.items()}

        module = types.ModuleType("google.colab")
        module.files = types.SimpleNamespace(upload=upload)
        monkeypatch.setitem(sys.modules, "google", types.ModuleType("google"))
        monkeypatch.setitem(sys.modules, "google.colab", module)

    choose.boxes = boxes
    choose.good = good
    return choose


@pytest.mark.parametrize("name", ["forcing_2011.nc", "forcing_2011 (1).nc", "data from sir.nc"])
def test_good_upload_is_kept(colab, empty, name):
    colab({name: GOOD})
    assert find_data()[1].read_bytes() == colab.good
    assert sorted(path.name for path in empty.iterdir()) == ["forcing_2011.nc", "woce_sites.nc"]
    find_data()
    assert len(colab.boxes) == 1  # the second time the file is there


@pytest.mark.parametrize("uploads", [
    {"forcing_2011.nc": CUT_SHORT}, {"forcing_2011 (1).nc": CUT_SHORT},
    {"forcing_2011.nc": OTHER}, {"woce_sites.nc": OTHER}, {},
])
def test_bad_upload_is_not_kept(colab, empty, capsys, uploads):
    colab(uploads)
    with pytest.raises(Stopped):
        find_data()
    out = capsys.readouterr().out
    assert UPLOAD in out
    assert all(name in out for name in uploads)
    assert [path.name for path in empty.iterdir()] == ["woce_sites.nc"]
    colab({"forcing_2011.nc": GOOD})
    assert find_data()[1].read_bytes() == colab.good  # the box came back


@pytest.mark.parametrize("name", ["forcing_2011.nc", "data from sir.nc"])
@pytest.mark.parametrize("upload", [GOOD, CUT_SHORT])
@pytest.mark.parametrize("there", [GOOD, CUT_SHORT, "link"])
def test_a_file_that_appears_while_the_box_is_open_is_left_alone(colab, empty, name, upload, there):
    appeared = empty / name

    def meanwhile():
        if there == "link":
            appeared.symlink_to("gone.nc")
        else:  # the same bytes as the upload, or other ones
            appeared.write_bytes(colab.good if there == GOOD else colab.good[:len(colab.good) // 2])

    colab({name: upload}, meanwhile)
    if upload == GOOD:
        path = find_data()[1]
        assert path.name != name and path.read_bytes() == colab.good
    else:
        with pytest.raises(Stopped):
            find_data()
    if there == "link":
        assert appeared.is_symlink() and not (empty / "gone.nc").exists()
    else:
        assert appeared.read_bytes().startswith(colab.good[:len(colab.good) // 2])
        assert (appeared.read_bytes() == colab.good) == (there == GOOD)
    kept = {"woce_sites.nc", name} | ({path.name} if upload == GOOD else set())
    assert {path.name for path in empty.iterdir()} == kept  # and nothing temporary stays
    assert Path.cwd() == empty


@pytest.mark.parametrize("name,said", [("forcing_2011.nc", "gone.nc"), ("woce_sites.nc", "woce_sites.nc")])
def test_a_link_to_a_file_that_is_gone_is_named_and_left_alone(colab, empty, monkeypatch, capsys, name, said):
    monkeypatch.setattr(column_core, "urlopen", lambda url, **options: Reply(b"<html>"))
    colab({"forcing_2011.nc": GOOD})
    write_forcing(empty / "forcing_2011.nc")
    (empty / name).unlink()
    (empty / name).symlink_to("gone.nc")
    with pytest.raises(Stopped):
        find_data()
    assert str(empty / said) in capsys.readouterr().out
    assert (empty / name).is_symlink() and not (empty / "gone.nc").exists()
    assert colab.boxes == []


@pytest.mark.parametrize("unreadable", ["woce_sites.nc", "forcing_2011.nc"])
def test_a_missing_library_is_not_called_a_damaged_file(empty, monkeypatch, unreadable):
    shutil.copy(WOCE_SITES, empty)
    write_forcing(empty / "forcing_2011.nc")
    open_dataset = xr.open_dataset

    def without_library(path):
        if Path(path).name == unreadable:
            raise ImportError("no library can read this format")
        return open_dataset(path)

    monkeypatch.setattr(column_core.xr, "open_dataset", without_library)
    with pytest.raises(ImportError, match="no library"):
        find_data()


@pytest.mark.parametrize("folder", ["data", "../data", "."])
@pytest.mark.parametrize("name", ["forcing_2011.nc", "woce_sites.nc"])
def test_unreadable_file_on_disk_is_named_and_left_alone(colab, empty, capsys, folder, name):
    colab({"forcing_2011.nc": GOOD})
    (empty / "woce_sites.nc").unlink()
    (empty / folder).mkdir(exist_ok=True)
    write_forcing(empty / folder / "forcing_2011.nc")
    shutil.copy(WOCE_SITES, empty / folder)
    bad = empty / folder / name
    bad.write_bytes(b"not a data file")
    with pytest.raises(Stopped):
        find_data()
    assert str(bad.resolve()) in capsys.readouterr().out
    assert bad.read_bytes() == b"not a data file"
    assert colab.boxes == []


def test_a_good_file_is_found_behind_a_bad_one(empty):
    (empty / "data").mkdir()
    shutil.copy(WOCE_SITES, empty)
    (empty / "data" / "forcing_2011.nc").write_bytes(b"not a data file")
    write_forcing(empty / "forcing_2011 (1).nc")
    assert find_data()[1].name == "forcing_2011 (1).nc"


# ----------------------------------------------------------------- cells run out of order


def run_cells(module, *parts):
    """Run the code cells of notebook 08 that contain each of ``parts``, in this order."""
    nb = build_08.build()
    for part in parts:
        exec(find_cell(nb, part).source, vars(module))


MODEL, DATA, RULE = "#@title The model", "# Find the data", "def stir("
FREE, DEEP, CHECK = "stir_const = 0.2 ", "upwelling = 1.0", "# Check your formula"


@pytest.fixture
def folder(empty):
    """A working folder with the WOCE profiles and a made-up forcing file."""
    shutil.copy(WOCE_SITES, empty)
    write_forcing(empty / "forcing_2011.nc")
    return empty


def shorten(module):
    """Runs of a few days, for tests that do not look at the depths."""
    make, module.plot_year = module.make_forcing, lambda runs, place: None
    module.make_forcing = lambda place, **options: make(place, **{**options, "years": 0.02})


def stops_with(module, part, capsys):
    """What a student reads when the cell that contains ``part`` stops gently."""
    capsys.readouterr()
    with pytest.raises(module.Stopped):
        run_cells(module, part)
    return capsys.readouterr().out


def test_run_without_the_rule_cell(folder, module, capsys):
    run_cells(module, MODEL, DATA)
    shorten(module)
    message = stops_with(module, "runs[1] =", capsys)
    named = re.search(r'Run the cell that starts with "(.+)" first', message)[1]
    assert find_cell(build_08.build(), "def stir(").source.startswith(named + "\n")


def test_model_cell_can_be_run_again(folder, module):
    run_cells(module, MODEL, DATA, RULE, MODEL)
    shorten(module)
    module.run_column(module.places["North Atlantic"],
                      module.make_forcing(module.places["North Atlantic"]), "energy",
                      salinity=module.places["North Pacific"])
    run_cells(module, "runs[1] =", MODEL)
    shorten(module)
    run_cells(module, "runs[2] =")


@pytest.mark.parametrize("cell,needs", [("runs[2] =", 1), ("runs[3] =", 1), ("runs[4] =", 1)])
def test_skipped_run(folder, module, capsys, cell, needs):
    run_cells(module, MODEL, DATA, RULE)
    shorten(module)
    assert f'Run the cell of "Run {needs}" first.' in stops_with(module, cell, capsys)


def test_skipped_data_cell(module, capsys):
    run_cells(module, MODEL, RULE)
    for cell in ("each column is given", "runs[1] =", "runs[2] =", "runs[3] =", "runs[4] =", FREE):
        assert "Find the data" in stops_with(module, cell, capsys)


def test_check_cell_before_the_deep_column(module, capsys):
    run_cells(module, MODEL, CHECK)
    assert "Run the cell with the two knobs first." in capsys.readouterr().out


def test_asking_for_a_place_before_the_data_are_found(capsys):
    with pytest.raises(Stopped):
        Places()["North Atlantic"]
    assert "Find the data" in capsys.readouterr().out
    find_cell(build_08.build(), DATA)  # the message names a cell that is there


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


def test_plot_year_says_which_run_reached_the_bottom(monkeypatch, capsys):
    monkeypatch.setattr(plt, "show", lambda: None)
    place = Place("Test", 45.0, np.array([0.0, 1000]), np.array([15.0, 5]), np.array([35.0, 35]),
                  np.zeros(12), np.full(12, 0.1), np.full(12, 50.0))
    fine = column_core.run_column(place, make_forcing(place, years=1, dt=21600.0), "energy")
    deep = column_core.run_column(place, make_forcing(place, years=1, dt=21600.0), "energy",
                                  stir_const=100.0)
    assert deep.hit_floor and not fine.hit_floor
    capsys.readouterr()
    plot_year({"fine": fine, "deep": deep}, place)
    marked = [line for line in capsys.readouterr().out.splitlines() if "reached the bottom" in line]
    assert len(marked) == 1 and marked[0].strip().startswith("deep")
    legend = [text.get_text() for text in plt.gcf().axes[0].get_legend().get_texts()]
    assert legend[0] == "fine" and "reached the bottom" in legend[1]
    plt.close("all")


# ----------------------------------------------------------------- notebook 08, run


@pytest.fixture(scope="module")
def executed(tmp_path_factory):
    """The whole notebook, run on a made-up forcing file."""
    folder = tmp_path_factory.mktemp("run")
    shutil.copy(WOCE_SITES, folder)
    write_forcing(folder / "forcing_2011.nc")
    return execute(build_08.build(), folder)


def test_08_runs_from_top_to_bottom(executed):
    for cell in executed.cells:
        for output in cell.get("outputs", []):
            assert output.output_type != "error"
            assert output.get("name") != "stderr", output.text
    figures = [output for cell in executed.cells for output in cell.get("outputs", [])
               if "image/png" in output.get("data", {})]
    assert len(figures) == 7


@pytest.fixture(scope="module")
def class_runs():
    """Runs 1 to 4 as the notebook makes them, with the real forcing."""
    if not FORCING.exists():
        pytest.skip("data/forcing_2011.nc is not in the repository")
    with pytest.MonkeyPatch.context() as patch:
        module = types.ModuleType("class_cells")
        patch.setitem(sys.modules, "class_cells", module)
        run_cells(module, MODEL, RULE)
        module.places = module.load_places(WOCE_SITES, FORCING)
        module.plot_year = lambda runs, place: None
        run_cells(module, "runs[1] =", "runs[2] =", "runs[3] =", "runs[4] =")
        return module.runs


def test_08_class_runs_stay_off_the_floor(class_runs):
    assert [class_runs[number].hit_floor for number in (1, 2, 3, 4)] == [False] * 4


def test_08_salt_matters_more_than_weather(class_runs):
    _, pacific, weather, no_salt_layers = (class_runs[n].monthly_mld.max() for n in (1, 2, 3, 4))
    assert abs(no_salt_layers - pacific) > abs(weather - pacific)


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


@pytest.mark.parametrize("upwelling,mixing", [(0.0, 1e-4), (1.0, 1e-3), (0.1, 1e-3), (5.0, 1e-5)])
def test_08_deep_column_at_the_ends_of_the_knobs(empty, module, capsys, upwelling, mixing):
    shutil.copy(WOCE_SITES, empty)
    exec(build_08.core_cells(["energy"])[0].source, vars(module))
    deep, check = cells_from(build_08.build(), "## 5")
    with np.errstate(all="raise"):
        exec(set_knobs(deep.source, upwelling=upwelling, mixing=mixing), vars(module))
        exec(check.source, vars(module))
    out = capsys.readouterr().out
    assert "nan" not in out and "inf" not in out
    too_long = "does not fit inside this 3000 m column"
    assert (too_long in out) == (upwelling > 0 and mixing / (upwelling / 100 / 86400) > 3000)
