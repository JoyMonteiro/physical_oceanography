"""The notebooks built on the one-column ocean: contents, and a run from top to bottom."""

import inspect
import re
import shutil
import subprocess
import sys
import types
from http.client import IncompleteRead
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import build_08_column_energy_budget as build_08
import build_09_column_pwp as build_09
import check_columns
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
REFERENCE = ROOT / "data" / "reference_2011.json"
NOTEBOOKS = {
    build_08: ROOT / "notebooks" / "08_column_energy_budget.ipynb",
    build_09: ROOT / "notebooks" / "09_column_pwp.ipynb",
}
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
               ).to_netcdf(path, format="NETCDF3_64BIT")  # like the real one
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


@pytest.mark.parametrize("build,path", NOTEBOOKS.items(), ids=("08", "09"))
def test_committed_notebook_is_the_built_one(build, path):
    built = nbformat.writes(build.build())
    assert path.read_text() == built + "\n" * (not built.endswith("\n"))


@pytest.mark.parametrize("path", NOTEBOOKS.values(), ids=("08", "09"))
def test_committed_notebook_has_no_outputs(path):
    nb = nbformat.read(path, as_version=4)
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


@pytest.mark.parametrize("name", ["forcing_2011.nc", "woce_sites.nc"])
def test_a_link_to_a_file_that_is_gone_is_named_and_left_alone(colab, empty, monkeypatch, capsys, name):
    monkeypatch.setattr(column_core, "urlopen", lambda url, **options: Reply(b"<html>"))
    colab({"forcing_2011.nc": GOOD})
    write_forcing(empty / "forcing_2011.nc")
    (empty / name).unlink()
    (empty / name).symlink_to("gone.nc")
    with pytest.raises(Stopped):
        find_data()
    assert f"{empty / name} (a link to a file that is gone)" in capsys.readouterr().out
    assert (empty / name).is_symlink() and not (empty / "gone.nc").exists()
    assert colab.boxes == []


def find_without(blocked, folder, before=""):
    """Run find_data() in ``folder`` in a new Python that has none of the ``blocked`` libraries."""
    script = f"""
import sys
sys.path.insert(0, {str(ROOT / "notebooks")!r})
for name in {blocked!r}:
    sys.modules[name] = None  # Python then behaves as if it were not installed
import column_core
{before}
column_core.find_data()
print("found")
"""
    return subprocess.run([sys.executable, "-c", script], cwd=folder, capture_output=True, text=True)


READERS = ["netCDF4", "h5netcdf", "scipy"]  # what xarray can read these files with


def test_a_missing_library_is_not_called_a_damaged_file(empty):
    shutil.copy(WOCE_SITES, empty)
    write_forcing(empty / "forcing_2011.nc")
    done = find_without(READERS, empty)
    assert done.returncode != 0
    assert "no library" in done.stdout and "pip install netCDF4" in done.stdout
    assert not re.search("damaged|[Dd]elete", done.stdout)
    assert "found" in find_without([], empty).stdout
    assert "found" in find_without(["netCDF4", "h5netcdf"], empty).stdout  # scipy is enough


def test_a_missing_library_is_not_called_a_bad_download(empty):
    before = f"""
import io
content = open({str(WOCE_SITES)!r}, "rb").read()
column_core.urlopen = lambda url, **options: io.BytesIO(content)
"""
    done = find_without(READERS, empty, before)
    assert "no library" in done.stdout and "internet" not in done.stdout
    assert list(empty.iterdir()) == []


def test_a_broken_library_shows_its_own_error(empty):
    shutil.copy(WOCE_SITES, empty)  # scipy is there, but the part that reads the file is not
    done = find_without(["netCDF4", "h5netcdf", "scipy.io"], empty)
    assert "import of scipy.io halted" in done.stderr and "damaged" not in done.stdout


@pytest.mark.parametrize("there", ["a file", "link"])
@pytest.mark.parametrize("reply", [WOCE_SITES.read_bytes(), b"<html>Please log in</html>"],
                         ids=["good", "bad"])
def test_what_appears_during_the_download_is_left_alone(empty, monkeypatch, there, reply):
    appeared = empty / "woce_sites.nc"

    def urlopen(url, **options):
        if there == "link":
            appeared.symlink_to("gone.nc")
        else:
            appeared.write_bytes(b"somebody's work")
        return Reply(reply)

    monkeypatch.setattr(column_core, "urlopen", urlopen)
    if reply == WOCE_SITES.read_bytes():
        path = find_woce()
        assert path.read_bytes() == reply and path.name != appeared.name
        assert find_woce() == path  # found again, without a second download
    else:
        with pytest.raises(Stopped):
            find_woce()
        assert list(empty.iterdir()) == [appeared]
    if there == "link":
        assert appeared.is_symlink() and not (empty / "gone.nc").exists()
    else:
        assert appeared.read_bytes() == b"somebody's work"


@pytest.mark.parametrize("reply", [WOCE_SITES.read_bytes(), b"<html>Please log in</html>"],
                         ids=["good", "bad"])
def test_the_deep_column_leaves_a_link_alone(module, empty, capsys, reply):
    (empty / "woce_sites.nc").symlink_to("gone.nc")
    run_cells(module, MODEL)
    module.urlopen = lambda url, **options: Reply(reply)
    message = stops_with(module, DEEP, capsys)
    assert str(empty / "woce_sites.nc") in message and "a link to a file that is gone" in message
    assert (empty / "woce_sites.nc").is_symlink() and not (empty / "gone.nc").exists()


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


def run_cells(module, *parts, build=build_08):
    """Run the code cells of a notebook that contain each of ``parts``, in this order."""
    nb = build.build()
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


def stops_with(module, part, capsys, build=build_08):
    """What a student reads when the cell that contains ``part`` stops gently."""
    capsys.readouterr()
    with pytest.raises(module.Stopped):
        run_cells(module, part, build=build)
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


def test_plot_year_keeps_the_look_of_a_name(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)
    monkeypatch.setattr(column_core, "LOOKS", {"second": 1})
    place = Place("Test", 45.0, np.array([0.0, 1000]), np.array([15.0, 5]), np.array([35.0, 35]),
                  np.zeros(12), np.full(12, 0.1), np.full(12, 50.0))
    run = column_core.run_column(place, make_forcing(place, years=1, dt=86400.0), "energy")

    def looks(*names):
        plot_year(dict.fromkeys(names, run), place)
        lines = {line.get_label(): line for line in plt.gcf().axes[0].lines}
        plt.close("all")
        return [(lines[name].get_color(), lines[name].get_marker()) for name in names]

    _, second = looks("first", "second")
    assert looks("second") == [second]
    assert looks("second", "other", "one more")[0] == second
    assert second not in looks("other", "one more", "and one", "and two", "and three")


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


def test_08_class_runs_keep_to_the_limits(class_runs):
    """The limits are not public either: they tell what the runs give."""
    if not REFERENCE.exists():
        pytest.skip("data/reference_2011.json is not in the repository")
    limits = check_columns.read_limits(REFERENCE)
    pacific, weather, salt = (class_runs[n].monthly_mld.max() for n in (2, 3, 4))
    assert check_columns.class7_pass(
        {"as is": pacific, "uniform salinity": salt, "Atlantic heating and wind": weather}, limits)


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
        return types.SimpleNamespace(T=np.array([10.0]))

    exec(find_cell(build_08.build(), MODEL).source, vars(module))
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


# ----------------------------------------------------------------- notebook 09

PWP, SPREAD = "def shear_mix(", "#@title What each place is given"
RUN_1, KNOBS, RUN_2, RUN_3, RUN_4 = "runs[1] =", "fresh_lid = 0.0", "runs[2] =", "runs[3] =", "runs[4] ="
MODELS = {"energy": "Energy budget", "pwp": "PWP"}


def cells_09(module, *parts):
    run_cells(module, *parts, build=build_09)


def shorten_09(module):
    shorten(module)
    module.plot_storms = lambda stormy, calm, places: None


def test_09_reads_as_it_should():
    cells = build_09.build().cells
    prose = "\n".join(cell.source for cell in cells if cell.cell_type == "markdown")
    for cell in cells:
        for word in ("best model", "correct model", "winner"):
            assert word not in " ".join(cell.source.lower().split())
    assert "stir_const" not in find_cell(build_09.build(), KNOBS).source
    # the minutes for the class add up to those announced
    plan = re.search(r"about (\d+) minutes.*?\*\*At home", prose, re.DOTALL)
    assert sum(map(int, re.findall(r"(?<= )(\d+) (?:to|for)\b", plan[0]))) == int(plan[1]) == 20
    # every run comes after a place to write a prediction, and is followed by questions
    for run in (RUN_1, KNOBS, RUN_2, RUN_3, RUN_4):
        i = next(i for i, cell in enumerate(cells) if cell.cell_type == "code" and run in cell.source)
        assert "Your prediction" in cells[i - 1].source and "?" in cells[i + 1].source
    # the table to judge by: one row for each model, and nothing filled in
    table = [line for line in prose.splitlines() if line.startswith("|")]
    judged = [line for line in table if re.match(r"\| (Energy budget|PWP) \|", line)]
    assert len(judged) == 2
    for row in judged:
        assert [cell.strip() for cell in row.strip("|").split("|")][1:] == [""] * 4


def test_09_shows_both_rules():
    nb = build_09.build()
    code = [cell for cell in nb.cells if cell.cell_type == "code"]
    for rule in (RULE, PWP):
        cell = find_cell(nb, rule)
        assert "cellView" not in cell.metadata
        assert code.index(cell) < code.index(find_cell(nb, RUN_1))


@pytest.fixture(scope="module")
def executed_09(tmp_path_factory):
    """The whole notebook, run on a made-up forcing file."""
    folder = tmp_path_factory.mktemp("run")
    shutil.copy(WOCE_SITES, folder)
    write_forcing(folder / "forcing_2011.nc")
    return execute(build_09.build(), folder)


def test_09_runs_from_top_to_bottom(executed_09):
    for cell in executed_09.cells:
        for output in cell.get("outputs", []):
            assert output.output_type != "error"
            assert output.get("name") != "stderr", output.text
    figures = [output for cell in executed_09.cells for output in cell.get("outputs", [])
               if "image/png" in output.get("data", {})]
    assert len(figures) == 6
    # the gap between the models follows from the depths printed above it
    for run in (RUN_2, RUN_3):
        rows = table_rows(printed(find_cell(executed_09, run)))
        energy, pwp = rows["Energy budget (m)"], rows["PWP (m)"]
        assert len(energy) == 12 and (energy != pwp).any()
        np.testing.assert_allclose(rows["gap (m)"], np.abs(energy - pwp), atol=1.01)
        share = 200 * np.abs(energy - pwp) / (energy + pwp)
        np.testing.assert_allclose(rows["gap (%)"], share, atol=101 / np.minimum(energy, pwp).min() + 0.51)


def table_rows(text):
    """The rows of twelve whole numbers in what a cell prints, by their label."""
    rows = re.findall(r"(?m)^ *(\S.*?)((?: +[+-]?\d+){12})$", text)
    assert len({label for label, _ in rows}) == len(rows)
    return {label: np.array(numbers.split(), int) for label, numbers in rows}


def test_09_gap_between_the_models(module, capsys):
    exec(find_cell(build_09.build(), MODEL).source, vars(module))
    one, two = np.array([100.0, 300, 20] + [50] * 9), np.array([110.0, 260, 20] + [12.5] * 9)
    module.show_gap({"Energy budget": types.SimpleNamespace(monthly_mld=one),
                     "PWP": types.SimpleNamespace(monthly_mld=two)})
    out = capsys.readouterr().out
    rows = table_rows(out)
    assert re.search(" +".join(name[:3] for name in column_core.MONTHS), out)
    np.testing.assert_array_equal(rows["Energy budget (m)"], one)
    np.testing.assert_array_equal(rows["gap (m)"], [10, 40, 0] + [38] * 9)
    np.testing.assert_array_equal(rows["gap (%)"], [10, 14, 0] + [120] * 9)


def test_09_without_the_forcing_file(empty):
    shutil.copy(WOCE_SITES, empty)
    nb = execute(build_09.build(), empty, allow_errors=True)
    assert UPLOAD in printed(find_cell(nb, DATA))
    for cell in nb.cells:
        assert "Traceback" not in printed(cell) and "NameError" not in printed(cell)


def test_09_both_models_get_the_same_weather(folder, module):
    cells_09(module, MODEL, DATA, RULE, PWP)
    shorten_09(module)
    made, runs, felt = [], [], []
    make, run_column = module.make_forcing, module.run_column

    def watched_make(place, **options):
        made.append((place.name, options, make(place, **options)))
        return made[-1][2]

    def watched_run(place, forcing, rule, **options):
        assert options == {}
        runs.append((place.name, forcing, rule))
        felt.append([])
        return run_column(place, forcing, rule)

    def watch(step):
        def watched(T, S, state, dz, dt, stress, *others):
            felt[-1].append((dt, stress))
            step(T, S, state, dz, dt, stress, *others)
        return watched

    module.make_forcing, module.run_column = watched_make, watched_run
    for rule in MODELS:
        module.RULES[rule] = watch(module.RULES[rule])
    cells_09(module, RUN_2, RUN_3, RUN_4)

    assert [(name, options) for name, options, _ in made] == [
        ("North Atlantic", {}), ("Arabian Sea", {}),
        ("North Atlantic", {"storms": False}), ("Arabian Sea", {"storms": False})]
    assert len(runs) == 8
    for (place, _, forcing), pair, seen in zip(
            made, zip(runs[::2], runs[1::2]), zip(felt[::2], felt[1::2])):
        assert [(name, rule) for name, _, rule in pair] == [(place, "energy"), (place, "pwp")]
        assert all(used is forcing for _, used, _ in pair)
        assert seen[0] == seen[1] == [(forcing.dt, stress) for stress in forcing.stress]


def test_09_results_carry_the_right_names(folder, module):
    cells_09(module, MODEL, DATA, RULE, PWP)
    shorten_09(module)
    module.make_forcing = lambda place, storms=True: storms
    module.run_column = lambda place, forcing, rule, **options: (place.name, forcing, rule)
    shown = []
    module.plot_year = lambda runs, place: shown.append((runs, place.name))
    module.plot_storms = lambda stormy, calm, places: shown.append((stormy, calm))
    module.show_gap = lambda runs: shown.append(runs)
    cells_09(module, RUN_2, RUN_3, RUN_4)
    names = ("North Atlantic", "Arabian Sea")
    stormy, calm = ({name: {MODELS[rule]: (name, storms, rule) for rule in MODELS} for name in names}
                    for storms in (True, False))
    assert shown == [part for name in names for part in ((stormy[name], name), stormy[name])
                     ] + [(stormy, calm)]
    assert module.runs[4] == calm


def test_09_comparison_needs_only_the_setup_and_the_rules(folder, module):
    cells_09(module, MODEL, DATA, RULE, PWP)
    shorten_09(module)
    for cell in cells_from(build_09.build(), "## 4"):
        exec(cell.source, vars(module))
    plt.close("all")


@pytest.mark.parametrize("skipped", [RULE, PWP])
@pytest.mark.parametrize("cell", [RUN_1, KNOBS, RUN_2])
def test_09_skipped_rule(folder, module, capsys, skipped, cell):
    cells_09(module, MODEL, DATA, *{RULE, PWP} - {skipped})
    shorten_09(module)
    message = stops_with(module, cell, capsys, build_09)
    named = re.search(r'Run the cell that starts with "(.+)" first', message)[1]
    assert find_cell(build_09.build(), skipped).source.startswith(named + "\n")


def test_09_skipped_data_cell(module, capsys):
    cells_09(module, MODEL, RULE, PWP)
    for cell in (RUN_1, KNOBS, SPREAD, RUN_2, RUN_3):
        assert 'Run the cell "Find the data" first.' in stops_with(module, cell, capsys, build_09)


def test_09_skipped_run(folder, module, capsys):
    cells_09(module, MODEL, DATA, RULE, PWP)
    shorten_09(module)
    assert 'Run the cell of "Run 2" first.' in stops_with(module, RUN_4, capsys, build_09)
    cells_09(module, RUN_2)
    assert 'Run the cell of "Run 3" first.' in stops_with(module, RUN_4, capsys, build_09)
    headings = "\n".join(cell.source for cell in build_09.build().cells)
    for number in (1, 2, 3, 4):
        assert f"### Run {number}. " in headings  # the messages name headings that are there


def test_09_cells_can_be_run_again(folder, module):
    cells_09(module, MODEL, DATA, RULE, PWP, MODEL)
    shorten_09(module)
    cells_09(module, RUN_1, RUN_2, RUN_2, RUN_3, MODEL, RULE, PWP, DATA)
    shorten_09(module)
    cells_09(module, KNOBS, RUN_4)


def test_09_knobs_reach_the_model(module):
    places = Places({name: Place(name, 45.0, *[np.zeros(12)] * 6) for name in ("Fresh", "Salty")})
    calls, shown = [], []

    def run_column(place, forcing, rule, **options):
        calls.append((place, forcing, rule, options))
        return types.SimpleNamespace(T=np.array([10.0]))

    exec(find_cell(build_09.build(), MODEL).source, vars(module))
    vars(module).update(places=places, run_column=run_column,
                        plot_year=lambda runs, place: shown.append((list(runs), place)),
                        make_forcing=lambda place, **options: (place, options))
    source = find_cell(build_09.build(), KNOBS).source
    fresh, salty = places["Fresh"], places["Salty"]
    for name, passed in ((None, None), ("uniform", "uniform"), ("Salty", salty)):
        exec(set_knobs(source, place="Fresh", wind=2.0, heat=0.5, storms=False, fresh_lid=1.5,
                       salinity=name), vars(module))
        assert calls[-2] == (fresh, (fresh, {}), "pwp", {})  # the place as it is, to compare with
        assert calls[-1] == (fresh, (fresh, dict(wind=2.0, heat=0.5, storms=False)), "pwp",
                             dict(fresh_lid=1.5, salinity=passed))
        assert shown[-1] == (["PWP", "PWP with your knobs"], fresh)


OWN_RUN = {build_08: FREE, build_09: KNOBS}  # the cell with the knobs for the student's own run


def knob_ends(build):
    """What the comments beside the knobs allow: both ends of each range, and every name."""
    source = find_cell(build.build(), OWN_RUN[build]).source
    ends = [(name, float(end)) for name, *pair in
            re.findall(r"(?m)^(\w+) = .*\((\S+) to (\S+)\)$", source) for end in pair]
    assert len(ends) == {build_08: 8, build_09: 6}[build]
    listed = re.findall(r'"([A-Z][\w ]+)"', source.split("# ---- end of knobs")[0])
    assert set(listed) == set(PLACES)
    return [*ends, ("storms", True), ("storms", False), ("salinity", None), ("salinity", "uniform"),
            *((knob, name) for knob in ("place", "salinity") for name in PLACES)]


@pytest.mark.parametrize("build", OWN_RUN, ids=("08", "09"))
def test_wind_and_heat_stop_at_twice_their_own_value(build):
    ends = knob_ends(build)
    for knob in ("wind", "heat"):
        assert [value for name, value in ends if name == knob] == [0, 2]


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("build", OWN_RUN, ids=("08", "09"))
def test_ends_of_the_knobs(folder, module, capsys, build):
    run_cells(module, MODEL, DATA, RULE, *[PWP] * (build is build_09), build=build)
    shorten(module)
    shown = []
    module.plot_year = lambda runs, place: shown.append(runs)
    source = find_cell(build.build(), OWN_RUN[build]).source
    for name, value in knob_ends(build):
        exec(set_knobs(source, **{name: value}), vars(module))
        for run in shown[-1].values():
            assert np.isfinite(run.T).all() and np.isfinite(run.mld).all()
    assert len(shown) == len(knob_ends(build))
    assert "nan" not in capsys.readouterr().out


@pytest.mark.slow
@pytest.mark.skipif(not FORCING.exists(), reason="data/forcing_2011.nc is not in the repository")
@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("name", PLACES)
@pytest.mark.parametrize("build,rule", [(build_08, "energy"), (build_09, "pwp")], ids=("08", "09"))
def test_corners_of_the_knobs_with_the_real_forcing(module, capsys, build, rule, name):
    # In full length: every place, with the wind, the heating and the lid at their ends together.
    run_cells(module, MODEL, RULE, *[PWP] * (build is build_09), build=build)
    here = module.load_places(WOCE_SITES, FORCING)[name]
    ends = {knob: [value for other, value in knob_ends(build) if other == knob]
            for knob in ("wind", "heat", "fresh_lid")}
    for wind in ends["wind"]:
        for heat in ends["heat"]:
            for lid in ends["fresh_lid"]:
                forcing = module.make_forcing(here, wind=wind, heat=heat)
                run = module.run_column(here, forcing, rule, fresh_lid=lid)
                assert np.isfinite(run.T).all() and np.isfinite(run.S).all()
                assert np.isfinite(run.monthly_mld).all()
                module.plot_year({"with your knobs": run}, here)
                module.check_water(run)
                plt.close("all")
    out = capsys.readouterr().out
    assert "nan" not in out and "inf" not in out


@pytest.mark.parametrize("build", OWN_RUN, ids=("08", "09"))
@pytest.mark.parametrize("coldest,warmest,says", [
    (-1.9, 34.9, []), (-2.1, 20.0, ["-2.1 °C"]), (5.0, 51.3, ["51.3 °C"]),
    (-4.2, 51.3, ["-4.2 °C", "51.3 °C"]),
])
def test_water_that_no_sea_has(module, capsys, build, coldest, warmest, says):
    exec(find_cell(build.build(), MODEL).source, vars(module))
    module.check_water(types.SimpleNamespace(T=np.array([[coldest, 10.0, warmest]])))
    out = capsys.readouterr().out
    assert re.findall(r"as \w+ as (\S+ °C)", out) == says
    assert ("Do not trust this run." in out) == bool(says)


@pytest.mark.parametrize("build", OWN_RUN, ids=("08", "09"))
def test_the_check_of_the_water_is_the_shared_one(build):
    source = find_cell(build.build(), MODEL).source  # one copy, from column_core.py
    assert source.count(inspect.getsource(column_core.check_water)) == 1
    assert source.count("def check_water(") == 1


@pytest.mark.parametrize("build", OWN_RUN, ids=("08", "09"))
@pytest.mark.parametrize("as_it_is,yours,warns", [(10.0, 41.0, True), (10.0, -3.0, True), (41.0, 10.0, False)])
def test_the_students_own_run_is_checked(folder, module, capsys, build, as_it_is, yours, warns):
    run_cells(module, MODEL, DATA, build=build)
    water = iter((as_it_is, yours))
    module.run_column = lambda *args, **options: types.SimpleNamespace(T=np.array([next(water)]))
    module.plot_year = lambda runs, place: None
    capsys.readouterr()
    run_cells(module, OWN_RUN[build], build=build)
    assert ("Do not trust this run." in capsys.readouterr().out) == warns


def test_09_models_keep_their_look(folder, module):
    cells_09(module, MODEL, DATA, RULE, PWP)
    make = module.make_forcing
    module.make_forcing = lambda place, **options: make(place, dt=86400.0, **options)
    looks = {}
    for cell in (RUN_1, KNOBS, RUN_2, RUN_3, RUN_4):
        cells_09(module, cell)
        for ax in plt.gcf().axes:
            for line in ax.lines:
                name = line.get_label()
                if name.startswith("_") or "maps" in name:
                    continue
                model = "PWP" if "PWP" in name + ax.get_title() else "Energy budget"
                if name.startswith("no storms"):
                    assert line.get_linestyle() == "-" and line.get_linewidth() < 2
                    continue
                kind = "yours" if "your knobs" in name else "a model"
                looks.setdefault((model, kind), set()).add(
                    (line.get_color(), line.get_linestyle(), line.get_marker()))
        plt.close("all")
    assert set(looks) == {("PWP", "a model"), ("PWP", "yours"), ("Energy budget", "a model")}
    assert all(len(look) == 1 for look in looks.values())
    for part in zip(*(next(iter(look)) for look in looks.values())):
        assert len(set(part)) == 3  # colour, line and marker: each tells them apart


def test_09_storm_figure(folder, module, capsys):
    cells_09(module, MODEL, DATA, RULE, PWP)
    depth = iter(range(8))

    def made_up():
        k = next(depth)
        return types.SimpleNamespace(monthly_mld=np.arange(12.0) + 100 * (k + 1), hit_floor=k == 5)

    stormy, calm = ({name: {model: made_up() for model in MODELS.values()}
                     for name in ("North Atlantic", "Arabian Sea")} for _ in range(2))
    module.plot_storms(stormy, calm, module.places)
    axes = plt.gcf().axes
    assert [ax.get_title() for ax in axes] == [
        f"{name}: {model}" for name in stormy for model in MODELS.values()]
    lines = [{line.get_label(): line.get_ydata()[0] for line in ax.lines} for ax in axes]
    assert [tuple(panel.values())[:2] for panel in lines] == [(100, 500), (200, 600), (300, 700), (400, 800)]
    assert all(ax.get_ylim()[0] > ax.get_ylim()[1] == 0 for ax in axes)
    assert axes[0].get_ylim() == axes[1].get_ylim() and axes[2].get_ylim() == axes[3].get_ylim()
    out = capsys.readouterr().out
    # one row for each place, in the order of the table that students fill in
    table = {name: re.search(rf"(?m)^{name} +(\d.*)$", out)[1].split("  ") for name in stormy}
    values = {name: [cell.strip() for cell in row if cell.strip()] for name, row in table.items()}
    assert [cell[4:] for cell in values["North Atlantic"][1:]] == ["Dec", "Dec", "Dec", "Dec*"]
    assert [cell[:3] for cell in values["North Atlantic"][1:]] == ["111", "211", "511", "611"]
    assert [cell[:3] for cell in values["Arabian Sea"][1:]] == ["311", "411", "711", "811"]
    assert values["Arabian Sea"][0] == "100 Jan"  # the made-up map
    assert out.count("reached the bottom") == 1
    changes = table_rows(out)
    assert len(changes) == 4 and all((change == 400).all() for change in changes.values())


def test_09_the_place_is_not_one_of_the_knobs():
    source = find_cell(build_09.build(), KNOBS).source
    setting, knobs = source.split("# ---- knobs: change one at a time ----")
    assert "place = " in setting and "place = " not in knobs.split("# ---- end of knobs")[0]
