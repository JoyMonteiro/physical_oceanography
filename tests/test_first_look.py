"""The first-look notebook runs from top to bottom, and is saved without outputs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import nbformat

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "00_first_look.ipynb"


def code_cells():
    return [c for c in nbformat.read(NOTEBOOK, 4).cells if c.cell_type == "code"]


def test_saved_without_outputs():
    assert not any(cell.outputs for cell in code_cells())


def test_runs_from_top_to_bottom(monkeypatch):
    monkeypatch.chdir(NOTEBOOK.parent)  # the data file is found in ../data
    figures = []
    monkeypatch.setattr(plt, "show", lambda: (figures.append(plt.gcf().number), plt.close("all")))
    space = {}
    for cell in code_cells():
        exec(compile(cell.source, cell.id, "exec"), space)  # noqa: S102
    assert len(figures) == 12
