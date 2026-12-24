"""Generate notebooks/10_ts_mixing.ipynb (mixing two waters on the temperature-salinity diagram).

    python notebooks/build_10_ts_mixing.py

Edit this file, not the notebook: the notebook is regenerated from it. The functions below are
pasted into the notebook as they stand here (``source``): the three formulas in a cell that students
read, the rest in a collapsed one, "The tools". The functions that find ``woce_sites.nc`` are pasted
from ``column_core.py``, which notebook 08 uses too; nothing else of that file is needed here.

Sections 1 to 3 are one class. Sections 4 and 5 are used on their own later. Every section runs after
the cells of "Set up" alone. The notebook is saved without outputs.

The linear formula, in two forms
--------------------------------
Section 3 uses the tangent to ``gsw.sigma0`` at a point of the mixing line, and is about where that
tangent is taken. Sections 4 and 5 compare a mixture with a third water, and there the tangent would
mislead: taken half-way between water of 2 °C and water of 20 °C it makes the cold water itself almost
0.5 kg/m³ too heavy, so that "the linear formula" seems to make water that the real one cannot make. Those
sections share out the real densities of the two waters, which is what any linear formula gives that
is right for both of them.
"""

import importlib
import inspect
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import column_core
import gsw
import matplotlib.pyplot as plt
import nbformat
import numpy as np
import xarray as xr
from build_08_column_energy_budget import REPO, code, md
from column_core import _stop
from nbformat.v4 import new_notebook

NOTEBOOK = "notebooks/10_ts_mixing.ipynb"
COLAB_URL = f"https://colab.research.google.com/github/{REPO}/blob/main/{NOTEBOOK}"
OUT = Path(__file__).resolve().parent / "10_ts_mixing.ipynb"


# ----------------------------------------------------------------- the three formulas (visible)


def to_teos(theta, sp, lat, lon, depth=0):
    """From measured temperature and salinity to the two that the modern formula uses."""
    SA = gsw.SA_from_SP(sp, gsw.p_from_z(-depth, lat), lon, lat)  # Absolute Salinity, g/kg
    CT = gsw.CT_from_pt(SA, theta)                                # Conservative Temperature, °C
    return SA, CT


def mix(a, b, fraction):
    """Mix waters a and b. fraction is the share of b, from 0 (only a) to 1 (only b)."""
    SA = (1 - fraction) * a[0] + fraction * b[0]
    CT = (1 - fraction) * a[1] + fraction * b[1]
    return SA, CT


def linear_sigma0(SA, CT, SA0, CT0):
    """The linear density formula that touches the real one, gsw.sigma0, at the point (SA0, CT0)."""
    per_salt, per_degree, _ = gsw.rho_first_derivatives(SA0, CT0, 0)
    return gsw.sigma0(SA0, CT0) + per_salt * (SA - SA0) + per_degree * (CT - CT0)


# ----------------------------------------------------------------- the tools (collapsed)

# Places in woce_sites.nc that this notebook uses, with their colour, line and marker.
TS_PLACES = {
    "Subtropical North Pacific": ("#000000", "-", "s"),
    "Oyashio": ("#0072B2", "--", "o"),
    "Kuroshio Extension": ("#D55E00", "-.", "^"),
    "Northern Arabian Sea": ("#000000", "-", "s"),
    "Southern Arabian Sea": ("#0072B2", "--", "o"),
    "Gulf of Aden": ("#D55E00", "-.", "^"),
}
MIXTURE = dict(color="#CC79A7", marker="D", ms=9, mec="k", ls="none", zorder=6)
SALT, HEAT = "Absolute Salinity (g/kg)", "Conservative Temperature (°C)"
DEEPEST = 1500  # of the depth knobs and the figures, m


def load_gsw():
    """The library gsw. Colab does not have it, so it is installed there the first time."""
    try:
        import gsw
    except ImportError:
        print("Installing gsw, a library with the modern formulas for sea water. Please wait a moment.")
        done = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gsw"],
                              capture_output=True, text=True)
        importlib.invalidate_caches()
        try:
            import gsw
        except ImportError:
            print(done.stderr[-300:])
            _stop("Could not install gsw. Check the internet connection, then run this cell again.")
    return gsw


@dataclass
class Profile:
    """Average water of one place, from the surface down."""

    depth: np.ndarray  # m
    SA: np.ndarray     # Absolute Salinity, g/kg
    CT: np.ndarray     # Conservative Temperature, degC

    def at(self, depth):
        return np.interp(depth, self.depth, self.SA), np.interp(depth, self.depth, self.CT)


class Profiles(dict):
    """Profiles by place. A wrong name stops the cell with a list of the right ones."""

    def __missing__(self, name):
        if not self:
            _stop('There are no measurements yet. Run the cell "Find the data" in "Set up" first.')
        _stop(f"There is no place called {name!r}. The places are: {', '.join(self)}.")


def load_profiles(path):
    """The WOCE profiles of the places in TS_PLACES."""
    profiles = Profiles()
    with xr.open_dataset(path) as ds:
        for name in TS_PLACES:
            site = ds.sel(site=name).load().dropna("depth", subset=["theta", "salinity"])
            depth = site.depth.values
            SA, CT = to_teos(site.theta.values, site.salinity.values, float(site.lat),
                             float(site.lon), depth)
            profiles[name] = Profile(depth, SA, CT)
    return profiles


def check(name, value, low, high, unit=""):
    """Stop with a message if a knob is outside its range."""
    if not (isinstance(value, (int, float)) and low <= value <= high):
        _stop(f"{name} has to be a number from {low} to {high}{unit and ' ' + unit}, "
              f"but it is {value!r}. Change it, then run this cell again.")


def three(value):
    """Three decimals, without a minus sign in front of zero."""
    return f"{round(float(value), 3) + 0.0:.3f}"


def table(headings, rows):
    """Print rows of a label, a water (or None) and densities, under two lines of headings."""
    width = max(len(label) for label, *_ in rows) + 2
    for line in headings:
        print(" " * width + "".join(f"{word:>17}" for word in line))
    for label, water, *densities in rows:
        numbers = [f"{water[1]:.2f}", f"{water[0]:.2f}"] if water else ["", ""]
        print(f"{label:<{width}}" + "".join(f"{n:>17}" for n in numbers + [three(d) for d in densities]))


def ts_axes(ax, SA, CT):
    """Labels and limits of a T-S diagram, with room around the given waters."""
    for values, set_limits, least in ((SA, ax.set_xlim, 1.0), (CT, ax.set_ylim, 4.0)):
        low, high = np.min(values), np.max(values)
        room = max(0.12 * (high - low), (least - (high - low)) / 2)
        set_limits(low - room, high + room)
    ax.set(xlabel=SALT, ylabel=HEAT)


def density_lines(ax, tangent=None):
    """Lines of equal density: the real formula in grey; the linear one, dashed, if there is a tangent."""
    SA, CT = np.meshgrid(np.linspace(*ax.get_xlim(), 80), np.linspace(*ax.get_ylim(), 80))
    real = gsw.sigma0(SA, CT)
    most = 12 if tangent is None else 9  # two sets of lines need more room
    step = next(s for s in (0.1, 0.2, 0.5, 1, 2, 5) if np.ptp(real) / s < most)
    levels = np.arange(np.floor(real.min() / step), np.ceil(real.max() / step) + 1) * step
    drawn = [ax.contour(SA, CT, real, levels, colors="0.45", linewidths=1.0)]
    if tangent is not None:
        drawn.append(ax.contour(SA, CT, linear_sigma0(SA, CT, *tangent), levels, colors="#009E73",
                                linewidths=1.0, linestyles="--"))
    for lines in drawn:
        ax.clabel(lines, fmt="%.1f", fontsize=8)


def two_waters(waters):
    """Names, and Absolute Salinity and Conservative Temperature, of the two chosen waters."""
    names = [f"water {i} ({T:g} °C, {S:g})" for i, (T, S) in enumerate(waters, 1)]
    return names, [to_teos(T, S, 30, 330) for T, S in waters]


def draw_two(ax, names, a, b):
    ax.plot(*a, "o", color="#0072B2", ms=10, label=names[0], zorder=5)
    ax.plot(*b, "^", color="#D55E00", ms=10, label=names[1], zorder=5)


def choose_waters(temperature_1, salinity_1, temperature_2, salinity_2):
    """Check the two waters and show them. Gives them back, for the next sections."""
    for i, (T, S) in enumerate(((temperature_1, salinity_1), (temperature_2, salinity_2)), 1):
        check(f"temperature_{i}", T, 0, 30, "°C")
        check(f"salinity_{i}", S, 30, 40)
    waters = [(temperature_1, salinity_1), (temperature_2, salinity_2)]
    names, (a, b) = two_waters(waters)
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    draw_two(ax, names, a, b)
    ts_axes(ax, *zip(a, b))
    ax.set_title("The two waters before mixing")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.show()
    table([("temperature", "salinity", "density"), ("(°C)", "(g/kg)", "(kg/m³)")],
          [(name, water, gsw.sigma0(*water)) for name, water in zip(names, (a, b))])
    return waters


def mix_two(waters, share):
    """Mix the two chosen waters and show the mixture among lines of equal density."""
    check("share", share, 0, 1)
    names, (a, b) = two_waters(waters)
    mixture = mix(a, b, share)
    fig, ax = plt.subplots(figsize=(7, 5.5), layout="constrained")
    ax.plot(*zip(a, b), "k:", lw=1.5, label="mixtures of the two")
    draw_two(ax, names, a, b)
    ax.plot(*mixture, label=f"mixture, share of water 2: {share:g}", **MIXTURE)
    ts_axes(ax, *zip(a, b))
    density_lines(ax)
    ax.set_title("Grey: lines of equal density (kg/m³)")
    ax.legend(fontsize=9)
    plt.show()
    density_a, density_b = gsw.sigma0(*a), gsw.sigma0(*b)
    table([("temperature", "salinity", "density"), ("(°C)", "(g/kg)", "(kg/m³)")],
          [(names[0], a, density_a), (names[1], b, density_b),
           ("average of the two, by share", None, (1 - share) * density_a + share * density_b),
           ("mixture", mixture, gsw.sigma0(*mixture))])


def compare_formulas(waters, share, tangent_at):
    """The two chosen waters and their mixtures, with the real and with the linear formula."""
    check("share", share, 0, 1)
    check("tangent_at", tangent_at, 0, 1)
    names, (a, b) = two_waters(waters)
    mixture, tangent = mix(a, b, share), mix(a, b, tangent_at)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    left.plot(*zip(a, b), "k:", lw=1.5)
    draw_two(left, names, a, b)
    left.plot(*mixture, label=f"mixture, share of water 2: {share:g}", **MIXTURE)
    left.plot(*tangent, "x", color="#009E73", ms=13, mew=3, zorder=7, label="the formulas touch here")
    ts_axes(left, *zip(a, b))
    density_lines(left, tangent)
    left.set_title("Lines of equal density. Grey: real. Green, dashed: linear")
    left.legend(fontsize=9)

    shares = np.linspace(0, 1, 101)
    line = mix(a, b, shares)
    right.plot(shares, gsw.sigma0(*line), color="0.3", lw=2.5, label="real formula")
    right.plot(shares, linear_sigma0(*line, *tangent), color="#009E73", ls="--", lw=2.5,
               label="linear formula (tangent)")
    right.plot(tangent_at, gsw.sigma0(*tangent), "x", color="#009E73", ms=13, mew=3, zorder=7)
    right.plot(share, gsw.sigma0(*mixture), **MIXTURE)
    right.set(xlabel="share of water 2 in the mixture", ylabel="density (kg/m³ above 1000)",
              title="Density of every mixture")
    if np.diff(right.get_ylim()) < 0.05:  # do not blow up a difference that means nothing
        middle = np.mean(right.get_ylim())
        right.set_ylim(middle - 0.025, middle + 0.025)
    right.ticklabel_format(axis="y", useOffset=False)
    right.grid(alpha=0.3)
    right.legend(fontsize=9)
    plt.show()

    def both(water):
        return np.array([gsw.sigma0(*water), linear_sigma0(*water, *tangent)])

    average = (1 - share) * both(a) + share * both(b)
    table([("temperature", "salinity", "density,", "density,"),
            ("(°C)", "(g/kg)", "real formula", "linear, tangent")],
          [(names[0], a, *both(a)), (names[1], b, *both(b)),
           ("average of the two, by share", None, *average), ("mixture", mixture, *both(mixture)),
           ("mixture minus average", None, *(both(mixture) - average))])


def look_style(place):
    colour, line, marker = TS_PLACES[place]
    return dict(color=colour, ls=line, marker=marker)


def show_profiles(profiles, *places):
    """Temperature and salinity against depth."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 6), layout="constrained")
    for place in places:
        profile = profiles[place]
        top = profile.depth <= DEEPEST
        for ax, values in zip(axes, (profile.CT, profile.SA)):
            ax.plot(values[top], profile.depth[top], ms=4, label=place, **look_style(place))
    for ax, label in zip(axes, (HEAT, SALT)):
        ax.set(xlabel=label, ylabel="depth (m)", ylim=(DEEPEST, 0))
        ax.set_yticks(range(0, DEEPEST + 1, 100))
        ax.grid(alpha=0.3)
        ax.legend()
    plt.show()


def mix_ocean(profiles, first, second, share, target, surroundings=None, heaviest=False):
    """Mix water from two places and compare it with a third water.

    first, second and target are each a place and a depth, or for target also a label; share is the share of
    the second water. surroundings is a place in which to look for water as heavy as the mixture.
    """
    check("share", share, 0, 1)
    waters = [profiles[place].at(depth) for place, depth in (first, second)]
    a, b = waters
    names = [f"{place}, {depth:g} m" for place, depth in (first, second)]
    mixture, goal = mix(a, b, share), profiles[target[0]].at(target[1])
    goal_name = target[2] if len(target) > 2 else f"{target[0]}, {target[1]:g} m"

    fig, ax = plt.subplots(figsize=(8, 6.5), layout="constrained")
    shown = [a, b, goal]
    for place in dict.fromkeys((target[0], first[0], second[0])):
        profile = profiles[place]
        top = profile.depth <= DEEPEST
        SA, CT = profile.SA[top], profile.CT[top]
        shown += zip(SA, CT)
        ax.plot(SA, CT, lw=1.3, ms=3, label=f"{place}, 0 to {DEEPEST} m", **look_style(place))
        # Depths along the curve, on the side where it leaves room; not where a marker says it already.
        if (place, 200) not in (first, second, target[:2]):
            left = place in ("Northern Arabian Sea", "Gulf of Aden")
            ax.annotate("200 m", profile.at(200), (-7 if left else 7, -7), textcoords="offset points",
                        ha="right" if left else "left", fontsize=7, color=TS_PLACES[place][0])
        if place == target[0]:
            ax.annotate(f"{DEEPEST} m", profile.at(DEEPEST), (0, -14), textcoords="offset points",
                        ha="center", fontsize=7, color=TS_PLACES[place][0])
    ax.plot(*zip(a, b), "k:", lw=2, label="mixtures of the two waters")
    for (place, _), name, water in zip((first, second), names, waters):
        colour, _, marker = TS_PLACES[place]
        ax.plot(*water, marker, color=colour, ms=11, mec="k", ls="none", label=name, zorder=5)
    ax.plot(*goal, "*", color="#F0E442", ms=22, mec="k", label=goal_name, zorder=5)
    ax.plot(*mixture, label=f"mixture, share of the second water: {share:g}", **MIXTURE)
    ts_axes(ax, *zip(*shown))
    density_lines(ax)
    SA, CT = np.meshgrid(np.linspace(*ax.get_xlim(), 80), np.linspace(*ax.get_ylim(), 80))
    ax.contour(SA, CT, gsw.sigma0(SA, CT), [gsw.sigma0(*goal)], colors="#A08000", linewidths=2,
               linestyles="--")
    ax.set_title("Grey: lines of equal density (kg/m³). Gold, dashed: as heavy as the star")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=2, fontsize=9)
    plt.show()

    density_a, density_b = gsw.sigma0(*a), gsw.sigma0(*b)
    real, line = gsw.sigma0(*mixture), (1 - share) * density_a + share * density_b
    table([("temperature", "salinity", "density,", "density,"),
            ("(°C)", "(g/kg)", "real formula", "straight line")],
          [(names[0], a, density_a, density_a), (names[1], b, density_b, density_b),
           ("mixture", mixture, real, line), (goal_name, goal, gsw.sigma0(*goal))])  # measured: one density
    if heaviest:
        shares = np.linspace(0, 1, 101)
        densities = gsw.sigma0(*mix(a, b, shares))
        best = np.argmax(densities)
        print("\nThe heaviest mixture of these two waters, whatever the share:")
        print(f"    real formula:   {three(densities[best])} kg/m³, at share {shares[best]:.2f}")
        print(f"    straight line:  {three(max(density_a, density_b))} kg/m³, "
              f"at share {float(density_b > density_a):.2f}")
    if surroundings:
        profile = profiles[surroundings]
        densities = gsw.sigma0(profile.SA, profile.CT)
        if real < densities[0] - 1e-9:
            print(f"\nThe mixture is lighter than all the water of the {surroundings}.")
        elif real > densities[-1] + 1e-9:
            print(f"\nThe mixture is heavier than all the water of the {surroundings}.")
        else:
            depth = np.interp(real, densities, profile.depth)
            print(f"\nIn the {surroundings}, water as heavy as the mixture lies at about {depth:.0f} m. "
                  f"Its salinity\nthere is {profile.at(depth)[0]:.2f} g/kg.")


# ----------------------------------------------------------------- the notebook


def source(*things):
    """The source of functions and classes, as text for a cell."""
    return "\n\n\n".join(inspect.getsource(thing).strip("\n") for thing in things)


def constants(module, *names):
    return "\n".join(f"{name} = {getattr(module, name)!r}" for name in names)


TOOLS_START = '''
#@title The tools (run this cell; you do not need to read it) { display-mode: "form" }
import importlib
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
'''

# At the end of the collapsed cell: what the other cells fill in. They are here from the start, so that a
# cell run too early can say what is missing, and they survive running the collapsed cell again.
TOOLS_END = '''
def _no_formulas(*args, **options):
    _stop('Run the cell "The three formulas" in "Set up" first.')


gsw = load_gsw()
for formula in ("to_teos", "mix", "linear_sigma0"):
    globals().setdefault(formula, _no_formulas)
profiles = globals().get("profiles", Profiles())                  # filled by "Find the data"
waters = globals().get("waters", [(2.0, 34.0), (16.0, 36.9)])  # changed in section 1
print("The tools are ready.")
'''


def tools():
    """The text of the collapsed cell."""
    here = sys.modules[__name__]
    parts = [
        TOOLS_START.strip("\n"),
        "\n".join([constants(column_core, "WOCE_URL", "PLACES"),
                   constants(here, "TS_PLACES", "MIXTURE", "SALT", "HEAT", "DEEPEST")]),
        source(column_core.Stopped, column_core._stop, column_core._holds, column_core._is_woce,
               column_core._look_for, column_core._keep, column_core.find_woce),
        source(load_gsw, Profile, Profiles, load_profiles, check, three, table, ts_axes, density_lines,
               two_waters, draw_two, choose_waters, mix_two, compare_formulas, look_style, show_profiles,
               mix_ocean),
        TOOLS_END.strip("\n"),
    ]
    return "\n\n\n".join(parts)


def lesson(text, form=False):
    """A cell that needs the tools. Its last statement runs only if they are there."""
    knobs, _, action = text.strip("\n").rpartition("\n\n")
    action = action.replace("\n", "\n    ")
    guarded = (f'if "mix_ocean" in globals():\n    {action}\n'
               "else:\n    print('Run the cells of \"Set up\" first, from the top.')")
    return code(f"{knobs}\n\n{guarded}" if knobs else guarded, form=form)


INTRO = r"""
# What happens when two waters mix?

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](@COLAB_URL@)

The ocean is full of waters with different temperature and salinity. Where they meet, they mix. The mixture then
sinks, rises or stays, depending on how heavy it is.

**The question.** Take two waters that are equally heavy, one cold and one warm. Mix them. How heavy is the
mixture?

You will choose two waters, predict, and mix them. Then you will compare two formulas for density. Sections 4 and 5
use the same tools on measurements from the North Pacific and the Arabian Sea.

**How to use this notebook**

- Run the cells in order, from the top: click a cell and press Shift + Enter.
- Before each run there is a place for **your prediction**. Double-click it and write one, even if you are not
  sure. A wrong prediction that you can explain teaches you more than a right guess.
- In Colab, choose *File > Save a copy in Drive* first, or your notes will be lost.
"""

SETUP = r"""
## Set up

Run the next three cells. The first holds the tools for the figures. If the library `gsw` is missing, it installs
that too, which can take a minute. `gsw` holds the modern formulas for sea water.

The second cell is short, and it has all the science. Read it. You will meet these words:

- **Salinity** is the salt in the water. Instruments measure *practical salinity*, which has no unit. The modern
  formula uses *Absolute Salinity*: grams of salt in each kilogram of sea water (g/kg).
- **Temperature.** Pressure warms water a little. *Potential temperature* is the temperature after bringing the
  water up to the surface, without that warming. The modern formula uses a close relative, *Conservative
  Temperature*, which follows the heat in the water more exactly.
- **Density** is the mass of a cubic metre of water. We always write it without the first 1000: 27.2 means
  1027.2 kg/m³. We also always work it out as if the water were at the surface.

You will type practical salinity and potential temperature, and the notebook converts them (`to_teos`). So the
numbers in the figures differ a little from the ones you type: salinity is about 0.17 higher.
"""

FORMULAS_START = """
# The three formulas
"""

DATA_START = """
# Find the data
"""

DATA = """
profiles = load_profiles(find_woce())
print("Ready. The places are:", ", ".join(profiles))
"""

PREDICTION = r"""
**Your prediction** *(double-click here and fill in the gaps)*

{gaps}
"""

CHOOSE = r"""
## 1. Two waters

Here are two waters. The figure is a **T–S diagram**: salinity runs across and temperature runs up, so each water
is one point. Start with the waters as they are. Later you can come back and choose your own.
"""

CHOOSE_RUN = """
# ---- knobs ----
temperature_1 = 2.0       # water 1: potential temperature, °C (0 to 30)
salinity_1 = 34.0         # water 1: practical salinity, no unit (30 to 40)
temperature_2 = 16.0      # water 2: potential temperature, °C (0 to 30)
salinity_2 = 36.9         # water 2: practical salinity, no unit (30 to 40)
# ---- end of knobs ----

waters = choose_waters(temperature_1, salinity_1, temperature_2, salinity_2)
"""

CHOOSE_DIFFER = r"""
**Look before you mix.** One water is warm and the other is cold, yet their densities are almost the same. How can
that be?
"""

MIXING = r"""
## 2. Mix them

Pour the two waters together and stir. The salt and the heat are shared out in proportion to the amount of each
water. That is why `mix` is a simple average of Absolute Salinity and of Conservative Temperature. Nothing in it says
what happens to the density.

**What we assume**, here and in all the sections below:

- There are only two waters. No third one joins in.
- No heat and no fresh water are added on the way, for example by the sun or by rain.
- Density is worked out as if the water were at the surface. Deeper down, pressure changes it.
"""

MIXING_GAPS = r"""
Half and half, the mixture will lie at the point ... on the T–S diagram, with a temperature of about ... °C and a
salinity of about ... g/kg. Compared with the two waters, its density will be (lighter / the same / heavier),
because ...
"""

MIXING_RUN = """
# ---- knob ----
share = 0.5               # share of water 2 in the mixture (0 to 1); 0.5 is half and half
# ---- end of knob ----

mix_two(waters, share)
"""

MIXING_DIFFER = r"""
**How does it differ?** Along a grey line all waters are equally heavy.

- Compare the temperature, the salinity and the density of the mixture with your prediction. Which ones did you get
  right?
- Follow the dotted line from one water to the other. Between which two grey lines does it run? Where does it come
  closest to one of them?
- Try a share of 0.1, then 0.9. Where on the dotted line does the mixture lie? Which share gives the heaviest one?
"""

COMPARE = r"""
## 3. Two formulas for density

**The real formula** (`gsw.sigma0`) is fitted to careful measurements in the laboratory. One thing it knows is
that warm water is more sensitive than cold water. Near 25 °C, one degree changes the density by about
0.30 kg/m³. Near 1 °C, it is only about 0.07 kg/m³.

**The linear formula** (`linear_sigma0`) is simpler. Every degree changes the density by the same amount, and so does
every gram of salt. But which amount? We pick one point on the dotted line and take the amounts that the real formula
has there. At that point the two formulas touch, so this is called the *tangent*. The green cross marks the point.
"""

COMPARE_GAPS = r"""
With the linear formula, the half-and-half mixture will be (lighter than / the same as / heavier than) the average
of the two waters, because ...
"""

COMPARE_RUN = """
# ---- knobs: change one at a time ----
share = 0.5               # share of water 2 in the mixture (0 to 1)
tangent_at = 0.5          # where the two formulas touch (0 to 1): 0 is water 1, 1 is water 2
# ---- end of knobs ----

compare_formulas(waters, share, tangent_at)
"""

COMPARE_DIFFER = r"""
**How does it differ?** The last line of the table is what mixing adds to the density. If it is above zero, the
mixture is heavier than the average of its two waters. Oceanographers call that **cabbeling**.

- Compare the last line for the two formulas. Use the sensitivity of warm and of cold water to explain what you see.
- Where on the right-hand figure do the two formulas agree? How wrong is the linear one for waters 1 and 2?
- Move the tangent: set `tangent_at` to 0, then to 1. Which numbers in the table change, and which do not?
- Somebody gives you a linear formula for density. What would you ask before you use it?

**Now choose your own waters.** Go back to section 1, change the knobs, and run the cells again from there.

- Give both waters the same temperature and different salinities. What happens to the last line?
- Find two waters of nearly the same density for which the last line is larger than 0.5.
- Then find two for which it is smaller than 0.05. What sets its size?

*Double-click here and write:* The mixture of two equally heavy waters ... because ... The linear formula ...
"""

PACIFIC = r"""
## 4. The fresh layer of the North Pacific

*Sections 4 and 5 stand on their own. You need only the cells of "Set up".*

In the middle of the subtropical North Pacific, about 600 m down, lies a layer of water that is fresher than the
water above it and below it. This is a **salinity minimum**. Its practical salinity is 34.05, which
the notebook converts to 34.22 g/kg. Where does it come from?

Two currents meet off Japan. The **Oyashio** brings cold, fresh water from the north. The **Kuroshio** brings warm,
salty water from the south, and its path into the open ocean is called the *Kuroshio Extension*. Could their
mixture be the water of the minimum?

The measurements are from ships (the WOCE collection), averaged over an area of ocean and over the whole year.
**This matters here.** Cooling makes surface water heavier, so in winter it is heavier than you will see below.
"""

PACIFIC_LOOK = """
#@title Look at the measurements { display-mode: "form" }

show_profiles(profiles, "Subtropical North Pacific", "Oyashio", "Kuroshio Extension")
"""

PACIFIC_ASK = r"""
**Look before you run.**

- Find the salinity minimum in the subtropical profile. Do the other two places have one?
- At which depth is the Oyashio coldest? Water that is colder than the water above and below it is often left
  over from last winter. What could this tell you about the surface in winter?

Next you mix the two waters, first from the surface. The assumptions of section 2 still hold.

**The last column of the table,** *straight line*, is not the tangent of section 3. The tangent is right at one point
only, and it can be wrong for the two waters themselves. So here we draw a straight line between the real densities of
the two waters, and give the mixture the density on that line at its share. The star has only a real density.
"""

PACIFIC_GAPS = r"""
Mixing the two surface waters (can / cannot) make water with the temperature, salinity and density of the minimum,
because ... With the straight line my answer is (the same / different), because ...
"""

PACIFIC_RUN = """
# ---- knobs: change one at a time ----
oyashio_depth = 0         # depth that the Oyashio water comes from, m (0 to 1500)
kuroshio_depth = 0        # depth that the Kuroshio Extension water comes from, m (0 to 1500)
share = 0.5               # share of Kuroshio Extension water in the mixture (0 to 1)
# ---- end of knobs ----

check("oyashio_depth", oyashio_depth, 0, 1500, "m")
check("kuroshio_depth", kuroshio_depth, 0, 1500, "m")
mix_ocean(profiles, ("Oyashio", oyashio_depth), ("Kuroshio Extension", kuroshio_depth), share,
          target=("Subtropical North Pacific", 600, "salinity minimum, 600 m"), heaviest=True)
"""

PACIFIC_DIFFER = r"""
**How does it differ?** The star is the salinity minimum. Water below the gold line is heavier than the star.

- Start with both depths at 0. Move the share from 0 to 1. How close does the mixture come to the star, in
  temperature, in salinity and in density? Does the straight line give another answer than the real formula?
- Now let winter in. Take the Oyashio water from the depth where it is coldest, and Kuroshio Extension water from
  100 or 200 m. How much of the gap in density is left? Is taking water from these depths a fair way to stand in
  for winter? What would you want to measure?
- Search for depths and a share that bring the mixture onto the star. Write down what you find. Is there more than
  one answer? Would you still call these surface waters?
- Can you find two waters that are both lighter than the star, with a mixture that is heavier? Try Oyashio water from
  100 to 150 m and Kuroshio Extension water from 400 to 500 m. Can the straight line do that?

If you read further: papers often use another density scale, *neutral density*, which also takes account of the
pressure at depth. On that scale this layer has 26.82. On the scale used here the same water has 26.72.

*Double-click here and write:* What the data show: ... What I think, but the data do not show: ...
"""

ARABIAN = r"""
## 5. Salty layers in the Arabian Sea

*You need only the cells of "Set up". The assumptions of section 2 hold here too.*

The Arabian Sea has salty water at more than one depth. The three places below are its northern part, its southern
part and the **Gulf of Aden**, which joins it to the Red Sea. The measurements are averages over the whole year.
"""

ARABIAN_LOOK = """
#@title Look at the measurements { display-mode: "form" }

show_profiles(profiles, "Northern Arabian Sea", "Southern Arabian Sea", "Gulf of Aden")
"""

ARABIAN_ASK = r"""
**Look before you run.** Write down only what you can see in the figure.

- At which depths is each place saltier than the water just above and just below?
- Compare the three places at 700 m, and then in the top 50 m. Which is the saltiest each time?

*Double-click here and write:* ...

### The salt near 700 m

Suppose that water from the Gulf of Aden spreads out into the Arabian Sea and mixes with the water it finds
there. That is an idea, not something the figure shows. The mixing cell can test part of it.

In its table, the column *straight line* gives the density that the mixture would have if it were just the average of
the real densities of the two waters, counted by share.
"""

DEEP_GAPS = r"""
If I mix Gulf of Aden water into southern water, both from 700 m, I can match the salinity of the northern water
at 700 m with a share of about ... The temperature will then (match / not match), because ...
"""

DEEP_RUN = """
# ---- knobs: change one at a time ----
southern_depth = 700      # depth that the Southern Arabian Sea water comes from, m (0 to 1500)
aden_depth = 700          # depth that the Gulf of Aden water comes from, m (0 to 1500)
share = 0.1               # share of Gulf of Aden water in the mixture (0 to 1)
# ---- end of knobs ----

check("southern_depth", southern_depth, 0, 1500, "m")
check("aden_depth", aden_depth, 0, 1500, "m")
mix_ocean(profiles, ("Southern Arabian Sea", southern_depth), ("Gulf of Aden", aden_depth), share,
          target=("Northern Arabian Sea", 700), surroundings="Southern Arabian Sea")
"""

DEEP_DIFFER = r"""
**How does it differ?**

- Find the share that gives the salinity of the star. How well does the temperature match then?
- Near 600 m the southern profile is about 0.035 g/kg saltier than at 350 m. What share of Gulf of Aden water would
  add that much salt? What do you have to assume about the southern water *before* any mixing?
- The two density columns hardly differ here. Compare the two waters with the pair in section 1. Why is that?
- Suppose the salinity and the temperature both match. Does that prove that the northern salt came from the Gulf of
  Aden? Name another way for it to get there, and a measurement that could tell the two apart.

### The salt near the surface

The top 50 m of the Northern Arabian Sea is salty too. Its salinity has a second, smaller peak near 250 m. Can you make
these waters by mixing? This cell lets you choose the places as well.
"""

SHALLOW_GAPS = r"""
Mixing water from the Gulf of Aden with southern water (can / cannot) give water as salty as the top of the
Northern Arabian Sea, because ...
"""

SHALLOW_RUN = """
# ---- knobs: change one at a time ----
place_1 = "Southern Arabian Sea"         # "Northern Arabian Sea", "Southern Arabian Sea" or "Gulf of Aden"
depth_1 = 0                              # depth of the first water, m (0 to 1500)
place_2 = "Gulf of Aden"                 # the same three places
depth_2 = 0                              # depth of the second water, m (0 to 1500)
share = 0.5                              # share of the second water in the mixture (0 to 1)
compare_place = "Northern Arabian Sea"   # the water to compare with, drawn as a star
compare_depth = 0                        # its depth, m (0 to 1500)
# ---- end of knobs ----

check("depth_1", depth_1, 0, 1500, "m")
check("depth_2", depth_2, 0, 1500, "m")
check("compare_depth", compare_depth, 0, 1500, "m")
mix_ocean(profiles, (place_1, depth_1), (place_2, depth_2), share, target=(compare_place, compare_depth),
          surroundings="Southern Arabian Sea")
"""

SHALLOW_DIFFER = r"""
**How does it differ?**

- Try other depths and shares. How salty can a mixture of two waters be, at most? Can you reach the star? Then set
  `compare_depth` to 250 and try again. Look at the temperature as well as the salinity.
- If you cannot reach a star, something that we assumed does not hold for that water. Look at the list in section 2.
  Which assumption would you drop first? What could make surface water saltier without adding any salt?
- Now turn the question round. The Southern Arabian Sea is saltiest near 75 m. Compare with that water, and mix
  northern surface water (0 m) into southern water of different depths. Can you match the salinity? Can you match
  the temperature at the same time?
- Water tends to spread at the level where its surroundings are equally heavy. Set the share to 1, so that you see
  the second water alone. At what depth would northern surface water lie in the south? And surface water from
  the Gulf of Aden? Remember that these are averages over the year. In winter the surface water is heavier, so it
  would lie deeper than this notebook shows.
- Can you tell from this whether either of the two feeds the layer at 75 m? What else would you need to know?

*Double-click here and write:* What the profiles show: ... What I conclude about where the water came from: ... What
would change my mind: ...
"""


def build():
    """The notebook."""

    def predict(gaps):
        return md(PREDICTION.format(gaps=gaps.strip("\n")))

    cells = [
        md(INTRO.replace("@COLAB_URL@", COLAB_URL)), md(SETUP), code(tools(), form=True),
        code(FORMULAS_START + "\n" + source(to_teos, mix, linear_sigma0)),
        lesson(DATA_START + DATA),
        md(CHOOSE), lesson(CHOOSE_RUN), md(CHOOSE_DIFFER),
        md(MIXING), predict(MIXING_GAPS), lesson(MIXING_RUN), md(MIXING_DIFFER),
        md(COMPARE), predict(COMPARE_GAPS), lesson(COMPARE_RUN), md(COMPARE_DIFFER),
        md(PACIFIC), lesson(PACIFIC_LOOK, form=True), md(PACIFIC_ASK),
        predict(PACIFIC_GAPS), lesson(PACIFIC_RUN), md(PACIFIC_DIFFER),
        md(ARABIAN), lesson(ARABIAN_LOOK, form=True), md(ARABIAN_ASK),
        predict(DEEP_GAPS), lesson(DEEP_RUN), md(DEEP_DIFFER),
        predict(SHALLOW_GAPS), lesson(SHALLOW_RUN), md(SHALLOW_DIFFER),
    ]
    for i, cell in enumerate(cells):
        cell.id = f"cell-{i:02d}"  # stable ids: regenerating gives the same file
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    nb.metadata["colab"] = {"provenance": [], "toc_visible": True}
    return nb


if __name__ == "__main__":
    nbformat.write(build(), OUT)
    print(f"wrote {OUT}")
