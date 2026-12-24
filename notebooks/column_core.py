"""A one-column ocean: mixing rules, forcing, the run loop and a steady deep column.

The column is a stack of layers of equal thickness, numbered from the surface down, with a
temperature T (degC) and a salinity S in each. Depth is positive downward, in metres. The
notebook build scripts paste this file into the notebooks: each section marked as visible, from
its opening marker line to its closing one, goes in a cell students read, and the rest goes in a
collapsed cell that runs first.
"""

import os
import sys
import tempfile
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

G = 9.81       # gravity, m/s2
RHO0 = 1026.0  # reference density of sea water, kg/m3
CP = 3990.0    # heat capacity of sea water, J/(kg K)

YEAR = 365.25                # days
MONTH = YEAR / 12            # days
SUNLIGHT_DEPTH = 15.0        # e-folding depth of the absorption of warming, m
SOURCE_DEPTH = 300.0         # the compensating heat source is spread over this depth, m
LID_DEPTH = 100.0            # thickness of the layer that fresh_lid freshens, m
MLD_STEP = 0.03              # density step that marks the base of the mixed layer, kg/m3
STORM_SIZE = 1.34            # size of the storms; doubles the mean stirring energy
STORM_MEMORY = 2 * 86400.0   # s

WOCE_URL = ("https://raw.githubusercontent.com/JoyMonteiro/physical_oceanography/"
            "main/data/woce_sites.nc")
PLACES = ("North Atlantic", "North Pacific", "Arabian Sea", "Bay of Bengal", "Southeast Pacific",
          "South of Indian Ocean")  # in both data files
# Colour, line and marker of the curves in plot_year, in the order in which they are used.
# Colour-blind readers can tell the colours apart.
STYLES = (("#0072B2", "-", "o"), ("#D55E00", "--", "^"), ("#009E73", "-.", "D"),
          ("#CC79A7", (0, (5, 1, 1, 1, 1, 1)), "v"))
LOOKS = {}  # runs that keep one of STYLES in every figure: its number by name of run
LEGEND = {}  # where the legend of plot_year goes; if empty, wherever it hides least
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December")

# Mixing rules by name. Each is called once per time step, after the heating, as
#     rule(T, S, state, dz, dt, stress, lat, stir_const)
# and changes T and S in place. state is a dict, empty at the start of a run, where a rule
# keeps whatever it carries from step to step. stress is complex (east + 1j north), N/m2.
# In a notebook this line may run twice: rules that are already there stay.
RULES = globals().get("RULES", {})
# How the cell of each rule starts. A notebook fills this in, so that a run can name the cell
# that was skipped.
RULE_CELLS = {}


def density(T, S):
    """Density anomaly of sea water, kg/m3."""
    return -0.0055 * (T + 4.5) ** 2 + 0.77 * S


# --- visible: energy ---
# The energy budget of the mixed layer.
# The wind hands the ocean a certain amount of stirring energy in each time step. Mixing heavier
# water from below up into the layer lifts weight, and that costs energy. The layer deepens,
# one layer of the grid at a time, until the energy is spent. Where heavy water lies on top of
# light water (after cooling), mixing costs nothing.
def stir(T, S, dz, energy):
    """Mix downward from the surface with ``energy`` (J/m2). Changes T and S in place.

    Returns the number of fully mixed layers.
    """
    # Tm, Sm: temperature and salinity of the mixed layer so far (the top n layers together).
    # rho: density of each layer on entry; layers below the mixed layer still have it.
    n, Tm, Sm, rho = 1, T[0], S[0], density(T, S)
    while n < len(T):
        cost = 0.5 * G * (rho[n] - density(Tm, Sm)) * dz * n * dz   # J/m² to lift the next layer
        if cost > energy:                                           # can only mix part of it
            # Mixing completely moves layer n by n / (n + 1) of its difference from the
            # mixed layer (one layer shares with n); we can pay for energy / cost of that.
            part = energy / cost * n / (n + 1)
            dT, dS = part * (T[n] - Tm), part * (S[n] - Sm)
            T[n] -= dT
            S[n] -= dS
            Tm += dT / n
            Sm += dS / n
            break
        energy -= max(cost, 0.0)                                    # heavy over light mixes for free
        Tm, Sm = (Tm * n + T[n]) / (n + 1), (Sm * n + S[n]) / (n + 1)
        n += 1
    T[:n], S[:n] = Tm, Sm
    return n


def energy_step(T, S, state, dz, dt, stress, lat, stir_const):
    """One time step: the wind supplies energy, and stir() spends it."""
    # state and lat are not used here: every rule is called with the same arguments.
    friction_speed = (abs(stress) / RHO0) ** 0.5            # m/s
    energy = stir_const * RHO0 * friction_speed ** 3 * dt   # J/m2
    stir(T, S, dz, energy)


RULES["energy"] = energy_step
# --- end visible ---


# --- visible: pwp ---
# The rule of Price, Weller and Pinkel (1986).
# The wind pushes the mixed layer along, and the Earth's rotation turns the current. The water
# below is slower, so there is shear between them. A density step resists being mixed; the shear
# tries to tear it up. The Richardson number says who wins: how hard the density step resists,
# divided by how hard the current shears it.
BULK_LIMIT = 0.65      # the whole mixed layer against the water just below it
GRADIENT_LIMIT = 0.25  # each layer against the next one
GRADIENT_GOAL = 0.3    # a pair of layers that mixes is brought to this value
MOST_PASSES = 200      # most pairs of layers mixed in one time step


def shear_mix(T, S, V, dz, n, push, turn):
    """Turn and push the top ``n`` layers, then mix where the shear is too strong.

    ``V`` is the current, east + 1j north (m/s). ``push`` is what the wind adds to it, times
    depth (m2/s). ``turn`` is the turning by the Coriolis force. Changes T, S and V in place.
    Returns the number of layers that the first step below has mixed into one. The second step
    may then blur the lowest of them.
    """
    V[:] = V * turn
    # Temperature, salinity and current of the mixed layer.
    Tm, Sm, Vm = T[:n].mean(), S[:n].mean(), V[:n].mean() + push / (n * dz)

    # 1. The whole layer against the water below: deepen while the shear wins.
    while n < len(T):
        resist = G * (density(T[n], S[n]) - density(Tm, Sm)) / RHO0 * n * dz
        if resist >= BULK_LIMIT * abs(Vm - V[n]) ** 2:
            break
        Tm = (Tm * n + T[n]) / (n + 1)
        Sm = (Sm * n + S[n]) / (n + 1)
        Vm = (Vm * n + V[n]) / (n + 1)
        n += 1
    T[:n], S[:n], V[:n] = Tm, Sm, Vm

    # 2. Each layer against the next: mix part of the weakest pair, and look again. Pairs that
    # are still weak after MOST_PASSES wait for the next time step.
    for _ in range(MOST_PASSES):
        resist = G * np.diff(density(T, S)) / RHO0 * dz
        resist = np.maximum(resist, 0.0)          # heavy over light resists nothing
        shear = abs(np.diff(V)) ** 2
        # In still water nothing stirs a pair, so its number is infinite. Even heavy water over
        # light is left alone there until a current reaches it.
        richardson = np.full(len(shear), np.inf)
        moving = shear > 0
        richardson[moving] = resist[moving] / shear[moving]
        i = np.argmin(richardson)                 # the weakest pair: layers i and i + 1
        if richardson[i] >= GRADIENT_LIMIT:
            break
        part = (1 - richardson[i] / GRADIENT_GOAL) / 2  # 1/2 would make the two layers equal
        for x in (T, S, V):
            change = part * (x[i + 1] - x[i])
            x[i] += change
            x[i + 1] -= change
    return n


def pwp_step(T, S, state, dz, dt, stress, lat, stir_const):
    """One time step: overturn heavy water, let the wind push the layer, and shear_mix()."""
    # stir_const is not used here: every rule is called with the same arguments.
    if "V" not in state:
        state["V"] = np.zeros(len(T), complex)                  # each run starts from rest
    n = stir(T, S, dz, 0.0)                                     # no stirring energy: overturns only
    coriolis = 2 * 7.292e-5 * np.sin(np.radians(lat))           # 1/s; negative in the south
    shear_mix(T, S, state["V"], dz, n, stress / RHO0 * dt, np.exp(-1j * coriolis * dt))


RULES["pwp"] = pwp_step
# --- end visible ---


class Stopped(Exception):
    """Ends a cell after a message has been printed. Jupyter shows one line, no traceback."""

    def _render_traceback_(self):
        return ["The cell stopped here."]


def _stop(message):
    print(message)
    raise Stopped(message)


class Places(dict):
    """Places by name. A wrong name raises an error that lists the right ones."""

    def __missing__(self, name):
        if not self:
            _stop('There are no places yet. Run the cell "Find the data" first.')
        raise KeyError(f"no place called {name!r}; the places are: {', '.join(self)}")


class Runs(dict):
    """Runs by number, for a notebook. Asking for one that is not there says which cell to run."""

    def __missing__(self, number):
        _stop(f'Run {number} is not there yet. Run the cell of "Run {number}" first.')


@dataclass
class Place:
    name: str
    lat: float
    depth: np.ndarray    # depths of the profile, m
    T: np.ndarray        # potential temperature, degC
    S: np.ndarray        # salinity
    heating: np.ndarray  # surface heating by month, January first, W/m2
    stress: np.ndarray   # wind stress by month, N/m2
    mld: np.ndarray      # mixed-layer depth by month, m


@dataclass
class Forcing:
    day: np.ndarray      # days since 1 January of the first year
    heating: np.ndarray  # surface heating, W/m2
    stress: np.ndarray   # complex wind stress, N/m2
    dt: float            # time step, s


@dataclass
class Run:
    day: np.ndarray          # days since 1 January of the first year
    mld: np.ndarray          # mixed-layer depth at each step, m
    profile_day: np.ndarray  # days of the stored profiles: once a day over the last year
    T: np.ndarray            # temperature, (profile_day, layer)
    S: np.ndarray            # salinity, (profile_day, layer)
    depth: np.ndarray        # depths of the layer centres, m
    monthly_mld: np.ndarray  # mean depth by month over the last year, January first, m
    hit_floor: bool          # True if the mixed layer ever reached the bottom


def _holds(path, variables, dim, names):
    """True if the file opens and has these variables, and these names along ``dim``."""
    # Without a library that reads this kind of file, xarray fails as it does for a damaged one.
    if not {"netcdf4", "scipy"} & set(xr.backends.list_engines()):
        _stop("There is no library here that can read the data files. The files may be fine. "
              'Run "!pip install netCDF4" in a new cell, restart the session, and begin again '
              "from the top.")
    try:
        with xr.open_dataset(path) as ds:
            ds.load()
            return set(variables) <= set(ds.variables) and set(names) <= set(ds[dim].values)
    except ImportError:  # the library itself is broken
        raise
    except Exception:  # noqa: BLE001  (the error depends on where the damage is)
        return False


def _is_woce(path):
    return _holds(path, ("theta", "salinity"), "site", (*PLACES, "Subtropical North Pacific"))


def _is_forcing(path):
    return _holds(path, ("heating", "stress", "mld", "lat"), "place", PLACES)


def _look_for(pattern, is_right):
    """First right file in data/, ../data/ or the working folder; None if there is no such file.

    If there are files but none is right, the cell stops and names them. They are not removed:
    they may be somebody's only copy. A link to a file that is gone counts as a file here.
    """
    found = [path for folder in ("data", "../data", ".") for path in sorted(Path(folder).glob(pattern))]
    for path in found:
        if is_right(path):
            return path
    if found:
        names = [os.path.abspath(path) + " (a link to a file that is gone)" * (not path.exists())
                 for path in found]
        _stop(f"Cannot use {' or '.join(names)}: it is damaged, "
              "or it is not the right file. Delete or replace it, then run this cell again.")
    return None


def _keep(content, name, is_right):
    """Save ``content`` in the working folder if it is right. Returns its path, else None.

    It is checked under a temporary name. If there is something called ``name`` already, the new
    file becomes "name (1)", so nothing that is there is ever replaced or removed.
    """
    with tempfile.TemporaryDirectory(dir=".") as folder:
        new = Path(folder, name)
        new.write_bytes(content)
        if not is_right(new):
            return None
        path, number = Path(name), 0
        while True:
            try:
                path.open("x").close()  # takes the name; fails if a file or a link has it
                break
            except FileExistsError:
                number += 1
                path = Path(name).with_stem(f"{Path(name).stem} ({number})")
        os.replace(new, path)
    return path


def find_woce():
    """Path of woce_sites.nc, which is fetched from the public repository if it is not here."""
    path = _look_for("woce_sites*.nc", _is_woce)
    if path is None:
        try:
            with urlopen(WOCE_URL, timeout=30) as reply:
                content = reply.read()
        except (OSError, HTTPException) as error:
            problem = error
        else:
            path = _keep(content, "woce_sites.nc", _is_woce)
            problem = "something else came back"
    if path is None:
        _stop(f"Could not fetch woce_sites.nc ({problem}). "
              "Check the internet connection, then run this cell again.")
    return path


def _upload_forcing():
    """Show Colab's upload box. Keeps the forcing file, whatever its name was; else None."""
    from google.colab import files

    print("Choose the file forcing_2011.nc (your teacher will share it).")
    here = os.getcwd()
    with tempfile.TemporaryDirectory() as folder:
        os.chdir(folder)  # Colab saves what it receives in the working folder; we save it below
        try:
            uploads = files.upload()
        finally:
            os.chdir(here)
    for name, content in uploads.items():
        path = _keep(content, "forcing_2011.nc", _is_forcing)
        if path is not None:
            return path
        print(f"{name} is damaged, or it is not the right file, so it was not kept.")
    return None


def find_data():
    """Paths of woce_sites.nc and forcing_2011.nc.

    The second file is not public. If it is missing, Colab shows an upload box; elsewhere the
    cell stops with a message.
    """
    woce = find_woce()
    path = _look_for("forcing_2011*.nc", _is_forcing)  # a second download is "forcing_2011 (1).nc"
    if path is None and "google.colab" in sys.modules:
        path = _upload_forcing()
    if path is None:
        _stop("Upload forcing_2011.nc (your teacher will share it), then run this cell again.")
    return woce, path


def load_places(woce_path, forcing_path):
    """The places that have forcing, with their starting profiles."""
    with xr.open_dataset(woce_path) as ds:
        woce = ds.load()
    with xr.open_dataset(forcing_path) as ds:
        forcing = ds.load()
    places = Places()
    for name in forcing.place.values:
        profile = woce.sel(site=name)
        T, S = profile.theta.values, profile.salinity.values
        wet = np.isfinite(T) & np.isfinite(S)  # there are no values below the sea floor
        monthly = forcing.sel(place=name)
        places[str(name)] = Place(
            str(name), float(monthly.lat), woce.depth.values[wet], T[wet], S[wet],
            monthly.heating.values, monthly.stress.values, monthly.mld.values,
        )
    return places


def _storms(t, seed):
    """Complex red noise of unit variance at times ``t`` (s).

    It is drawn every hour and interpolated, so the time step does not change the weather.
    """
    hours = np.arange(int(np.ceil(t[-1] / 3600)) + 1)
    draws = np.random.default_rng(seed).standard_normal((len(hours), 2))
    noise = (draws[:, 0] + 1j * draws[:, 1]) / np.sqrt(2)
    keep = np.exp(-3600 / STORM_MEMORY)
    x = noise.copy()
    for k in range(1, len(x)):
        x[k] = keep * x[k - 1] + np.sqrt(1 - keep ** 2) * noise[k]
    return np.interp(t, 3600 * hours, x.real) + 1j * np.interp(t, 3600 * hours, x.imag)


def make_forcing(place, *, wind=1.0, heat=1.0, storms=True, seed=1, dt=3600.0, years=2):
    """Heating and wind stress at every time step.

    ``wind`` and ``heat`` multiply the monthly values. Northern places start on 1 September,
    southern ones on 1 March.
    """
    t = dt * np.arange(int(round(years * YEAR * 86400 / dt)))
    day = (8 if place.lat >= 0 else 2) * MONTH + t / 86400
    middle = (np.arange(12) + 0.5) * MONTH
    heating = heat * np.interp(day, middle, place.heating, period=YEAR)
    stress = wind * np.interp(day, middle, place.stress, period=YEAR) + 0j
    if storms:
        stress = stress * (1 + STORM_SIZE * _storms(t, seed))
    return Forcing(day, heating, stress, dt)


def _mixed_layer_depth(T, S, depth, bottom):
    """First depth that is MLD_STEP denser than the second layer; ``bottom`` if none is."""
    rho = density(T, S)
    heavier = np.nonzero(rho[2:] - rho[1] >= MLD_STEP)[0]
    if len(heavier) == 0:
        return bottom, True
    return depth[heavier[0] + 2], False


def run_column(profile, forcing, rule, *, fresh_lid=0.0, salinity=None,
               dz=5.0, bottom=900.0, stir_const=0.2):
    """Run the column from ``profile`` under ``forcing`` with the mixing rule named ``rule``.

    ``salinity`` replaces the salinity of the start: another Place, or "uniform" (the surface
    value at all depths). ``fresh_lid`` (0 to 2) is then taken off the salinity of the top
    100 m. The mean heating of the last year is removed by a steady source in the top 300 m,
    which stands in for the heat carried by currents.

    Returns a Run. ``day`` and ``mld`` have one value per time step. ``T`` and ``S`` have shape
    (number of days, number of layers): one profile a day over the last year, the last of them
    at the end of the run, on the days in ``profile_day``.
    """
    for name, start in RULE_CELLS.items():
        if name not in RULES:
            _stop("A mixing rule is missing. "
                  f'Run the cell that starts with "{start}" first.')
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; choose from: {', '.join(sorted(RULES))}")
    if not 0 <= fresh_lid <= 2:
        raise ValueError(f"fresh_lid must be between 0 and 2, not {fresh_lid}")
    step = RULES[rule]

    depth = dz * (np.arange(int(round(bottom / dz))) + 0.5)
    T = np.interp(depth, profile.depth, profile.T)
    if salinity is None:
        S = np.interp(depth, profile.depth, profile.S)
    elif isinstance(salinity, str) and salinity == "uniform":
        S = np.full_like(depth, profile.S[0])
    elif hasattr(salinity, "S"):  # a Place, also one made before this cell was run again
        S = np.interp(depth, salinity.depth, salinity.S)
    else:
        raise ValueError(f'salinity must be a Place or "uniform", not {salinity!r}')
    S[depth < LID_DEPTH] -= fresh_lid

    # How the heat is shared among the layers; each set of shares adds up to one.
    edges = dz * np.arange(len(depth) + 1)
    sunlight = -np.diff(np.exp(-edges / SUNLIGHT_DEPTH))
    sunlight /= sunlight.sum()
    spread = (depth < SOURCE_DEPTH) / np.sum(depth < SOURCE_DEPTH)

    steps = len(forcing.day)
    year = min(steps, int(round(YEAR * 86400 / forcing.dt)))
    # Where the place gains heat over the year, this source is negative: it cools the top
    # 300 m evenly, which can leave a small kink in the profile at 300 m.
    source = -forcing.heating[-year:].mean()
    warming = forcing.dt / (RHO0 * CP * dz)  # K per W/m2 put into one layer

    state = {}
    mld = np.empty(steps)
    per_day = max(1, int(round(86400 / forcing.dt)))
    stored = np.arange(steps - 1, steps - year - 1, -per_day)[::-1]  # steps kept as profiles
    daily_T = np.empty((len(stored), len(depth)))
    daily_S = np.empty((len(stored), len(depth)))
    row = 0
    hit_floor = False
    for k in range(steps):
        heating = forcing.heating[k]
        T += warming * (max(heating, 0.0) * sunlight + source * spread)
        T[0] += warming * min(heating, 0.0)
        step(T, S, state, dz, forcing.dt, forcing.stress[k], profile.lat, stir_const)
        mld[k], floor = _mixed_layer_depth(T, S, depth, bottom)
        hit_floor = hit_floor or floor
        if row < len(stored) and k == stored[row]:
            daily_T[row], daily_S[row] = T, S
            row += 1
    if hit_floor:
        print("The mixed layer reached the bottom of the column: do not trust its depth.")

    month = ((forcing.day[-year:] % YEAR) // MONTH).astype(int)
    last = mld[-year:]
    monthly_mld = np.array(
        [last[month == m].mean() if np.any(month == m) else np.nan for m in range(12)]
    )
    return Run(forcing.day, mld, forcing.day[stored], daily_T, daily_S, depth,
               monthly_mld, hit_floor)


def plot_year(runs, place):
    """Plot the last year of each run, with the 2011 maps at ``place``.

    ``runs`` is a dict of Run by name. The top panel has the mixed-layer depth: monthly means
    (thick) and single days (thin). Below it are the profiles in the middle of March and of
    September. Runs that reached the bottom of the column are marked.
    """
    spare = [look for number, look in enumerate(STYLES) if number not in LOOKS.values()]
    spare = iter(spare * len(runs))
    looks = [STYLES[LOOKS[name]] if name in LOOKS else next(spare) for name in runs]
    runs = {name + " (reached the bottom)" * run.hit_floor: run for name, run in runs.items()}
    winter, summer = (2, 8) if place.lat >= 0 else (8, 2)  # months, January is 0
    _, axes = plt.subplot_mosaic(
        [["year"] * 4, ["winter T", "winter S", "summer T", "summer S"]],
        figsize=(10, 8), layout="constrained")
    middle = np.arange(12) + 0.5
    maps = f"2011 maps, {place.name}"

    deepest = max([place.mld.max()] + [run.monthly_mld.max() for run in runs.values()])
    bottom = max(run.depth[-1] for run in runs.values())
    for (name, run), (color, line, marker) in zip(runs.items(), looks):
        month = run.profile_day % YEAR / MONTH
        order = np.argsort(month)
        daily = run.mld[np.searchsorted(run.day, run.profile_day)]
        axes["year"].plot(month[order], daily[order], color=color, lw=0.8, alpha=0.5)
        axes["year"].plot(middle, run.monthly_mld, color=color, ls=line, marker=marker, lw=2.2,
                          label=name)
        for season, m in (("winter", winter), ("summer", summer)):
            day = np.argmin(np.abs(month - middle[m]))
            axes[f"{season} T"].plot(run.T[day], run.depth, color=color, ls=line, lw=2)
            axes[f"{season} S"].plot(run.S[day], run.depth, color=color, ls=line, lw=2)
    axes["year"].plot(middle, place.mld, color="black", ls=":", marker="s", lw=2.2, label=maps)

    axes["year"].set(title="Mixed-layer depth", ylabel="depth (m)", xlim=(0, 12),
                     ylim=(1.15 * deepest, 0))
    axes["year"].set_xticks(middle, [name[:3] for name in MONTHS])
    axes["year"].legend(**LEGEND)
    for season, m in (("winter", winter), ("summer", summer)):
        for x, label in (("T", "temperature (°C)"), ("S", "salinity (about g/kg)")):
            ax = axes[f"{season} {x}"]
            ax.set_title(f"End of {season}, mid-{MONTHS[m][:3]}", fontsize="medium")
            ax.set(xlabel=label, ylim=(min(bottom, max(400, 1.3 * deepest)), 0))
            left, right = ax.get_xlim()
            spare = max(0, 1 - (right - left)) / 2  # do not blow up differences below 1 unit
            ax.set_xlim(left - spare, right + spare)
    axes["winter T"].set_ylabel("depth (m)")
    for ax in axes.values():
        ax.grid(alpha=0.3)
    plt.show()

    print("Deepest month (monthly mean):")
    for name, depths in [(name, run.monthly_mld) for name, run in runs.items()] + [(maps, place.mld)]:
        print(f"  {name}: {depths.max():.0f} m in {MONTHS[depths.argmax()]}")


def check_water(run):
    """Say so if a run has water that is colder or warmer than in any ocean."""
    coldest, warmest = run.T.min(), run.T.max()
    if coldest < -2:
        print(f"With your knobs the water gets as cold as {coldest:.1f} °C. "
              "Real sea water freezes at about -2 °C.")
    if warmest > 35:
        print(f"With your knobs the water gets as warm as {warmest:.1f} °C. "
              "No open ocean is that warm.")
    if coldest < -2 or warmest > 35:
        print("In this model the heating does not change when the water gets warmer or colder. "
              "Do not trust this run.")


def deep_steady(T_top, T_bottom, upwelling, mixing, top=1000.0, bottom=4000.0, n=301):
    """Steady temperature between ``top`` and ``bottom``: upwelling balances mixing.

    ``upwelling`` is in cm/day and ``mixing`` (the diffusivity) in m2/s. Returns depth and T.
    """
    if not mixing > 0:
        raise ValueError(f"mixing must be a positive diffusivity in m2/s, not {mixing}")
    depth = np.linspace(top, bottom, n)
    w = upwelling / 100 / 86400  # m/s
    if w == 0:
        shape = (depth - top) / (bottom - top)
    else:
        scale = mixing / w  # m
        shape = np.expm1(-(depth - top) / scale) / np.expm1(-(bottom - top) / scale)
    return depth, T_top + (T_bottom - T_top) * shape
