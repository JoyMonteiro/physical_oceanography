"""A one-column ocean: mixing rules, forcing, the run loop and a steady deep column.

The column is a stack of layers of equal thickness, numbered from the surface down, with a
temperature T (degC) and a salinity S in each. Depth is positive downward, in metres. The
notebook build scripts paste this file into the notebooks: each section between
``# --- visible: <rule> ---`` and ``# --- end visible ---`` in a cell students read, the rest
in a collapsed cell that runs first.
"""

from dataclasses import dataclass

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

# Mixing rules by name. Each is called once per time step, after the heating, as
#     rule(T, S, state, dz, dt, stress, lat, stir_const)
# and changes T and S in place. state is a dict, empty at the start of a run, where a rule
# keeps whatever it carries from step to step. stress is complex (east + 1j north), N/m2.
RULES = {}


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
    n, Tm, Sm, rho = 1, T[0], S[0], density(T, S)
    while n < len(T):
        cost = 0.5 * G * (rho[n] - density(Tm, Sm)) * dz * n * dz   # J/m² to lift the next layer
        if cost > energy:                                           # can only mix part of it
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
    friction_speed = (abs(stress) / RHO0) ** 0.5            # m/s
    energy = stir_const * RHO0 * friction_speed ** 3 * dt   # J/m2
    stir(T, S, dz, energy)


RULES["energy"] = energy_step
# --- end visible ---


class Places(dict):
    """Places by name. A wrong name raises an error that lists the right ones."""

    def __missing__(self, name):
        raise KeyError(f"no place called {name!r}; the places are: {', '.join(self)}")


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
    T: np.ndarray            # temperature, (step, layer)
    S: np.ndarray            # salinity, (step, layer)
    depth: np.ndarray        # depths of the layer centres, m
    monthly_mld: np.ndarray  # mean depth by month over the last year, January first, m
    hit_floor: bool          # True if the mixed layer ever reached the bottom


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
    """
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; choose from: {', '.join(sorted(RULES))}")
    if not 0 <= fresh_lid <= 2:
        raise ValueError(f"fresh_lid must be between 0 and 2, not {fresh_lid}")
    step = RULES[rule]

    depth = dz * (np.arange(int(round(bottom / dz))) + 0.5)
    T = np.interp(depth, profile.depth, profile.T)
    if salinity is None:
        S = np.interp(depth, profile.depth, profile.S)
    elif isinstance(salinity, Place):
        S = np.interp(depth, salinity.depth, salinity.S)
    elif salinity == "uniform":
        S = np.full_like(depth, profile.S[0])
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
    source = -forcing.heating[-year:].mean()
    warming = forcing.dt / (RHO0 * CP * dz)  # K per W/m2 put into one layer

    state = {}
    mld = np.empty(steps)
    all_T = np.empty((steps, len(depth)))
    all_S = np.empty((steps, len(depth)))
    hit_floor = False
    for k in range(steps):
        heating = forcing.heating[k]
        T += warming * (max(heating, 0.0) * sunlight + source * spread)
        T[0] += warming * min(heating, 0.0)
        step(T, S, state, dz, forcing.dt, forcing.stress[k], profile.lat, stir_const)
        mld[k], floor = _mixed_layer_depth(T, S, depth, bottom)
        hit_floor = hit_floor or floor
        all_T[k], all_S[k] = T, S
    if hit_floor:
        print("The mixed layer reached the bottom of the column: do not trust its depth.")

    month = ((forcing.day[-year:] % YEAR) // MONTH).astype(int)
    last = mld[-year:]
    monthly_mld = np.array(
        [last[month == m].mean() if np.any(month == m) else np.nan for m in range(12)]
    )
    return Run(forcing.day, mld, all_T, all_S, depth, monthly_mld, hit_floor)


def deep_steady(T_top, T_bottom, upwelling, mixing, top=1000.0, bottom=4000.0, n=301):
    """Steady temperature between ``top`` and ``bottom``: upwelling balances mixing.

    ``upwelling`` is in cm/day and ``mixing`` (the diffusivity) in m2/s. Returns depth and T.
    """
    depth = np.linspace(top, bottom, n)
    w = upwelling / 100 / 86400  # m/s
    if w == 0:
        shape = (depth - top) / (bottom - top)
    else:
        scale = mixing / w  # m
        shape = np.expm1(-(depth - top) / scale) / np.expm1(-(bottom - top) / scale)
    return depth, T_top + (T_bottom - T_top) * shape
