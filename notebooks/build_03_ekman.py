"""Generate notebooks/03_ekman.ipynb (wind-driven Ekman drift of the LCS model, McCreary & Shetye Ch. 10).

    python notebooks/build_03_ekman.py

Edit this file, not the notebook: the notebook is regenerated from it. The model (one vertical mode
of the book's linear continuously stratified model, eq. C.1) lives in climt-fv (``climt_fv.lcs``);
the movies are drawn by ``lcs_movies``. The notebook holds the knobs, the calls to ``run_mode``, the
movies and a check of each run against the book's analytic solution. ``scripts/standin_timing.py``
runs one movie's cells from this file (``timing_cells``).

Set-up of each movie
--------------------
The captions (book, end of Ch. 10) give the wind, the Coriolis parameter and the side conditions
(cyclic in x, walls to the north and south). They give no basin extents, frame intervals or run
lengths; those are read off the book's text where it says something, and otherwise chosen to show
the process. The video clock starts on 1 January: the 10.2c text puts t = 33.3 days on February 3.
Mode 1 of the realistic stratification (Table 5.1: c₁ = 2.65 m s⁻¹, H₁ = 279 m), the default wind
τ₀ = 1.5 dyn cm⁻² = 0.15 N m⁻² (Appendix C), no mixing (A = A′ = 0) and ν_h = 0 throughout. The mode's
forcing per unit mass is F = τ₀/(ρ₀H₁) = 5.25×10⁻⁷ m s⁻².

| Video | Caption (book)                                     | Our choice and its reason                      |
|-------|----------------------------------------------------|------------------------------------------------|
| 10.1a | switched-on, uniform τʸ; f constant at 30°N;       | basin 50–70°E × 10–50°N. The latitudes are     |
|       | cyclic                                             | those of the 10.2c text: its southern boundary |
|       |                                                    | is η_s = 1452 km on the β-plane about 30°N,    |
|       |                                                    | i.e. 10°N (Re·tan 30° = 3678 km), and we take  |
|       |                                                    | the northern one symmetric, at 50°N. The       |
|       |                                                    | response is x-uniform, so the 20° width is for |
|       |                                                    | display only. Grid 0.1°, the book's grid for   |
|       |                                                    | basins < 80° wide: c/f = 36 km at 30°N is 3.3  |
|       |                                                    | cells (3.1 needed, gate 5). 45 d: the 10.1b    |
|       |                                                    | text has coastal currents of 199 cm/s at the   |
|       |                                                    | video's end, and on a wall of an x-uniform     |
|       |                                                    | f-plane u_t = F exactly (v = 0, p_x = 0), so   |
|       |                                                    | 199 cm/s is t = 1.99/F = 43.9 d if the book's  |
|       |                                                    | F is ours. 3-h frames: 8 per inertial period   |
|       |                                                    | (2π/f = 23.9 h), so the rotation shows.        |
| 10.4  | via 10.3a: uniform τʸ, equatorial β, cyclic;       | basin 40–70°E × 30°S–30°N (the gate 10a        |
|       | 10.4: uniform τˣ instead; arrows √|u| (C.9)        | set-up; walls at ±30° so the 10.3b packet, at  |
|       |                                                    | 20–25°N, has room to cross to 20–25°S). The    |
|       |                                                    | response is x-uniform; the 30° width is for    |
|       |                                                    | display. Grid 0.25°: R₀ = 340 km is 12.2 cells |
|       |                                                    | (11 needed, gate 5) and gate 10a's bars hold   |
|       |                                                    | there. The ±30° coastal jets are 1.3 cells     |
|       |                                                    | across (c/f = 36 km) and so only roughly       |
|       |                                                    | resolved; they are not what the movie is about |
|       |                                                    | (set res = 0.1 to resolve them, about 3× the   |
|       |                                                    | time). 60 d (to March 1): the text has the     |
|       |                                                    | jet well formed by the end of January. 6-h     |
|       |                                                    | frames: 4–8 per inertial period poleward of    |
|       |                                                    | 15° (1.9–1.0 d), 40 per period of the j = 0    |
|       |                                                    | equatorial inertial wave (2π/(βc)^½ = 9.4 d).  |

All defaults raise no regime warnings (``Domain.regime_warnings``) and stay under the driver's
cell-step budget. Stand-in Colab times (2 threads, 2× the wall time of the run, show and check cells):
run ``python scripts/standin_timing.py notebooks/build_03_ekman.py <movie>``. Measured 2026-12-18:
10.1a 92 s (rendering 41 s of the 46; 42 MB of movie HTML), 10.4 52 s (17 MB).

Comparison with the book (2026-12-18; Ch. 10 has no figures of these solutions, so the comparison is
with its analytic solutions and the numbers its text reads off the videos)
- 10.1a: u and v at 30°N lie on (10.8) without damping (period 23.9 h, mean u = G/f = 0.72 cm/s), and
  the coastal sea-level bands are high in the north and low in the south and never change sign, as the
  text says.
- 10.1b: the coastal current on the first row (0.05° from the wall) is 177 cm/s on day 45. The coastal
  jet gives F·t·e^{−y/R} = 175 cm/s there, and F·t = 204 cm/s on the wall. The book quotes 199 cm/s,
  within 11% (a soft, book-read check).
- 10.4: the slope of u over days 30–60 lies on (10.40d), with u = F·t on the equator (2.72 m/s on day
  60; gate 10a). The jet's edges (slope of u = 0) are at ±7.4° in the model and ±7.3° in (10.40d);
  the text reads "near ±9°" off the video (18% off, within the ±30% of a book-read number). The sea
  level is high in the jet (Ekman convergence), falls poleward of it and at the walls, as the text
  describes.
- 10.3a (knob): near ±3° the sea level is positive in the north and negative in the south in 80% of the
  frames. The text says the sign never reverses; here it does, briefly (to −0.8 cm at 3°N, near day 10).
  The prompt states this.
"""

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

CLIMT_FV_REPO = "https://github.com/CliMT/climt-fv"
CLIMT_FV_INSTALL = f"climt-fv[jax] @ git+{CLIMT_FV_REPO}@v0.2.0"
LCS_MOVIES_INSTALL = ("lcs-movies @ git+https://github.com/JoyMonteiro/physical_oceanography"
                      "@lcs-movies-v0.1.0")

REPO = "JoyMonteiro/physical_oceanography"
NOTEBOOK = "notebooks/03_ekman.ipynb"
COLAB_URL = f"https://colab.research.google.com/github/{REPO}/blob/main/{NOTEBOOK}"

OUT = Path(__file__).resolve().parent / "03_ekman.ipynb"

# Run lengths and frame intervals (days) of each movie; see the table above.
RUNS = {
    "10.1a": (45, 0.125),
    "10.4": (60, 0.25),
}


def md(text):
    return new_markdown_cell(text.strip("\n"))


def code(text, form=False):
    cell = new_code_cell(text.strip("\n"))
    if form:  # Colab shows only the #@title line until the cell is opened
        cell.metadata["cellView"] = "form"
    return cell


INTRO = r"""
# Ekman drift and the Yoshida Jet: McCreary & Shetye, Chapter 10

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](@COLAB_URL@)

McCreary & Shetye (*Observations and dynamics of circulations in the North Indian Ocean*) explain how
the ocean responds when a wind is switched on, first with analytic solutions and then with movies of
numerical solutions. Here you run two of those movies yourself, one at mid-latitudes and one at the
equator, and change what the book changes between related videos.

The model is one vertical mode $n$ of the book's linear, continuously stratified (LCS) model (Appendix C,
eq. C.1), forced by a wind stress $\boldsymbol\tau = (\tau^x, \tau^y)$ and with no mixing:

$$\frac{\partial u_n}{\partial t} - f v_n + \frac{\partial p_n}{\partial x} = F_n,\qquad
\frac{\partial v_n}{\partial t} + f u_n + \frac{\partial p_n}{\partial y} = G_n,\qquad
\frac{1}{c_n^2}\frac{\partial p_n}{\partial t} + \frac{\partial u_n}{\partial x}
+ \frac{\partial v_n}{\partial y} = 0 ,$$

with $(F_n, G_n) = \boldsymbol\tau/(\rho_0 H_n)$ the wind's acceleration of the mode. The winds here are
uniform and switched on at $t = 0$, so the response is the same at every longitude. The movies show the
mode's sea level $d_n = p_n/g$ (colours, cm) and currents $(u_n, v_n)$ (black arrows); green arrows
show the wind. All runs use mode 1 of the book's realistic stratification (Table 5.1: $c_1 = 2.65$ m s⁻¹,
$H_1 = 279$ m) and the book's default wind strength, 1.5 dyn cm⁻² = 0.15 N m⁻². The model is
[climt-fv](@CLIMT_FV_REPO@) (`climt_fv.lcs`).

**How to use it.** Each movie has one cell of knobs (marked `# ---- knobs ----`). Run the cells in order;
change a knob and rerun that movie's cells. Before each run the notebook prints any *regime warning*: a
warning that the grid no longer resolves the waves well enough for the model to stay within the measured
error bars of its validation tests. After each movie, a check compares the run with the book's
analytic solution.
"""

INSTALL = f"""
#@title Install climt-fv and lcs-movies (Colab) {{ display-mode: "form" }}
import importlib.util
import sys
from pathlib import Path


def has(package, subpackage=None):  # installed (with that subpackage), checked without importing it
    spec = importlib.util.find_spec(package)  # a top-level lookup imports nothing
    if spec is None:
        return False
    return subpackage is None or any(Path(p, subpackage).is_dir() for p in spec.submodule_search_locations or [])


# climt_fv.lcs is new in climt-fv v0.2.0: a runtime that has v0.1.0 (e.g. from the gyre notebook) upgrades.
if not (has("climt_fv", "lcs") and has("lcs_movies")):
    %pip install -q "{CLIMT_FV_INSTALL}" "{LCS_MOVIES_INSTALL}"
    # pip cannot replace a package this Python has already imported; a forced reinstall would not
    # help either. If an older climt_fv was imported in this runtime, restart it (Colab: Runtime >
    # Restart session) and run the notebook again from the top.
    if "climt_fv" in sys.modules:
        print("climt-fv was upgraded after an older version was imported: restart the runtime "
              "and run the notebook again from the top.")
"""

IMPORTS = """
import math
import os
import time

import matplotlib.pyplot as plt
import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # the model runs on the CPU in 64-bit floats
import jax  # noqa: E402  (after JAX_PLATFORMS is set)

jax.config.update("jax_enable_x64", True)

from climt_fv.lcs import (  # noqa: E402
    BETA_EQ,
    MODE1,
    OMEGA,
    RE,
    RHO0,
    Domain,
    Mode,
    ModeRun,
    estimate,
    hermite_function,
    run_mode,
)

from lcs_movies import sea_level_movie, show  # noqa: E402

print(MODE1)  # mode 1 of Table 5.1: c (m/s), H (m), no mixing
"""

SETUP = r'''
#@title Setup: run helper (run this cell; you do not need to read it) { display-mode: "form" }
DAY = 86400.0
KM_PER_DEG = RE * math.pi / 180.0 / 1e3   # the book's Cartesian plane: 111.2 km per degree


def run_movie(domain, mode, winds, nu_h, days, frame_days):
    """Print the regime warnings and the cost of this set-up, then run it from rest (``run_mode``).
    The returned run starts with the state of rest as its first frame (t = 0)."""
    msgs = domain.regime_warnings(mode, nu_h, winds)
    for m in msgs:
        print("REGIME WARNING:", m)
    if not msgs:
        print("No regime warnings: the grid resolves this set-up within the validated error bars.")
    n_frames = max(1, round(days / frame_days))
    est = estimate(domain, [mode], nu_h, frame_days * DAY, n_frames)
    pp = domain.params(mode, nu_h)
    steps = est["steps"][0]
    print(f"{pp.nx} × {pp.ny} cells, {steps} steps of {n_frames * frame_days * 24 / steps:.2f} h, "
          f"{n_frames} frames over {n_frames * frame_days:g} days ...")
    t0 = time.perf_counter()
    run = run_mode(domain, mode, nu_h=nu_h, winds=winds, frame_interval=frame_days * DAY, n_frames=n_frames)
    print(f"... done in {time.perf_counter() - t0:.0f} s (compilation included)")
    frames = {k: np.concatenate([np.zeros_like(v[:1]), v]) for k, v in run.frames[0].items()}  # rest at t = 0
    return ModeRun(t=np.concatenate([[0.0], run.t]), frames=[frames], dt=run.dt,
                   steps_per_frame=run.steps_per_frame)


def column(run, name):
    """Field ``name`` of every frame at the first longitude: the response is the same at all
    longitudes. Shape (frames, rows); u rows are at the cell centres, v rows on the cell edges."""
    return np.asarray(run.frames[0][name][:, :, 0], dtype=np.float64)
'''

# ----------------------------------------------------------------- Video 10.1a

V101A_EXPECT = r"""
## Video 10.1a: inertial oscillations and Ekman drift at mid-latitudes

A uniform northward wind $\tau^y = 0.15$ N m⁻² is switched on at $t = 0$ over a zonally cyclic ocean with
walls at 10°N and 50°N, and $f$ is constant (its value at 30°N). Far from the walls nothing depends on $x$
or $y$, and the equations reduce to $u_t - fv = 0$, $v_t + fu = G$. From rest their solution is (10.8)
without damping:

$$u = \frac{G}{f}\,(1 - \cos ft),\qquad v = \frac{G}{f}\,\sin ft .$$

**What do you expect?** Which way does the water move on average: with the wind, against it, or across it?
What do the arrows do during one day? What must happen at the walls, where $v = 0$?
"""

V101A_KNOBS = """
# ---- knobs: Video 10.1a ----
component = "y"       # wind direction: "y" (τʸ, northward); Video 10.1b: "x" (τˣ, eastward)
tau0 = 0.15           # wind stress τ₀ (N/m²); 0.15 N/m² = 1.5 dyn/cm², the book's default
coriolis = "f"        # "f": f constant at 30°N; Video 10.2a/b: "beta" (mid-latitude β-plane about 30°N)
c = MODE1.c           # mode speed cₙ (m/s); try a higher mode, e.g. c₂ = 1.67
nu_h = 0.0            # horizontal viscosity ν_h (m²/s)
res = 0.1             # grid step (degrees): resolves c/f = 36 km at 30°N
days, frame_days = {days}, {frame}   # run length and time between frames (days)
"""

V101A_RUN = """
domain101 = Domain(50, 70, 10, 50, res, coriolis, lat0=30, periodic_x=True)
mode101 = Mode(c, MODE1.H)
winds101 = (domain101.wind(component, tau0=tau0),)
F = tau0 / (RHO0 * mode101.H)           # the wind's acceleration of the mode (m/s²)
f30 = 2 * OMEGA * math.sin(math.radians(30))
print(f"wind acceleration τ₀/(ρ₀H) = {F:.3g} m/s²; Ekman drift τ₀/(ρ₀Hf) = {100 * F / f30:.2f} cm/s at 30°N; "
      f"inertial period 2π/f = {2 * math.pi / f30 / 3600:.1f} h; c/f = {c / f30 / 1e3:.0f} km")
run101 = run_movie(domain101, mode101, winds101, nu_h, days, frame_days)
"""

V101A_SHOW = """
show(sea_level_movie(run101, domain101, winds=winds101,
                     title=f"Video 10.1a: switched-on uniform τ{'ʸ' if component == 'y' else 'ˣ'}, f-plane (30°N)"))
"""

V101A_CHECK = r"""
# Check: the currents at 30°N against the book's solution (10.8) without damping, and the walls.
lat_u = domain101.lat_c                      # u rows (cell centres)
lat_v = domain101.lat_v                      # v rows (cell edges)
ju, jv = np.argmin(abs(lat_u - 30)), np.argmin(abs(lat_v - 30))
u, v = column(run101, "u"), column(run101, "v")
t = run101.t
f_row = 2 * OMEGA * math.sin(math.radians(30)) if coriolis == "f" else None
fig, ax = plt.subplots(figsize=(9, 3), layout="constrained")
ax.plot(t / DAY, 100 * u[:, ju], label=f"u at {lat_u[ju]:.2f}°N")
ax.plot(t / DAY, 100 * v[:, jv], label=f"v at {lat_v[jv]:.2f}°N")
if f_row is not None:
    tt = np.linspace(0, t[-1], 2000)
    a, b = (F / f_row) * (1 - np.cos(f_row * tt)), (F / f_row) * np.sin(f_row * tt)
    uu, vv = (a, b) if component == "y" else (b, -a)   # τˣ: the same response turned 90° clockwise
    ax.plot(tt / DAY, 100 * uu, "k:", lw=1, label="(10.8): u")
    ax.plot(tt / DAY, 100 * vv, "k--", lw=1, label="(10.8): v")
ax.set_xlabel("day")
ax.set_ylabel("current (cm/s)")
ax.set_xlim(0, min(10, t[-1] / DAY))
ax.legend(ncol=4, fontsize=8)
plt.show()
u_wall = max(abs(u[-1, 0]), abs(u[-1, -1]))
if component == "x" and coriolis == "f":
    # On the wall v = 0, so u_t = F there; a distance y from it the coastal jet has u_t = F e^{−y/R},
    # R = c/f (Section 13.2.1). The first u row is half a cell from the wall.
    jet = F * t[-1] * math.exp(-res * KM_PER_DEG * 1e3 / 2 / (c / f_row))
    print(f"day {t[-1] / DAY:g}: the fastest coastal current (first row, {res / 2:g}° from the wall) is "
          f"{100 * u_wall:.0f} cm/s; the coastal jet there gives F·t·e^(−y/R) = {100 * jet:.0f} cm/s, "
          f"and F·t = {100 * F * t[-1]:.0f} cm/s on the wall itself. The book quotes 199 cm/s at the end of its video.")
"""

V101A_DIFFER = r"""
**How does it differ?** Did the arrows turn clockwise once a day about a mean *eastward* drift, to the
right of the wind, with speed $G/f$? (The check plots the first ten days at 30°N.) Why does the speed
drop to almost zero once each cycle? Look at the walls: why do narrow bands of high sea level (north) and
low sea level (south) form in the first half of the first cycle, and why do they never change sign? Watch
the gravity waves spread from the walls into the interior: which wavelengths lead?

Now set `component = "x"` (Video 10.1b, an eastward wind). Which way is the Ekman drift now? Water is
carried away from one wall and towards the other all the time: what happens to the sea level and the
currents along the walls? The book quotes coastal currents of 199 cm/s at the end of its video; compare
the check's numbers (why is the current on the first row slower than $Ft$?). Then try `coriolis = "beta"` (Videos 10.2a, 10.2b): where do the inertial oscillations
go?
"""

# ----------------------------------------------------------------- Video 10.4

V104_EXPECT = r"""
## Video 10.4: the Yoshida Jet

Now the ocean is on the equatorial β-plane, $f = \beta y$, with walls at 30°S and 30°N, and a uniform
eastward wind $\tau^x$ is switched on at $t = 0$. Far from the equator the water drifts in an Ekman layer
as in Video 10.1b, at speed $F/f$, which grows without bound as $f \to 0$. On the equator itself $f = 0$,
so the wind simply accelerates the water: $u = Ft$.

The current arrows are drawn with length $\sqrt{|\mathbf u|}$ (the book's replacement C.9), so that slow
currents still show beside the fast jet.

**What do you expect?** How wide is the band in which the water accelerates with the wind? (The only
length scale is the equatorial radius $R_0 = (c/\beta)^{1/2}$.) What happens to the sea level north and
south of it?
"""

V104_KNOBS = """
# ---- knobs: Video 10.4 ----
component = "x"       # wind direction: "x" (τˣ, eastward); Video 10.3a: "y" (τʸ, northward)
tau0 = 0.15           # wind stress τ₀ (N/m²)
c = MODE1.c           # mode speed cₙ (m/s); R₀ = (c/β)^½ shrinks for higher modes
nu_h = 0.0            # horizontal viscosity ν_h (m²/s)
res = 0.25            # grid step (degrees); 0.1 also resolves the coastal jets at ±30° (about 3× the time)
days, frame_days = {days}, {frame}   # run length and time between frames (days)
"""

V104_RUN = """
domain104 = Domain(40, 70, -30, 30, res, "equatorial", periodic_x=True)
mode104 = Mode(c, MODE1.H)
winds104 = (domain104.wind(component, tau0=tau0),)
F = tau0 / (RHO0 * mode104.H)
R0 = math.sqrt(c / BETA_EQ)
print(f"wind acceleration F = τ₀/(ρ₀H) = {F:.3g} m/s²: u = F·t on the equator reaches {F * days * DAY:.2f} m/s "
      f"on day {days}; R₀ = (c/β)^½ = {R0 / 1e3:.0f} km = {R0 / 1e3 / KM_PER_DEG:.2f}°; "
      f"equatorial inertial period 2π/(βc)^½ = {2 * math.pi / math.sqrt(BETA_EQ * c) / DAY:.1f} days")
run104 = run_movie(domain104, mode104, winds104, nu_h, days, frame_days)
"""

V104_SHOW = """
show(sea_level_movie(run104, domain104, winds=winds104, sqrt_arrows=True,
                     title=f"Video 10.4: switched-on uniform τ{'ˣ' if component == 'x' else 'ʸ'}, equatorial β-plane"))
"""

V104_CHECK = r"""
# Check: the accelerating part of u against the book's Yoshida-Jet solution (10.40d),
#   u_a/t = F Σₘ −2/((4m + 3)(4m − 1)) Y₂ₘ ψ₂ₘ(y/R₀),  Y₂ₘ = √((2m)!)/(2ᵐ m!) · √2 π^¼  (10.41),
# where ψⱼ are the Hermite functions (8.9). The model's rate is the least-squares slope of u against t
# over the second half of the run; it includes the coastal jets, which (10.40d) does not.
eta = np.linspace(-9, 9, 721)
rate = sum(-2 / ((4 * m + 3) * (4 * m - 1)) * math.sqrt(math.factorial(2 * m)) / (2**m * math.factorial(m))
           * math.sqrt(2) * math.pi**0.25 * hermite_function(2 * m, eta) for m in range(30))
u = column(run104, "u")
late = run104.t >= run104.t[-1] / 2
slope = np.polyfit(run104.t[late], u[late], 1)[0]           # (rows,) in m/s²
lat = domain104.lat_c
fig, ax = plt.subplots(figsize=(9, 3), layout="constrained")
ax.plot(lat, slope / F, label=f"model: slope of u over days {run104.t[late][0] / DAY:g}–{days:g}, / F")
if component == "x":
    ax.plot(eta * R0 / 1e3 / KM_PER_DEG, rate, "k--", lw=1, label="(10.40d): $u_a/(Ft)$")
    edge = eta[(eta > 0) & (rate < 0)][0] * R0 / 1e3 / KM_PER_DEG
    j0 = np.argmin(abs(lat))
    model_edge = lat[j0 + np.argmax(slope[j0:] < 0)]
    print(f"the jet's edges (u_a = 0): model ±{model_edge:.1f}°, (10.40d) ±{edge:.1f}°; "
          "the book's video shows them near ±9°")
ax.axhline(0, color="0.6", lw=0.5)
ax.set_xlabel("latitude (°N)")
ax.set_ylabel("du/dt ÷ F")
ax.set_ylim(-0.3, 1.2)
ax.legend(fontsize=8)
plt.show()
j = np.argmin(abs(lat))
print(f"day {days:g}: u on the rows beside the equator = {u[-1, j - 1]:.2f}, {u[-1, j]:.2f} m/s; "
      f"F·t = {F * run104.t[-1]:.2f} m/s")
"""

V104_DIFFER = r"""
**How does it differ?** Is there an eastward jet a few $R_0$ wide that keeps speeding up? Where does $u$
change sign at its edges (the check prints the book's analytic value), and is the jet still at the
latitudes where it formed? Watch the sea level poleward of the jet: why does it keep falling (the Ekman
drift is divergent there, an example of Ekman pumping), and what do the walls do, as in Video 10.1b? Near
the equator, look for a slow oscillation of sea level with a period of about 10 days: the $j = 0$ equatorial
inertial wave.

Now set `component = "y"` (Video 10.3a, a northward wind). Where are the inertial oscillations at the start,
and where are they by January 18 (day 17)? The book notes that they come back later, carried by gravity
waves from the other hemisphere. Why is the sea level near 3°N mostly high, and near 3°S mostly low? The
book says the sign never reverses. Here it does, briefly: near 3°N sea level is positive in about 80% of
the frames and dips to about −1 cm around day 10, the period of the $j = 0$ wave.
"""

MOVIES = {
    "10.1a": (V101A_EXPECT, V101A_KNOBS, V101A_RUN, V101A_SHOW, V101A_CHECK, V101A_DIFFER),
    "10.4": (V104_EXPECT, V104_KNOBS, V104_RUN, V104_SHOW, V104_CHECK, V104_DIFFER),
}


def _knobs(name, runs):
    days, frame = runs[name]
    return MOVIES[name][1].format(days=days, frame=frame)


def timing_cells(name, runs=None):
    """(label, code) of the cells a stand-in timing of movie ``name`` runs: the imports, the setup
    cell and the movie's knob, run, show and check cells, as they appear in the notebook."""
    runs = {**RUNS, **(runs or {})}
    _, _, run, show, check, _ = MOVIES[name]
    return [("imports", IMPORTS.strip("\n")), ("setup", SETUP.strip("\n")),
            ("knobs", _knobs(name, runs).strip("\n")), ("run", run.strip("\n")), ("show", show.strip("\n")),
            ("check", check.strip("\n"))]


def build(runs=None):
    """The notebook; ``runs`` overrides RUNS (e.g. short runs for a smoke test)."""
    runs = {**RUNS, **(runs or {})}
    cells = [
        md(INTRO.replace("@COLAB_URL@", COLAB_URL).replace("@CLIMT_FV_REPO@", CLIMT_FV_REPO)),
        code(INSTALL, form=True),
        code(IMPORTS),
        code(SETUP, form=True),
    ]
    for name, (expect, _, run, show, check, differ) in MOVIES.items():
        cells += [md(expect), code(_knobs(name, runs)), code(run), code(show), code(check), md(differ)]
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
