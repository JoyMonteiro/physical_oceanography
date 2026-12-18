"""Generate notebooks/02_waves.ipynb (free waves of the LCS model, McCreary & Shetye Ch. 7–8).

    python notebooks/build_02_waves.py

Edit this file, not the notebook: the notebook is regenerated from it. The model (one vertical mode
of the book's linear continuously stratified model, eq. C.1) lives in climt-fv (``climt_fv.lcs``);
the movies are drawn by ``lcs_movies``. The notebook holds the knobs, the calls to ``run_mode`` and
the movies. ``scripts/standin_timing.py`` runs one movie's cells from this file (``timing_cells``).

Set-up of each movie
--------------------
The captions (book, end of Ch. 7 and Ch. 8) give the initial state, the Coriolis parameter and the
side conditions. They give no basin extents, frame intervals or run lengths; those are read off the
book's text where it says something, and otherwise chosen to show the process. Mode 1 of the
realistic stratification (Table 5.1: c₁ = 2.65 m s⁻¹, H₁ = 1/3.59 km⁻¹ = 279 m) unless the caption
gives c. No mixing (A = A′ = 0) and ν_h = 0 throughout, as in the captions.

| Video | Caption (book)                                     | Our choice and its reason                      |
|-------|----------------------------------------------------|------------------------------------------------|
| 7.1   | bump p₀(1 + cos πr/R)/2, p₀/g = 10 cm, R = 1°,     | basin 80–100°E × 0–20°N (the caption gives     |
|       | centre (90°E, 10°N) = basin midpoint; f const at   | only the midpoint; walls 9° from the rim, so   |
|       | 10°N; closed                                       | the front reaches them in ~4 d and reflects    |
|       |                                                    | inside the run, as the text describes). Grid   |
|       |                                                    | 0.1°, the book's grid for basins < 80° wide:   |
|       |                                                    | at 0.25° d along 10°N is 17–26% off a 0.05°    |
|       |                                                    | run on days 1–3, at 0.1° 3–4% (the bump is 8   |
|       |                                                    | cells across at 0.25°); c/f = 9.4 cells. 20 d, |
|       |                                                    | 6-h frames (front moves 0.5°/frame; ~7         |
|       |                                                    | inertial periods of 2.9 d).                    |
| 7.2b  | via 7.2a: as 7.1 but centre (60°E, 30°N), R = 10°, | basin 15–80°E × 18–42°N: θ₀ = 30°N mid-basin   |
|       | f const at 30°N, open E and W (App. C); 7.2b:      | (App. C); walls 2° beyond the bump's rim; 35°  |
|       | mid-latitude β-plane (C.2)                         | of room west of it (the eddy's south-western   |
|       |                                                    | tail reaches ~22°E in two years, Eq. 7.7) and  |
|       |                                                    | 10° east for the eastern-edge waves. Smooth    |
|       |                                                    | sponges: the book's (C.3) on an open west side |
|       |                                                    | warns (it reflects 8% of a 45-d Rossby packet, |
|       |                                                    | gate 3). Grid 1/13°, the coarsest with c/|f| ≥ |
|       |                                                    | 3.1 cells at the 42°N wall (3.12) that divides |
|       |                                                    | L_d and the extents (0.1° has 2.4 and warns).  |
|       |                                                    | 730 d, 5-d frames: two years, which the f⁻²    |
|       |                                                    | lean and the eastern-edge waves need (Joy,     |
|       |                                                    | 2026-12-18: this movie may take long). 1885 ×  |
|       |                                                    | 312 cells with the sponges, 35 770 steps;      |
|       |                                                    | over the driver's budget, which it prints.     |
|       |                                                    | vmax = 2 cm so the weak edge waves show.       |
| 7.4a  | p₀/g = 10 cm, X = cos(πx′/Δx), x_m = 80°, Δx = 10°;| channel 40–140°E × 10–30°N (gate 5 set-up;     |
|       | Y = e^{−(y − 10°)/R}, R = c₁/f = 105 km; u = p/c₁; | 100° wide, the book's 0.25° grid; 20° ≈ 21 R   |
|       | f const at 10°N; cyclic                            | so the north wall plays no part). Grid 0.25°:  |
|       |                                                    | 3.8 cells per c/f, gate 5 bars. 50 d (one lap  |
|       |                                                    | is 100°/(2.06°/d) = 48.6 d), 12-h frames.      |
| 8.3a  | p₀/g = 10.2 cm, x_m = 60°, Δx = 20°, Y = e^{−η²/2},| cyclic channel 10°W–210°E × 20°S–20°N, wider   |
|       | η = y/R₀, R₀ = 351 km; u = p/c₁; equatorial β;     | than the book's video window, so that in 60 d  |
|       | cyclic                                             | neither the Kelvin packet (leading edge 194°E) |
|       |                                                    | nor the 8.3b Rossby packet (c/3, leading edge  |
|       |                                                    | 9°E) wraps; only 8.3b's weak gravity waves do. |
|       |                                                    | The window, ~20–120°E, is inferred from the    |
|       |                                                    | 8.3b text (Kelvin packet leaves the east edge  |
|       |                                                    | by the end of January, Rossby packet the west  |
|       |                                                    | edge near the end of February, if the clock    |
|       |                                                    | starts on 1 January). R₀ = 340 km in the model |
|       |                                                    | (351 km would need c = 2.81 m s⁻¹). Grid 0.25° |
|       |                                                    | (12.2 cells per R₀, gate 5 bars). 60 d, daily. |
| 8.1a  | j = 1 Rossby (8.12), P = 45 d, k = k⁽¹⁾ (15.3b),   | cyclic 0–180°E × 20°S–20°N: the 100° packet    |
|       | x_m = 90°, Δx = 100°, c = 2.64 m s⁻¹, p₀/g = 10 cm;| with 40° of open water each side. Grid 0.25°   |
|       | equatorial β; cyclic                               | (gate 6 bars). 120 d (c_g = −0.42°/d: the      |
|       |                                                    | packet moves 51°), daily frames. Sponge knob   |
|       |                                                    | "smooth" if a side is opened (ruling: the book |
|       |                                                    | sponge reflects 8% of this packet).            |
| 8.2a  | Yanai (8.25), P = 15 d, k from (8.24), x_m = 30°,  | cyclic 30°W–150°E × 20°S–20°N: the packet      |
|       | Δx = 60°, c = 2.64 m s⁻¹, p₀/g = 10 cm; equatorial | starts west of centre and moves east at        |
|       | β; cyclic                                          | 0.57°/d. Amplitude from (8.25), not the        |
|       |                                                    | caption's formula (inconsistent with 8.25).    |
|       |                                                    | Grid 0.25° (gate 6 bars). 90 d, daily frames.  |

All defaults raise no regime warnings (``Domain.regime_warnings``). All but 7.2b stay under the
driver's cell-step budget; 7.2b runs two years by design and the driver's budget warning is expected.
Grids against the Task 8 bars (tests/test_lcs_wave_gates.py in climt-fv): the bars are 1.5× the 0.25°
errors, so 0.25° is the coarsest grid within them for 7.4a and the three equatorial movies; 7.1 uses
the book's finer grid for its 1° bump, and 7.2b needs a finer grid because of its poleward wall.

Stand-in Colab times (2 threads, 2× the wall time of the run and show cells): run
``python scripts/standin_timing.py notebooks/build_02_waves.py <movie>``. Every default except 7.2b is
under the 300-s budget; 7.2b takes about half an hour (measured 33 min, the 7.2b prose says so).
"""

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

CLIMT_FV_REPO = "https://github.com/CliMT/climt-fv"
CLIMT_FV_INSTALL = f"climt-fv[jax] @ git+{CLIMT_FV_REPO}@v0.2.0"
LCS_MOVIES_INSTALL = ("lcs-movies @ git+https://github.com/JoyMonteiro/physical_oceanography"
                      "@lcs-movies-v0.1.0")

REPO = "JoyMonteiro/physical_oceanography"
NOTEBOOK = "notebooks/02_waves.ipynb"
COLAB_URL = f"https://colab.research.google.com/github/{REPO}/blob/main/{NOTEBOOK}"

OUT = Path(__file__).resolve().parent / "02_waves.ipynb"

# Run lengths and frame intervals (days) of each movie; see the table above.
RUNS = {
    "7.1": (20, 0.25),
    "7.2b": (730, 5.0),
    "7.4a": (50, 0.5),
    "8.3a": (60, 1.0),
    "8.1a": (120, 1.0),
    "8.2a": (90, 1.0),
}


def md(text):
    return new_markdown_cell(text.strip("\n"))


def code(text, form=False):
    cell = new_code_cell(text.strip("\n"))
    if form:  # Colab shows only the #@title line until the cell is opened
        cell.metadata["cellView"] = "form"
    return cell


INTRO = r"""
# Waves in the ocean: McCreary & Shetye, Chapters 7–8

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](@COLAB_URL@)

McCreary & Shetye (*Observations and dynamics of circulations in the North Indian Ocean*) explain each
wave with an analytic solution and then with a movie of a numerical solution. Here you run six of those
movies yourself and change what the book changes between related videos.

The model is one vertical mode $n$ of the book's linear, continuously stratified (LCS) model (Appendix C,
eq. C.1), with no wind and no mixing:

$$\frac{\partial u_n}{\partial t} - f v_n + \frac{\partial p_n}{\partial x} = \nu_h\nabla^2 u_n,\qquad
\frac{\partial v_n}{\partial t} + f u_n + \frac{\partial p_n}{\partial y} = \nu_h\nabla^2 v_n,\qquad
\frac{1}{c_n^2}\frac{\partial p_n}{\partial t} + \frac{\partial u_n}{\partial x}
+ \frac{\partial v_n}{\partial y} = 0 .$$

$p_n$ is the mode's pressure, $c_n$ its wave speed, and the movies show its sea level $d_n = p_n/g$ (colours,
cm) and currents $(u_n, v_n)$ (arrows). All runs use mode 1 of the book's realistic stratification
(Table 5.1: $c_1 = 2.65$ m s⁻¹). As in the book, the plane is Cartesian with $x = R_e\lambda$, $y = R_e\phi$, and
$f$ is constant, a mid-latitude β-plane $f = f_0 + \beta_0 (y - y_0)$ (C.2), or the equatorial β-plane
$f = \beta y$. Each run starts from a state the book specifies and then evolves freely.
The model is [climt-fv](@CLIMT_FV_REPO@) (`climt_fv.lcs`).

**How to use it.** Each movie has one cell of knobs (marked `# ---- knobs ----`). Run the cells in order;
change a knob and rerun that movie's cells. Before each run the notebook prints any *regime warning*: a
warning that the grid no longer resolves the waves well enough for the wave speeds and decay scales to
be within the measured error bars of the model's validation tests.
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

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # the model runs on the CPU in 64-bit floats
import jax  # noqa: E402  (after JAX_PLATFORMS is set)

jax.config.update("jax_enable_x64", True)

from climt_fv.lcs import (  # noqa: E402
    BETA_EQ,
    MODE1,
    OMEGA,
    RE,
    Domain,
    Mode,
    ModeRun,
    book_frame,
    coastal_kelvin,
    cosine_bump,
    equatorial_kelvin,
    estimate,
    group_velocity,
    k_of_omega,
    rossby_packet,
    run_mode,
    yanai_k,
    yanai_packet,
)

from lcs_movies import sea_level_movie, show  # noqa: E402

print(MODE1)  # mode 1 of Table 5.1: c (m/s), H (m), no mixing
"""

SETUP = r'''
#@title Setup: run helper (run this cell; you do not need to read it) { display-mode: "form" }
DAY = 86400.0
KM_PER_DEG = RE * math.pi / 180.0 / 1e3   # the book's Cartesian plane: 111.2 km per degree


def run_movie(domain, mode, initial, nu_h, days, frame_days):
    """Print the regime warnings and the cost of this set-up, then run it (``run_mode``).
    The returned run starts with the initial state as its first frame (t = 0)."""
    msgs = domain.regime_warnings(mode, nu_h)
    for m in msgs:
        print("REGIME WARNING:", m)
    if not msgs:
        print("No regime warnings: the grid resolves this set-up within the validated error bars.")
    n_frames = max(1, round(days / frame_days))
    est = estimate(domain, [mode], nu_h, frame_days * DAY, n_frames)
    pp = domain.params(mode, nu_h)
    steps = est["steps"][0]
    print(f"{pp.nx} × {pp.ny} cells (sponges included), {steps} steps of "
          f"{n_frames * frame_days * 24 / steps:.2f} h, {n_frames} frames over {n_frames * frame_days:g} days ...")
    t0 = time.perf_counter()
    run = run_mode(domain, mode, initial, nu_h=nu_h, frame_interval=frame_days * DAY, n_frames=n_frames)
    print(f"... done in {time.perf_counter() - t0:.0f} s (compilation included)")
    first = book_frame(domain, mode)(initial)   # the initial state, as run_mode stores frames
    frames = {k: np.concatenate([np.asarray(first[k])[None], v]) for k, v in run.frames[0].items()}
    return ModeRun(t=np.concatenate([[0.0], run.t]), frames=[frames], dt=run.dt,
                   steps_per_frame=run.steps_per_frame)
'''

# ----------------------------------------------------------------- Video 7.1

V71_EXPECT = r"""
## Video 7.1: gravity waves and geostrophic adjustment

A small bump of sea level, $p(x, y, 0) = p_0(1 + \cos \pi r/R)/2$ for $r < R$ with $p_0/g = 10$ cm and
$R = 1°$, is released at rest in the middle of a closed basin where $f$ is constant (its value at 10°N).
The deformation radius is $c_1/f \approx 105$ km, about 1°.

**What do you expect?** How fast does the leading edge of the disturbance spread, and does the shortest or
the longest wave lead? Once the gravity waves have gone, is anything left behind at the centre, and which
way does it turn?
"""

V71_KNOBS = """
# ---- knobs: Video 7.1 ----
R_deg = 1.0           # bump radius R (degrees); Video 7.2a uses 10
coriolis = "f"        # "f": f constant at mid-basin (10°N); "beta": mid-latitude β-plane (C.2)
open_west = open_east = False   # closed basin, as in the book
sponge = "smooth"     # damper on an open side: "smooth" or "book" (C.3)
c = MODE1.c           # mode speed cₙ (m/s); try a higher mode, e.g. c₂ = 1.67
nu_h = 0.0            # horizontal viscosity ν_h (m²/s)
res = 0.1             # grid step (degrees); 0.1° is the book's grid for this basin. At 0.25° the 1° bump is
                      # 8 cells across and d is 17–26% off a 0.05° run on days 1–3, with no warning
days, frame_days = {days}, {frame}   # run length and time between frames (days)
"""

V71_RUN = """
domain71 = Domain(80, 100, 0, 20, res, coriolis, open_west=open_west, open_east=open_east, sponge=sponge)
mode71 = Mode(c, MODE1.H)
f10 = 2 * OMEGA * math.sin(math.radians(10))
print(f"c = {c} m/s = {c * DAY / 1e3 / KM_PER_DEG:.2f}°/day; c/f = {c / f10 / 1e3:.0f} km; "
      f"inertial period 2π/f = {2 * math.pi / f10 / DAY:.2f} days")
run71 = run_movie(domain71, mode71, cosine_bump(domain71, mode71, 90, 10, R_deg),
                  nu_h, days, frame_days)
"""

V71_SHOW = """
show(sea_level_movie(run71, domain71, vmax=3.0,   # colour scale ±3 cm: the 10-cm bump at t = 0 saturates it
                    title="Video 7.1: a small bump on an f-plane (10°N)"))
"""

V71_DIFFER = r"""
**How does it differ?** Did the front move at about $c_1 = 2.06°$/day, and did the long waves trail
behind the short ones? Look at the centre after the waves have reflected off the walls: is there an
anticyclone? Now set `R_deg = 10` (much larger than $c_1/f$): how much of the bump is radiated away as
gravity waves this time, and how much stays as a geostrophic eddy? (That is Video 7.2a, which the book
runs at 30°N.)
"""

# ----------------------------------------------------------------- Video 7.2b

V72B_EXPECT = r"""
## Video 7.2b: a large bump on the β-plane: adjustment, then Rossby waves

The bump now has $R = 10°$ and sits at (60°E, 30°N), with open eastern and western boundaries (Video 7.2a)
and $f$ given by the mid-latitude β-plane (C.2) centred on 30°N. Long Rossby waves are nearly
non-dispersive, with speed $c_r = -\beta c_1^2/f^2$ (7.7): about 2.6 cm/s at 30°N.

The run is two years long, because the eddy moves slowly. **This movie takes about half an hour in
Colab** (measured on a 2-core laptop standing in for Colab). The run cell prints a warning that the run
is over the 5-minute budget; that is expected here. Start it and read on.

**What do you expect?** After the gravity waves have left, which way does the geostrophic eddy move, and
how far in the run? Does its southern edge move at the same speed as its northern edge?

*Note.* The open sides use the book's "smoothed" damper (`sponge = "smooth"`, Appendix C). For 7.2a/b the
book used its standard damper (C.3, `sponge = "book"`). On an open western side that one reflects about 8%
of an intraseasonal Rossby wave (climt-fv's validation tests), so the notebook warns about it.
"""

V72B_KNOBS = """
# ---- knobs: Video 7.2b ----
R_deg = 10.0          # bump radius R (degrees); Video 7.1 uses 1
coriolis = "beta"     # "beta": mid-latitude β-plane about 30°N (C.2); Video 7.2a: "f" (f at 30°N)
open_west = open_east = True    # open sides, damped in a sponge outside the plotted basin
sponge = "smooth"     # "smooth" (Appendix C's smoothed damper) or "book" (C.3, what the book used here)
c = MODE1.c           # mode speed cₙ (m/s)
nu_h = 0.0            # horizontal viscosity ν_h (m²/s)
res = 1 / 13          # grid step (degrees): resolves c/|f| at the northern wall (42°N)
days, frame_days = {days}, {frame}   # run length and time between frames (days)
vmax = 2.0            # colour range ±vmax (cm): the 10-cm core saturates so the weak waves on the eddy's
                      # eastern edge show; None shows the full range
"""

V72B_RUN = """
domain72 = Domain(15, 80, 18, 42, res, coriolis, open_west=open_west, open_east=open_east, sponge=sponge)
mode72 = Mode(c, MODE1.H)
f0 = 2 * OMEGA * math.sin(math.radians(30))
beta0 = 2 * OMEGA * math.cos(math.radians(30)) / RE
for lat in (20, 30, 40):
    f = f0 + beta0 * (lat - 30) * KM_PER_DEG * 1e3     # the model's β-plane f
    cr = beta0 * c**2 / f**2
    print(f"{lat}°N: long Rossby speed βc²/f² = {100 * cr:.1f} cm/s = {cr * DAY * days / 1e3 / KM_PER_DEG:.1f}° "
          f"in {days} days")
run72 = run_movie(domain72, mode72, cosine_bump(domain72, mode72, 60, 30, R_deg), nu_h, days, frame_days)
"""

V72B_SHOW = """
show(sea_level_movie(run72, domain72, vmax=vmax, title="Video 7.2b: a large bump on the mid-latitude β-plane"))
"""

V72B_DIFFER = r"""
**How does it differ?** Compare the drift with the printed speeds. Does the southern edge of the eddy move
west faster than its northern edge, and what shape does that give the eddy? Compare it with the book's
description (§7.1.5). As time goes on, a band of low sea level, and east of it a weaker high, form along
the eddy's eastern edge: slower, dispersive Rossby waves, which the long waves leave behind. The colours
stop at ±2 cm (`vmax`) so that these bands show; set `vmax = None` to see how weak they are next to the
eddy. Set `coriolis = "f"` for Video 7.2a: does the eddy still move? There the eddy stays put, so a short
run shows it: set `days = 120` as well (the full two years would take another half hour).
The 5-day frames are too far apart to show gravity waves: their periods are shorter than the inertial
period, which is 18–38 hours between the walls. To see the book's southward-moving gravity-wave packet,
rerun with `days, frame_days = 6, 0.125` (and `vmax = None`).
"""

# ----------------------------------------------------------------- Video 7.4a

V74A_EXPECT = r"""
## Video 7.4a: a coastal Kelvin wave

A packet $p = p_0 X(x) e^{-(y - y_s)/R}$, $u = p/c_1$ sits on the southern wall $y_s$ (10°N) of a cyclic
channel with $f$ constant: $X = \cos(\pi x'/\Delta x)$ for $|x'| < \Delta x/2$, $\Delta x = 10°$, centred at 80°E,
and $R = c_1/f = 105$ km, the offshore structure of a Kelvin wave (7.22).

**What do you expect?** Which way does the packet go, how fast, and does it change shape?
"""

V74A_KNOBS = """
# ---- knobs: Video 7.4a ----
with_u = True         # start with u = p/c₁ (a pure Kelvin wave); Video 7.4b: False (pressure only)
dlon = 10.0           # packet width Δx (degrees); Video 7.4c: 5
periodic = True       # cyclic channel; Video 7.4d: False (a closed basin)
c = MODE1.c           # mode speed cₙ (m/s)
nu_h = 0.0            # horizontal viscosity ν_h (m²/s)
res = 0.25            # grid step (degrees); the book's grid for a basin ≥ 80° wide
days, frame_days = {days}, {frame}   # run length and time between frames (days)
"""

V74A_RUN = """
domain74 = Domain(40, 140, 10, 30, res, "f", lat0=10, periodic_x=periodic)
mode74 = Mode(c, MODE1.H)
f10 = 2 * OMEGA * math.sin(math.radians(10))
print(f"c = {c} m/s = {c * DAY / 1e3 / KM_PER_DEG:.2f}°/day: once around the 100° channel in "
      f"{100 * KM_PER_DEG * 1e3 / c / DAY:.1f} days; R = c/f = {c / f10 / 1e3:.0f} km")
run74 = run_movie(domain74, mode74, coastal_kelvin(domain74, mode74, 80, dlon, with_u=with_u),
                  nu_h, days, frame_days)
"""

V74A_SHOW = """
show(sea_level_movie(run74, domain74, title="Video 7.4a: a coastal Kelvin wave (f-plane, 10°N)"))
"""

V74A_DIFFER = r"""
**How does it differ?** Is the coast on the wave's right? Did the packet come back to 80°E after one lap
time? Look behind the packet for a weak tail of short waves: the book explains it as numerical error from the
kinks at the packet's edges. Make it sharper with `dlon = 5` (Video 7.4c). Set `with_u = False`
(Video 7.4b): what else is in the initial state besides a Kelvin wave? Set `periodic = False` (Video 7.4d):
what happens at the corners?
"""

# ----------------------------------------------------------------- Video 8.3a

V83A_EXPECT = r"""
## Video 8.3a: the equatorial Kelvin wave

On the equatorial β-plane $f = \beta y$ a Kelvin packet (8.31) is $p = p_0 X(x) e^{-\eta^2/2}$, $u = p/c_1$,
$v = 0$, with $\eta = y/R_0$ and the equatorial radius $R_0 = (c_1/\beta)^{1/2}$; here $p_0/g = 10.2$ cm,
$\Delta x = 20°$ at 60°E, in a cyclic channel 10°W–210°E. The book's video shows about 20–120°E; the
channel here is wider so that neither the Kelvin packet nor (with `with_u = False`) the Rossby packet
wraps around in 60 days. Only the fast, weak gravity waves of Video 8.3b do (a few mm, from about day 30).

**What do you expect?** Which way does it go, how fast, and how wide is it across the equator?
"""

V83A_KNOBS = """
# ---- knobs: Video 8.3a ----
with_u = True         # start with u = p/c₁; Video 8.3b: False (pressure only)
dlon = 20.0           # packet width Δx (degrees)
c = MODE1.c           # mode speed cₙ (m/s); R₀ = (c/β)^½ shrinks for higher modes
nu_h = 0.0            # horizontal viscosity ν_h (m²/s)
res = 0.25            # grid step (degrees)
days, frame_days = {days}, {frame}   # run length and time between frames (days)
"""

V83A_RUN = """
domain83 = Domain(-10, 210, -20, 20, res, "equatorial", periodic_x=True)
mode83 = Mode(c, MODE1.H)
print(f"R₀ = (c/β)^½ = {math.sqrt(c / BETA_EQ) / 1e3:.0f} km = {math.sqrt(c / BETA_EQ) / 1e3 / KM_PER_DEG:.1f}°; "
      f"c = {c * DAY / 1e3 / KM_PER_DEG:.2f}°/day")
run83 = run_movie(domain83, mode83, equatorial_kelvin(domain83, mode83, 60, dlon, with_u=with_u),
                  nu_h, days, frame_days)
"""

V83A_SHOW = """
show(sea_level_movie(run83, domain83, title="Video 8.3a: an equatorial Kelvin wave"))
"""

V83A_DIFFER = r"""
**How does it differ?** Compare the packet's speed and its half-width with $c_1$ and $R_0$. (The caption
says $R_0 = 351$ km; with the book's own $c_1$ and β it is 340 km.) Does a tail of short waves form
behind it, as in Video 7.4a? Set `with_u = False` (Video 8.3b): which waves leave westward, and how much
slower are they?
"""

# ----------------------------------------------------------------- Video 8.1a

V81A_EXPECT = r"""
## Video 8.1a: a packet of long equatorial Rossby waves

The packet is a $j = 1$ Rossby wave (8.12) of period $P = 45$ days with the long-wave wavenumber
$k = k^{(1)}$ (15.3b), times a broad envelope $X(x) = \cos(\pi x'/\Delta x)$, $\Delta x = 100°$, centred at
90°E, in a cyclic ocean ($c = 2.64$ m s⁻¹, as in the caption). The amplitude coefficient is $p_0/g = 10$ cm;
the sea level itself peaks near 2 cm, because the meridional structure of $p$ peaks well below 1.

**What do you expect?** Which way do the crests move, and which way does the packet move? Is the sea level
symmetric about the equator?
"""

V81A_KNOBS = """
# ---- knobs: Video 8.1a ----
P_days = 45.0         # wave period P (days); Video 8.1c: a long period (e.g. 180), 8.1d: 31.94
branch = "long"       # "long": k = k⁽¹⁾ (westward group velocity); Video 8.1b: "short" (k⁽²⁾)
j = 1                 # meridional mode number; Video 8.1e: 2 (with a long P)
dlon = 100.0          # envelope width Δx (degrees); Video 8.1c: 80
periodic = True       # cyclic ocean, as in the book; False: open sides with sponges
sponge = "smooth"     # damper if the sides are open: "smooth" or "book" (C.3)
c = 2.64              # mode speed cₙ (m/s), the caption's value
nu_h = 0.0            # horizontal viscosity ν_h (m²/s)
res = 0.25            # grid step (degrees)
days, frame_days = {days}, {frame}   # run length and time between frames (days)
"""

V81A_RUN = """
domain81 = Domain(0, 180, -20, 20, res, "equatorial", periodic_x=periodic,
                  open_west=not periodic, open_east=not periodic, sponge=sponge)
mode81 = Mode(c, MODE1.H)
omega = 2 * math.pi / (P_days * DAY)
k = k_of_omega(omega, j, c, BETA_EQ, branch)
cg = group_velocity(omega, k, j, c, BETA_EQ)
print(f"wavelength {2 * math.pi / abs(k) / 1e3 / KM_PER_DEG:.1f}°, phase speed ω/k = {omega / k:.2f} m/s, "
      f"group speed c_g = {cg:.2f} m/s = {cg * DAY / 1e3 / KM_PER_DEG:.2f}°/day")
run81 = run_movie(domain81, mode81, rossby_packet(domain81, mode81, P_days, 90, dlon, j=j, branch=branch),
                  nu_h, days, frame_days)
"""

V81A_SHOW = """
show(sea_level_movie(run81, domain81, title=f"Video 8.1a: a j = {j} Rossby packet, P = {P_days:g} days"))
"""

V81A_DIFFER = r"""
**How does it differ?** Did the crests move west at the phase speed and the packet at the slower group
speed? The packet spreads: which wavelengths run ahead of it to the west? The fast flicker is inertial
oscillations, set off because the packet starts abruptly (book Ch. 10). Compare the meridional structure
with the book's Fig. 8.2: $v$ follows $\phi_1$, $u$ follows $\Phi_1^-$ and $p/c$ follows $\Phi_1^+$ (8.12b). (The
figure's top-right panel is the 31.9-day wave at the top of the $j = 1$ curve in Fig. 8.3, although its label
reads 32.9 days.) Try `branch = "short"` (8.1b): which way does that packet go? Try `P_days = 31.94` (8.1d),
where the group velocity is zero, and a long period such as `P_days = 180` with `dlon = 80` (8.1c), where the
waves are nearly non-dispersive.
"""

# ----------------------------------------------------------------- Video 8.2a

V82A_EXPECT = r"""
## Video 8.2a: a packet of Yanai (mixed Rossby-gravity) waves

The packet is a Yanai wave (8.25) of period $P = 15$ days, with $k$ from (8.24), times an envelope with
$\Delta x = 60°$ centred at 30°E, in a cyclic ocean ($c = 2.64$ m s⁻¹). Its $v$ peaks on the equator; its $u$ and
$p$ are antisymmetric about it.

*Note on the amplitude.* The caption writes $p_0/g = (\sigma_0/\sigma)\,c\mathcal{V}_0/(\sqrt{2}g) = 10$ cm,
but (8.25) gives $u_0 = i(\sigma/\sigma_0)\mathcal{V}_0\phi_1/\sqrt{2}$ and $p_0 = c u_0$, so
$p_0/g = (\sigma/\sigma_0)\,c\mathcal{V}_0/(\sqrt{2}g)$. The two differ by $(\sigma_0/\sigma)^2 \approx 2.6$ at
$P = 15$ days. We follow (8.25) with $p_0/g = 10$ cm; the model is linear, so only the colour scale changes.

**What do you expect?** At $P = 15$ days, $\sigma < \sigma_0 = (\beta c)^{1/2}$ (a period of 9.3 days). Which way
do the crests move, and which way does the packet move?
"""

V82A_KNOBS = """
# ---- knobs: Video 8.2a ----
P_days = 15.0         # wave period P (days); Video 8.2b: 6; Video 8.2c: 9.37 (with lon_m = 50, dlon = 100)
lon_m = 30.0          # packet centre x_m (°E)
dlon = 60.0           # envelope width Δx (degrees)
c = 2.64              # mode speed cₙ (m/s), the caption's value
nu_h = 0.0            # horizontal viscosity ν_h (m²/s)
res = 0.25            # grid step (degrees)
days, frame_days = {days}, {frame}   # run length and time between frames (days)
"""

V82A_RUN = """
domain82 = Domain(-30, 150, -20, 20, res, "equatorial", periodic_x=True)
mode82 = Mode(c, MODE1.H)
omega = 2 * math.pi / (P_days * DAY)
k = yanai_k(omega, c, BETA_EQ)
cg = group_velocity(omega, k, 0, c, BETA_EQ)
print(f"σ/σ₀ = {omega / math.sqrt(BETA_EQ * c):.2f}; wavelength {2 * math.pi / abs(k) / 1e3 / KM_PER_DEG:.1f}°, "
      f"phase speed ω/k = {omega / k:.2f} m/s, group speed c_g = {cg:.2f} m/s = {cg * DAY / 1e3 / KM_PER_DEG:.2f}°/day")
run82 = run_movie(domain82, mode82, yanai_packet(domain82, mode82, P_days, lon_m, dlon), nu_h, days, frame_days)
"""

V82A_SHOW = """
show(sea_level_movie(run82, domain82, title=f"Video 8.2a: a Yanai packet, P = {P_days:g} days"))
"""

V82A_DIFFER = r"""
**How does it differ?** Did the crests go west while the packet went east? Watch $v$ (the arrows across
the equator) flip sign as each crest passes. Try `P_days = 6` (8.2b): which way do the crests go now? And
`P_days = 9.37, lon_m = 50, dlon = 100` (8.2c), where $k \approx 0$: what do the arrows do?
"""

MOVIES = {
    "7.1": (V71_EXPECT, V71_KNOBS, V71_RUN, V71_SHOW, V71_DIFFER),
    "7.2b": (V72B_EXPECT, V72B_KNOBS, V72B_RUN, V72B_SHOW, V72B_DIFFER),
    "7.4a": (V74A_EXPECT, V74A_KNOBS, V74A_RUN, V74A_SHOW, V74A_DIFFER),
    "8.3a": (V83A_EXPECT, V83A_KNOBS, V83A_RUN, V83A_SHOW, V83A_DIFFER),
    "8.1a": (V81A_EXPECT, V81A_KNOBS, V81A_RUN, V81A_SHOW, V81A_DIFFER),
    "8.2a": (V82A_EXPECT, V82A_KNOBS, V82A_RUN, V82A_SHOW, V82A_DIFFER),
}


def _knobs(name, runs):
    days, frame = runs[name]
    return MOVIES[name][1].format(days=days, frame=frame)


def timing_cells(name, runs=None):
    """(label, code) of the cells a stand-in timing of movie ``name`` runs: the imports, the setup
    cell and the movie's knob, run and show cells, as they appear in the notebook."""
    runs = {**RUNS, **(runs or {})}
    _, _, run, show, _ = MOVIES[name]
    return [("imports", IMPORTS.strip("\n")), ("setup", SETUP.strip("\n")),
            ("knobs", _knobs(name, runs).strip("\n")), ("run", run.strip("\n")), ("show", show.strip("\n"))]


def build(runs=None):
    """The notebook; ``runs`` overrides RUNS (e.g. short runs for a smoke test)."""
    runs = {**RUNS, **(runs or {})}
    cells = [
        md(INTRO.replace("@COLAB_URL@", COLAB_URL).replace("@CLIMT_FV_REPO@", CLIMT_FV_REPO)),
        code(INSTALL, form=True),
        code(IMPORTS),
        code(SETUP, form=True),
    ]
    for name, (expect, _, run, show, differ) in MOVIES.items():
        cells += [md(expect), code(_knobs(name, runs)), code(run), code(show), md(differ)]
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
