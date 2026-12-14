"""Generate notebooks/01_wind_driven_gyre.ipynb (the wind-driven gyre notebook).

    python notebooks/build_01_wind_driven_gyre.py

Edit this file, not the notebook: the notebook is regenerated from it. The
model (rotating shallow water on a C grid) lives in climt-fv; the notebook
holds parameters, calls to ``run`` and plots. Notation follows Vallis (2017),
ch. 19: u = −∂ψ/∂y, v = ∂ψ/∂x, δ_S = r/β, δ_M = (A/β)^{1/3}, δ_I = (U/β)^{1/2}.
"""

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

# The climt-fv repository and release tag the notebook installs.
CLIMT_FV_REPO = "https://github.com/CliMT/climt-fv"
CLIMT_FV_TAG = "v0.1.0"
CLIMT_FV_INSTALL = f"climt-fv[jax] @ git+{CLIMT_FV_REPO}@{CLIMT_FV_TAG}"  # the jax extra installs JAX

# Run lengths (years): the shortest run whose ψ is within 2.2% of a 9-year run's,
# max|ψ − ψ_9y| / max ψ_9y ≤ 0.022 (experiments 1 and 2: within 1% of 7-8 year runs). Residuals:
# exp 3 (Munk, r = 0) 2.2% at 6.0 y (2.9% at 5.6 y), exp 4 (β = 0) 1.7% at 5.5 y (2.5% at 5.0 y),
# exp 5 (nonlinear Munk) 2.0% at 5.6 y. One long Rossby wave crossing is 3.2 years; without drag
# the basin rings for about two crossings, and without β friction alone spins the gyre up.
# Δt ≈ 0.94 h; an idle M3 Pro takes about 0.50 ms per linear and 0.37 ms per nonlinear step.
YEARS = {1: 4.5, 2: 3.5, 3: 6.0, 4: 5.5, 5: 5.6}
TAU0_NONLINEAR = 0.2  # N m⁻²: δ_I = (U/β)^(1/2) ≈ 120 km against δ_M = 100 km; min h ≈ 380 m

REPO = "JoyMonteiro/physical_oceanography"
NOTEBOOK = "notebooks/01_wind_driven_gyre.ipynb"
COLAB_URL = f"https://colab.research.google.com/github/{REPO}/blob/main/{NOTEBOOK}"

OUT = Path(__file__).resolve().parent / "01_wind_driven_gyre.ipynb"


def md(text):
    return new_markdown_cell(text.strip("\n"))


def code(text, form=False):
    cell = new_code_cell(text.strip("\n"))
    if form:  # Colab shows only the #@title line until the cell is opened
        cell.metadata["cellView"] = "form"
    return cell


INTRO = r"""
# Wind-driven ocean gyres

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](@COLAB_URL@)

A single layer of warm water — the thermocline layer, $H = 500$ m thick, with reduced gravity
$g' = 0.02$ m s⁻² — floats on a deep, motionless ocean in a 2000 km × 2000 km basin on a β-plane,
$f = f_0 + \beta (y - L/2)$. A wind stress $\tau_x = -\tau_0 \cos(\pi y / L)$ (easterlies in the south,
westerlies in the north) drives it from rest. The model, [climt-fv](@CLIMT_FV_REPO@),
solves the rotating shallow-water equations

$$\frac{\partial \mathbf{u}}{\partial t} + (f + \zeta)\,\hat{\mathbf{k}} \times \mathbf{u} + \nabla\Big(g' h + \tfrac{1}{2}|\mathbf{u}|^2\Big)
= \frac{\boldsymbol{\tau}}{\rho_0 h} - r\,\mathbf{u} + A \nabla^2 \mathbf{u},
\qquad \frac{\partial h}{\partial t} + \nabla\cdot(h\,\mathbf{u}) = 0,$$

and in its linear form ($h \to H$ in the fluxes and the wind term, no ζ or ½|u|²) gives the Stommel and
Munk gyres. This notebook only sets parameters, runs the model and plots. You will run five experiments:
spin-up from rest, Stommel's drag $r$, Munk's viscosity $A$, no β, and the nonlinear gyre.
Notation follows Vallis (2017), ch. 19: the transport streamfunction $\psi$ (in Sv = 10⁶ m³ s⁻¹) has
$hu = -\partial\psi/\partial y$, $hv = \partial\psi/\partial x$; $\delta_S = r/\beta$, $\delta_M = (A/\beta)^{1/3}$,
$\delta_I = (U/\beta)^{1/2}$.
"""

INSTALL = f"""
#@title Install climt-fv (Colab) {{ display-mode: "form" }}
try:
    import climt_fv  # already installed (or on PYTHONPATH): nothing to do
except ImportError:
    %pip install -q "{CLIMT_FV_INSTALL}"
"""

IMPORTS = """
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")  # the model runs on the CPU in 64-bit floats

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import replace

from climt_fv.shallow_water import (
    SWParams, rest_state, run, max_stable_dt, transport_streamfunction,
    boundary_current_width, analytic_widths, sverdrup_transport, resolution_warnings)

print(SWParams())  # the default parameters every experiment starts from
"""

SETUP = r'''
#@title Setup: run and plotting helpers (run this cell; you do not need to read it) { display-mode: "form" }
import math
import time
from matplotlib.ticker import MaxNLocator

YEAR = 365.25 * 86400.0  # s
SV = 1e6                 # 1 Sverdrup = 10⁶ m³ s⁻¹


def rossby_crossing_years(p):
    """Time for a long Rossby wave (speed β g′H / f₀²) to cross the basin."""
    return p.Lx * p.f0**2 / (p.beta * p.gprime * p.H) / YEAR if p.beta else math.inf


def run_experiment(p, years, n_snapshots=None):
    """Run the model from rest for `years`; print resolution warnings and timings."""
    msgs = resolution_warnings(p)
    for m in msgs:
        print("WARNING:", m)
    if not msgs:
        print("Boundary layers resolved (each width spans at least 3 grid cells).")
    dt = max_stable_dt(p)
    nsteps = max(1, round(years * YEAR / dt))
    save_every = None
    if n_snapshots:
        save_every = max(1, nsteps // n_snapshots)
        nsteps = save_every * n_snapshots
    state0 = rest_state(p, jnp)
    t0 = time.perf_counter()
    jax.block_until_ready(run(state0, p, dt, min(200, nsteps)).state)  # compiles the model for p
    t_compile = time.perf_counter() - t0
    t0 = time.perf_counter()
    result = run(state0, p, dt, nsteps, save_every=save_every)
    jax.block_until_ready(result.state)
    t_run = time.perf_counter() - t0
    crossings = (f" ({nsteps * dt / YEAR / rossby_crossing_years(p):.2f} Rossby crossings)"
                 if p.beta else "")
    print(f"{nsteps} steps of Δt = {dt / 3600:.2f} h = {nsteps * dt / YEAR:.1f} years{crossings}: "
          f"compile {t_compile:.1f} s, run {t_run:.1f} s")
    return result


def _axes_km(p):
    dx, dy = p.Lx / p.nx, p.Ly / p.ny
    x_c = (np.arange(p.nx) + 0.5) * dx / 1e3      # cell centres (h, v)
    x_f = np.arange(p.nx + 1) * dx / 1e3          # cell faces/corners (u, ψ)
    y_c = (np.arange(p.ny) + 0.5) * dy / 1e3
    y_f = np.arange(p.ny + 1) * dy / 1e3
    return x_c, x_f, y_c, y_f


def mid_row(p):
    """Index of the v-row at y = L_y/2."""
    return p.ny // 2


def psi_sv(result, p):
    """Transport streamfunction ψ (Sv) at the cell corners, from the final zonal mass flux."""
    return transport_streamfunction(np.asarray(result.flux[0]), p) / SV


def _sym_levels(field, n=20):
    """Round contour levels, symmetric about 0."""
    lim = float(np.max(np.abs(field))) or 1.0
    return MaxNLocator(nbins=n, symmetric=True).tick_values(-lim, lim)


def plot_gyre(result, p, title=None):
    """ψ (Sv) and the thermocline displacement h − H (m) at the end of the run."""
    x_c, x_f, y_c, y_f = _axes_km(p)
    psi = psi_sv(result, p)
    eta = np.asarray(result.state.h) - p.H
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]
    cf = ax.contourf(x_f, y_f, psi, levels=_sym_levels(psi), cmap="RdBu_r")
    ax.contour(x_f, y_f, psi, levels=_sym_levels(psi, 10), colors="k", linewidths=0.6)
    fig.colorbar(cf, ax=ax, label="ψ (Sv)")
    ax.set_title(f"Transport streamfunction ψ (max {psi.max():.1f} Sv, min {psi.min():.1f} Sv)")
    ax = axes[1]
    cf = ax.contourf(x_c, y_c, eta, levels=_sym_levels(eta), cmap="PuOr_r")
    ax.contour(x_c, y_c, eta, levels=_sym_levels(eta, 10), colors="k", linewidths=0.6)
    fig.colorbar(cf, ax=ax, label="h − H (m), > 0: deeper thermocline")
    ax.set_title(f"Thermocline displacement h − H ({eta.min():.0f} to {eta.max():.0f} m)")
    for ax in axes:
        ax.set_xlabel("x (km)")
        ax.set_ylabel("y (km)")
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def boundary_current_speed(result, p):
    """Largest |v| (m s⁻¹) along y = L_y/2."""
    return float(np.max(np.abs(np.asarray(result.state.v)[mid_row(p)])))


def _km(d):
    return f"{d / 1e3:.0f} km" if math.isfinite(d) else "none"


def plot_boundary_current(results, labels, p, scale=None):
    """v at y = L_y/2 within 700 km of the west wall; analytic widths as 'r--' lines
    and the interior Sverdrup velocity v_S = curl τ/(ρ₀βH) (< 0: southward) as a 'k--' line.

    `p` is one SWParams or a list (one per result). `scale` (optional, one
    factor per result) multiplies v and v_S, e.g. to compare a linear run made with
    another τ₀. For nonlinear runs the inertial width δ_I = (U/β)^(1/2) from
    the run's peak speed U is drawn and printed too."""
    ps = list(p) if isinstance(p, (list, tuple)) else [p] * len(results)
    scale = scale or [1.0] * len(results)
    fig, ax = plt.subplots(figsize=(9, 5))
    drawn, drawn_vs = set(), set()
    for res, label, pp, k in zip(results, labels, ps, scale):
        x_c = _axes_km(pp)[0]
        v = k * np.asarray(res.state.v)[mid_row(pp)]
        near = x_c <= 700
        ax.plot(x_c[near], v[near], "-o", markersize=3, label=label)
        if pp.beta:  # interior Sverdrup flow at y = L/2: V_S / H, V_S = sverdrup_transport / L_x
            v_s = k * sverdrup_transport(pp) / (pp.Lx * pp.H)
            if round(v_s, 6) not in drawn_vs:
                ax.axhline(v_s, color="k", linestyle="--", linewidth=1.2,
                           label=f"interior Sverdrup v = curl τ/(ρ₀βH) = {v_s:.4f} m/s")
                drawn_vs.add(round(v_s, 6))
        U = float(np.max(np.abs(v)))
        w = analytic_widths(pp, U if pp.nonlinear else None)
        text = (f"{label}: peak v = {U:.2f} m/s at x = {x_c[np.argmax(np.abs(v))]:.0f} km; "
                f"δ_S = r/β = {_km(w['stommel'])}, δ_M = (A/β)^⅓ = {_km(w['munk'])}")
        if pp.nonlinear:
            text += f", δ_I = (U/β)^½ = {_km(w['inertial'])}"
        print(text)
        for name, sym in (("stommel", r"$\delta_S$"), ("munk", r"$\delta_M$"), ("inertial", r"$\delta_I$")):
            d = w[name]
            if d is None or not math.isfinite(d) or d > 700e3 or (sym, round(d / 1e3)) in drawn:
                continue
            ax.axvline(d / 1e3, color="r", linestyle="--", linewidth=1.2)
            ax.text(d / 1e3, 0.97 - 0.3 * len(drawn), f"{sym} = {d / 1e3:.0f} km ", color="r",
                    rotation=90, va="top", ha="right", transform=ax.get_xaxis_transform())
            drawn.add((sym, round(d / 1e3)))
    ax.axhline(0.0, color="k", linewidth=0.8)
    ax.set_xlim(0, 700)
    ax.set_xlabel("distance from the western wall x (km)")
    ax.set_ylabel("meridional velocity v at y = L/2 (m s⁻¹)")
    ax.set_title("Western boundary current (model: lines and markers; analytic widths: r--; "
                 "interior Sverdrup v: k--)", fontsize=10)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()


def gyre_centre_km(result, p):
    """(x, y) in km of the maximum of ψ."""
    x_c, x_f, y_c, y_f = _axes_km(p)
    psi = psi_sv(result, p)
    j, i = np.unravel_index(np.argmax(psi), psi.shape)
    return x_f[i], y_f[j]
'''

# ----------------------------------------------------------------- experiment 1

E1_EXPECT = r"""
## Experiment 1: spin-up from rest (linear Stommel gyre)

**What do you expect?** The wind starts at $t = 0$ over a resting ocean. How does the news that a western
boundary current is needed travel west, and how long should it take? (Long Rossby waves move west at
$\beta L_d^2$, with $L_d = \sqrt{g'H}/f_0 \approx 32$ km.)
"""

E1_PARAMS = """
p1 = SWParams(
    A=0.0,          # no lateral viscosity: bottom drag r = 2e-6 s⁻¹ only (Stommel)
    nonlinear=False,
)
years1 = {years1}   # run length (years); one Rossby crossing is printed below
print(f"Long Rossby wave crossing time: {{rossby_crossing_years(p1):.1f}} years")
"""

E1_RUN = """
res1 = run_experiment(p1, years1, n_snapshots=6)
"""

E1_PLOT = r"""
# Snapshots of the thermocline displacement during spin-up
x_c, x_f, y_c, y_f = _axes_km(p1)
snaps_h = np.asarray(res1.snapshots.h) - p1.H
times = np.arange(1, len(snaps_h) + 1) * res1.t / len(snaps_h) / YEAR
levels = _sym_levels(snaps_h)
fig, axes = plt.subplots(2, 3, figsize=(12, 7.5), sharex=True, sharey=True, layout="constrained")
for ax, eta, t in zip(axes.flat, snaps_h, times):
    cf = ax.contourf(x_c, y_c, eta, levels=levels, cmap="PuOr_r")
    ax.set_title(f"t = {t:.2f} years")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
for ax in axes[-1]:
    ax.set_xlabel("x (km)")
for ax in axes[:, 0]:
    ax.set_ylabel("y (km)")
fig.colorbar(cf, ax=axes, label="h − H (m), > 0: deeper thermocline", shrink=0.8)
fig.suptitle("Experiment 1: thermocline displacement during spin-up")
plt.show()

# ψ along y = L/2, integrated from the east wall: ψ(x) = −∫ₓᴸ V dx′, against Sverdrup
dx = p1.Lx / p1.nx
V_mid = p1.H * np.asarray(res1.snapshots.v)[:, mid_row(p1), :]   # linear model: V = H v
psi_mid = -np.concatenate([np.cumsum(V_mid[:, ::-1], axis=1)[:, ::-1] * dx,
                           np.zeros((len(V_mid), 1))], axis=1) / SV
psi_sverdrup = -sverdrup_transport(p1) / SV * (1 - x_f / x_f[-1])   # ψ_S = (L − x)·|curl τ|/(ρ₀β)
fig, ax = plt.subplots(figsize=(9, 5))
colors = plt.cm.viridis(np.linspace(0, 0.9, len(times)))
for psi_t, t, c in zip(psi_mid, times, colors):
    ax.plot(x_f, psi_t, color=c, label=f"model, t = {t:.2f} years")
ax.plot(x_f, psi_sverdrup, "r--", label="Sverdrup: (L − x)·|curl τ|/(ρ₀β)")
ax.set_xlabel("x (km)")
ax.set_ylabel("ψ at y = L/2 (Sv)")
ax.set_title("Transport streamfunction across mid-basin during spin-up")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
fig.tight_layout()
plt.show()

plot_gyre(res1, p1, title="Experiment 1: linear Stommel gyre at the end of the run")
print(f"Western boundary current transport (max ψ at y = L/2): {psi_mid[-1].max():.1f} Sv")
print(f"Sverdrup transport across the basin |sverdrup_transport(p1)|: {abs(sverdrup_transport(p1)) / SV:.1f} Sv")
print(f"Interior friction, r∇²ψ / (β ∂ψ/∂x) = δ_S·π²(L − x)/L², largest at the western edge of the interior "
      f"(x → 0): δ_S·π²/L = {p1.r / p1.beta * math.pi**2 / p1.Lx:.2f}")
"""

E1_DIFFER = r"""
**How does it differ?** Did the thermocline signal move west at about $\beta L_d^2$, arriving after one
Rossby crossing time? The interior $\psi$ stays below the Sverdrup line: which term of the Stommel balance
$\beta\,\partial\psi/\partial x = \mathrm{curl}\,\tau/\rho_0 - r\nabla^2\psi$ is not small in the interior here?
"""

# ----------------------------------------------------------------- experiment 2

E2_EXPECT = r"""
## Experiment 2: Stommel's boundary current

**What do you expect?** Double the drag $r$ of experiment 1. How do the width and the peak speed of the western
boundary current change, and does the transport it carries change? (Textbook Stommel says the transport is the
Sverdrup transport, independent of $r$: does experiment 1's interior friction, $\delta_S\pi^2/L$, which doubles
with $r$, change that?)
"""

E2_PARAMS = """
p2 = replace(p1, r=4e-6)   # twice experiment 1's drag: δ_S = r/β = 200 km (experiment 1: 100 km)
years2 = {years2}          # run length (years)
"""

E2_RUN = """
res2 = run_experiment(p2, years2)
"""

E2_PLOT = """
plot_boundary_current([res1, res2], [f"r = {p1.r:g} s⁻¹ (experiment 1)", f"r = {p2.r:g} s⁻¹"], [p1, p2])
for res, pp in ((res1, p1), (res2, p2)):
    width = boundary_current_width(np.asarray(res.flux[1]), pp)
    print(f"r = {pp.r:g} s⁻¹: measured width ∫v dx / v_max = {width / 1e3:.0f} km, δ_S = r/β = {pp.r / pp.beta / 1e3:.0f} km, "
          f"boundary-current transport {psi_sv(res, pp).max():.1f} Sv")
plot_gyre(res2, p2, title=f"Experiment 2: Stommel gyre with r = {p2.r:g} s⁻¹")
"""

E2_DIFFER = r"""
**How does it differ?** Does the width scale with $\delta_S = r/\beta$? (The measured width $\int_0^{x_0} v\,dx / v_{\max}$,
taken up to the first sign change $x_0$, is trimmed by the southward interior flow, so it sits below $\delta_S$.) Now
halve experiment 1's drag (`r=1e-6`): the code warns that $\delta_S = 50$ km spans only 2.5 grid cells. What does
under-resolution do to the current?
"""

# ----------------------------------------------------------------- experiment 3

E3_EXPECT = r"""
## Experiment 3: Munk's boundary current

**What do you expect?** Replace drag by lateral viscosity: $r = 0$, $A = 2\times10^4$ m² s⁻¹, so
$\delta_M = (A/\beta)^{1/3} = 100$ km. Does the current still peak at the wall when the wall is no-slip
($v = 0$ on the wall)? And when it is free-slip (no stress on the wall)? East of the jet the whole interior flows
south at the Sverdrup velocity: does $v$ settle onto that flow smoothly, or overshoot it?
"""

E3_PARAMS = """
p3 = SWParams(
    r=0.0,            # no bottom drag
    A=2e4,            # lateral viscosity (m² s⁻¹): δ_M = (A/β)^(1/3) = 100 km
    walls="no-slip",  # then try "free-slip"
)
years3 = {years3}     # run length (years): without drag the basin rings for ~2 Rossby crossings (free-slip: longer)
"""

E3_RUN = """
res3 = run_experiment(p3, years3)
runs3 = globals().get("runs3", {})   # every run of this experiment is kept, so the plot compares them
runs3[f"walls = {p3.walls}, A = {p3.A:g} m² s⁻¹, r = {p3.r:g} s⁻¹"] = (res3, p3)
"""

E3_PLOT = """
plot_boundary_current([res for res, _ in runs3.values()], list(runs3), [pp for _, pp in runs3.values()])
plot_gyre(res3, p3, title=f"Experiment 3: Munk gyre, {p3.walls} walls")
"""

E3_DIFFER = r"""
**How does it differ?** The black dashed line is the interior Sverdrup velocity $\mathrm{curl}\,\tau/(\rho_0\beta H)$.
East of the jet all the water flows south, so $v < 0$ alone is not a counter-current: look for where $v$ drops
*below* the dashed line. With $r = 0$, where is that overshoot, in units of $\delta_M$, and how far below the line
does it go? Switch to `walls="free-slip"` and rerun: how do the peak speed, its position and the overshoot change?
Then go back to no-slip and add the drag, `r=2e-6` (the runs are overlaid): does $v$ still drop below the dashed
line? What has the drag done to the boundary layer, and what to the interior flow (recall experiment 1's interior
friction)? A smaller $A$ makes the code warn about δ_M. Each width is checked on its own, so
the δ_M warning appears even when $r$ is large enough to resolve the current, and the δ_S warning even when $A$ is.
"""

# ----------------------------------------------------------------- experiment 4

E4_EXPECT = r"""
## Experiment 4: no β

**What do you expect?** Set $\beta = 0$, so $f = f_0$ everywhere. Is there still a reason for the boundary
current to be on the western side? (The code warns that no western boundary current forms.)
"""

E4_PARAMS = """
p4 = replace(p1, beta=0.0)   # experiment 1's Stommel gyre on an f-plane
years4 = {years4}            # run length (years): without Rossby waves, friction alone sets the spin-up
"""

E4_RUN = """
res4 = run_experiment(p4, years4)
"""

E4_PLOT = """
plot_gyre(res4, p4, title="Experiment 4: no β (f-plane)")
print(f"max ψ: {psi_sv(res4, p4).max():.1f} Sv (experiment 1, with β: {psi_sv(res1, p1).max():.1f} Sv)")
"""

E4_DIFFER = r"""
**How does it differ?** Is the gyre symmetric? With no $\beta v$ term, what balances the wind's vorticity input
$\mathrm{curl}\,\tau/\rho_0$ in the interior? Why did this run need longer to settle than experiment 1?
"""

# ----------------------------------------------------------------- experiment 5

E5_EXPECT = r"""
## Experiment 5: the nonlinear gyre

**What do you expect?** Take experiment 3's Munk gyre, switch on the nonlinear terms and double $\tau_0$. When the
boundary-current speed $U$ makes $\delta_I = (U/\beta)^{1/2}$ comparable to $\delta_M$, where does the current carry
its momentum, and where does the gyre's centre go?
"""

E5_PARAMS = """
# p5 copies p3 as experiment 3 last ran it (walls, r, A): rerun experiment 3 as given for the no-slip, r = 0 gyre.
p5 = replace(p3, nonlinear=True, tau0={tau5})   # experiment 3, nonlinear; raise τ₀ in steps: 0.1, 0.2, 0.3, 0.4
years5 = {years5}                               # run length (years)
"""

E5_RUN = """
res5 = run_experiment(p5, years5)
"""

E5_PLOT = r"""
# The linear gyre scales with τ₀, so experiment 3 times τ₀(5)/τ₀(3) is the linear gyre for this wind.
k = p5.tau0 / p3.tau0
x_c, x_f, y_c, y_f = _axes_km(p5)
psi_lin, psi_nl = k * psi_sv(res3, p3), psi_sv(res5, p5)
levels = MaxNLocator(nbins=12).tick_values(0, max(psi_lin.max(), psi_nl.max()))
fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
for ax, psi, res, pp, name in ((axes[0], psi_lin, res3, p3, "linear (experiment 3 × τ₀ ratio)"),
                               (axes[1], psi_nl, res5, p5, "nonlinear")):
    cf = ax.contourf(x_f, y_f, psi, levels=levels, cmap="Reds", extend="both")
    ax.contour(x_f, y_f, psi, levels=levels, colors="k", linewidths=0.6)
    xc0, yc0 = gyre_centre_km(res, pp)
    ax.plot(xc0, yc0, "kx", markersize=10, markeredgewidth=2)
    ax.axhline(p5.Ly / 2e3, color="k", linestyle=":", linewidth=1)
    ax.set_title(f"ψ, {name}: centre at ({xc0:.0f}, {yc0:.0f}) km")
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
fig.colorbar(cf, ax=axes, label="ψ (Sv)", shrink=0.9)
fig.suptitle(f"Experiment 5: τ₀ = {p5.tau0} N m⁻²")
plt.show()

plot_boundary_current([res3, res5], ["linear (experiment 3 × τ₀ ratio)", "nonlinear"], [p3, p5], scale=[k, 1.0])
plot_gyre(res5, p5, title=f"Experiment 5: nonlinear gyre, τ₀ = {p5.tau0} N m⁻²")
"""

E5_DIFFER = r"""
**How does it differ?** Does the boundary current overshoot northward before it turns east, and how far has the
gyre's centre moved? Raise $\tau_0$ in steps and compare $\delta_I$ with $\delta_M$ each time. Optional: add
`wind="double"` for a double gyre and look for the separating jet.
"""


def build(years=None, tau5=TAU0_NONLINEAR):
    """The notebook; `years` overrides YEARS (e.g. short runs for a smoke test)."""
    years = {**YEARS, **(years or {})}
    cells = [
        md(INTRO.replace("@COLAB_URL@", COLAB_URL).replace("@CLIMT_FV_REPO@", CLIMT_FV_REPO)),
        code(INSTALL, form=True),
        code(IMPORTS),
        code(SETUP, form=True),
        md(E1_EXPECT), code(E1_PARAMS.format(years1=years[1])), code(E1_RUN), code(E1_PLOT), md(E1_DIFFER),
        md(E2_EXPECT), code(E2_PARAMS.format(years2=years[2])), code(E2_RUN), code(E2_PLOT), md(E2_DIFFER),
        md(E3_EXPECT), code(E3_PARAMS.format(years3=years[3])), code(E3_RUN), code(E3_PLOT), md(E3_DIFFER),
        md(E4_EXPECT), code(E4_PARAMS.format(years4=years[4])), code(E4_RUN), code(E4_PLOT), md(E4_DIFFER),
        md(E5_EXPECT), code(E5_PARAMS.format(tau5=tau5, years5=years[5])),
        code(E5_RUN), code(E5_PLOT), md(E5_DIFFER),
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
