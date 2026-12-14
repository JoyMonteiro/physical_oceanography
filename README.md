# Physical oceanography notebooks

Teaching notebooks for a physical oceanography class. Each runs in Google Colab from the link below; nothing
needs to be installed locally.

## 01 — Wind-driven gyres

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JoyMonteiro/physical_oceanography/blob/main/notebooks/01_wind_driven_gyre.ipynb)

[`notebooks/01_wind_driven_gyre.ipynb`](notebooks/01_wind_driven_gyre.ipynb) drives a thermocline layer
(H = 500 m, reduced gravity g′ = 0.02 m s⁻²) in a 2000 km square basin on a β-plane with a wind stress
τ_x = −τ₀ cos(πy/L), and runs five experiments from rest: the spin-up of a linear Stommel gyre (Rossby waves
crossing the basin, the interior against Sverdrup), Stommel's drag-controlled boundary current, Munk's
viscous boundary current (no-slip and free-slip walls), the gyre without β, and the nonlinear gyre.
Each experiment is a parameter cell, a run, plots and two short prompts; notation follows Vallis (2017), ch. 19.

The model is the rotating shallow-water core of [climt-fv](https://github.com/CliMT/climt-fv), run with JAX on
the CPU. The notebook pins climt-fv at tag **`<tag>`** (its first cell installs
`git+https://github.com/<CliMT org>/climt-fv@<tag>`). Each experiment runs from rest to a near-steady gyre in
about 20–30 s on a laptop CPU; Colab's CPU is slower.

The notebook is generated: edit [`notebooks/build_01_wind_driven_gyre.py`](notebooks/build_01_wind_driven_gyre.py)
and run `python notebooks/build_01_wind_driven_gyre.py`, not the `.ipynb`. The climt-fv install URL is the
constant `CLIMT_FV_INSTALL` at the top of that script.
