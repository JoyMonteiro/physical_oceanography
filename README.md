# Physical oceanography notebooks

Teaching notebooks for a physical oceanography class. Each runs in Google Colab from the link below; nothing
needs to be installed locally.

## 00 — A first look at the ocean's temperature and salinity

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JoyMonteiro/physical_oceanography/blob/main/notebooks/00_first_look.ipynb)

[`notebooks/00_first_look.ipynb`](notebooks/00_first_look.ipynb) asks students to say what they expect and then look.
It has four parts, each used on its own: temperature in the whole ocean; why temperatures and densities at different
depths cannot be compared directly; recognising water by its temperature and salinity; and following the deep water
of the Atlantic. No programming or fluid dynamics is assumed.

The data are the WOCE annual-mean climatology at every whole degree ([`data/woce_small.nc`](data/woce_small.nc),
5 MB, fetched by the notebook if it is missing), cut from the 0.5° original by
[`scripts/make_woce_small.py`](scripts/make_woce_small.py). The notebook installs
[`gsw`](https://teos-10.github.io/GSW-Python/) and `netCDF4` if they are missing.

The notebook is generated: edit [`notebooks/build_00_first_look.py`](notebooks/build_00_first_look.py) and run
`python notebooks/build_00_first_look.py`, not the `.ipynb`.

## 01 — Wind-driven gyres

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JoyMonteiro/physical_oceanography/blob/main/notebooks/01_wind_driven_gyre.ipynb)

[`notebooks/01_wind_driven_gyre.ipynb`](notebooks/01_wind_driven_gyre.ipynb) drives a thermocline layer
(H = 500 m, reduced gravity g′ = 0.02 m s⁻²) in a 2000 km square basin on a β-plane with a wind stress
τ_x = −τ₀ cos(πy/L), and runs five experiments from rest: the spin-up of a linear Stommel gyre (Rossby waves
crossing the basin, the interior against Sverdrup), Stommel's drag-controlled boundary current, Munk's
viscous boundary current (no-slip walls; free-slip is a switch to flip), the gyre without β, and the nonlinear gyre.
Each experiment is a parameter cell, a run, plots and two short prompts; notation follows Vallis (2017), ch. 19.

The model is the rotating shallow-water core of [climt-fv](https://github.com/CliMT/climt-fv), run with JAX on
the CPU. The notebook pins climt-fv at tag **`v0.1.0`** (its first cell installs
`git+https://github.com/CliMT/climt-fv@v0.1.0`). Each experiment runs from rest to a near-steady gyre in
≈16–27 s, measured on an Apple M3 Pro and normalised to an idle machine; Colab timing is pending.

The notebook is generated: edit [`notebooks/build_01_wind_driven_gyre.py`](notebooks/build_01_wind_driven_gyre.py)
and run `python notebooks/build_01_wind_driven_gyre.py`, not the `.ipynb`. The climt-fv install URL is the
constant `CLIMT_FV_INSTALL` at the top of that script.

## 02 — Waves in the ocean

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JoyMonteiro/physical_oceanography/blob/main/notebooks/02_waves.ipynb)

[`notebooks/02_waves.ipynb`](notebooks/02_waves.ipynb) runs six of the wave movies of McCreary & Shetye (*Observations
and dynamics of circulations in the North Indian Ocean*, Chapters 7–8): gravity waves and geostrophic adjustment, a
large bump on the β-plane, a coastal Kelvin wave, and equatorial Kelvin, Rossby and Yanai waves. Students predict, run
each movie, and change what the book changes between related videos. One movie (7.2b) takes about half an hour in Colab.

The model is one vertical mode of the book's linear model, run with climt-fv (tag **`v0.2.0`**); the movies are drawn by
`lcs-movies`, the package in [`src/`](src) (tag `lcs-movies-v0.1.0`). The first cell installs both.

The notebook is generated: edit [`notebooks/build_02_waves.py`](notebooks/build_02_waves.py) and run
`python notebooks/build_02_waves.py`, not the `.ipynb`.

## 03 — Ekman drift and the Yoshida Jet

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JoyMonteiro/physical_oceanography/blob/main/notebooks/03_ekman.ipynb)

[`notebooks/03_ekman.ipynb`](notebooks/03_ekman.ipynb) switches on a wind and runs two movies of the same book (Chapter
10): inertial oscillations and Ekman drift at mid-latitudes, and the Yoshida Jet at the equator. Each run is checked
against the book's analytic solution. The model, the packages and their tags are those of notebook 02.

The notebook is generated: edit [`notebooks/build_03_ekman.py`](notebooks/build_03_ekman.py) and run
`python notebooks/build_03_ekman.py`, not the `.ipynb`.

## 08 — The mixed layer in one column: an energy budget

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JoyMonteiro/physical_oceanography/blob/main/notebooks/08_column_energy_budget.ipynb)

[`notebooks/08_column_energy_budget.ipynb`](notebooks/08_column_energy_budget.ipynb) asks why the winter mixed
layer at 50–60°N is much deeper in the North Atlantic than in the North Pacific. Students run a one-column ocean
for both places, change one thing at a time, and write a prediction before each run. The mixing rule is an energy
budget: the wind supplies stirring energy, and lifting heavier water spends it. A last section, which stands on
its own, balances upwelling and mixing below 1000 m. No fluid dynamics is assumed, and nothing is installed.

The column starts from WOCE annual-mean profiles ([`data/woce_sites.nc`](data/woce_sites.nc), fetched by the
notebook if it is missing). Its monthly heating and wind, and the mixed-layer maps it is compared with, are for 2011
and come from an ocean model whose source is still being traced. They are in `forcing_2011.nc`, which is not in this
repository: the teacher shares it, and the notebook asks for it. Those who have the source files can make it with
[`scripts/extract_column_data.py`](scripts/extract_column_data.py). The notebook is saved without outputs for the same
reason; please keep it that way.

The notebook is generated: edit
[`notebooks/build_08_column_energy_budget.py`](notebooks/build_08_column_energy_budget.py), or the model in
[`notebooks/column_core.py`](notebooks/column_core.py), and run
`python notebooks/build_08_column_energy_budget.py`, not the `.ipynb`.

## 09 — Two models of the mixed layer: energy or shear?

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JoyMonteiro/physical_oceanography/blob/main/notebooks/09_column_pwp.ipynb)

[`notebooks/09_column_pwp.ipynb`](notebooks/09_column_pwp.ipynb) runs the column of notebook 08 with a second mixing
rule, that of Price, Weller and Pinkel (1986, "PWP"), in which the wind drives a current and the shear below it does
the mixing. Students read both rules, try PWP on its own, and then run both models under identical weather in the
North Atlantic and the Arabian Sea, with storms and without. They fill in a table to judge the two; the notebook does
not say which to prefer. The comparison (section 4) takes about 20 minutes in class and also works on its own at
home. Students should have met the Coriolis effect and the Ekman layer.

It needs the same two data files as notebook 08, and it too is saved without outputs; please keep it that way.

The notebook is generated: edit [`notebooks/build_09_column_pwp.py`](notebooks/build_09_column_pwp.py), or the model in
[`notebooks/column_core.py`](notebooks/column_core.py), and run `python notebooks/build_09_column_pwp.py`, not the
`.ipynb`. After a change to the model, rebuild notebook 08 as well.

## 10 — Mixing two waters: temperature, salinity and density

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JoyMonteiro/physical_oceanography/blob/main/notebooks/10_ts_mixing.ipynb)

[`notebooks/10_ts_mixing.ipynb`](notebooks/10_ts_mixing.ipynb) asks how heavy a mixture of two equally heavy waters is.
Students choose two waters, predict, mix them on a temperature–salinity diagram, and compare the modern density
formula with a linear one, whose result depends on where its tangent is taken. Two further sections, which stand
on their own, use the same tools on measurements: the salinity minimum of the North Pacific, and the salty layers
of the Arabian Sea. No fluid dynamics is assumed.

The profiles are WOCE annual means ([`data/woce_sites.nc`](data/woce_sites.nc), fetched by the notebook if it is
missing). Densities come from [`gsw`](https://teos-10.github.io/GSW-Python/), which the notebook installs on Colab.

The notebook is generated: edit [`notebooks/build_10_ts_mixing.py`](notebooks/build_10_ts_mixing.py) and run
`python notebooks/build_10_ts_mixing.py` (this needs `gsw` too), not the `.ipynb`.
