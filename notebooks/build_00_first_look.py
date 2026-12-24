"""Generate 00_first_look.ipynb, the WOCE notebook for classes 4, 5, 8 and 10.

    python notebooks/build_00_first_look.py

Edit this file, not the notebook. The notebook is saved without outputs and its text never gives a
result away: students predict before they plot.
"""
from pathlib import Path

from nbformat import write
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).parent
CELLS = []


def md(text):
    CELLS.append(new_markdown_cell(text.strip("\n")))


def code(text, form=False):
    CELLS.append(new_code_cell(text.strip("\n"), metadata={"cellView": "form"} if form else {}))


md(r"""
# Say what you expect, then look

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JoyMonteiro/physical_oceanography/blob/main/notebooks/00_first_look.ipynb)

The temperature and salinity of the whole ocean, in one small file. The numbers come from ships that lowered
instruments on a wire (the WOCE collection), averaged over many years and smoothed. So there are **no seasons and
no eddies** here.

| Part | Class | Question |
|---|---|---|
| 1 | 4 | Is the real ocean like the simple one you drew? |
| 2 | 5 | Why can't we compare temperatures and densities at different depths? |
| 3 | 8 | Can you tell where water came from? |
| 4 | 10 | Where does the deep water go? |

**How to use it**

- In Colab, first choose *File > Save a copy in Drive*, or your notes will be lost.
- Run the cells in order: click a cell and press Shift + Enter.
- Where it says **Your prediction**, double-click and write one *before* you run the next cell.
- Coming back for a later class? Run the two set-up cells, then go straight to that part.
""")
md("## Set up")
code(r"""
#@title Tools (run this; you do not need to read it) { display-mode: "form" }
import importlib.util, subprocess, sys
for package in ("gsw", "netCDF4"):
    if importlib.util.find_spec(package) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", package], check=True)

from pathlib import Path
from urllib.request import urlretrieve
import gsw
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
import numpy as np
import xarray as xr

FILE = "woce_small.nc"
URL = "https://raw.githubusercontent.com/JoyMonteiro/physical_oceanography/main/data/" + FILE


def load_ocean():
    "Open the data file: from this folder, else from the course site, else by asking for it."
    found = [p for p in (Path(FILE), Path("data") / FILE, Path("../data") / FILE) if p.exists()]
    if not found:
        try:
            urlretrieve(URL, FILE)
        except OSError:
            try:
                from google.colab import files
            except ImportError:
                raise FileNotFoundError(f"Put {FILE} in the same folder as this notebook.") from None
            print(f"Choose {FILE}, the file your teacher gave you.")
            for name, content in files.upload().items():
                Path(FILE).write_bytes(content)  # Colab renames a second upload
        found = [Path(FILE)]
    ds = xr.open_dataset(found[0]).load()
    return ds.rename(LAT="lat", LON="lon", ZAX="depth", Temp="measured_T", Tpoten="T", Salinity="S")


def place(lat, lon):
    "One profile, top to bottom. South and west are negative."
    p = ocean.sel(lat=lat, lon=lon % 360, method="nearest").dropna("depth")
    if p.depth.size == 0:
        raise ValueError(f"{lat}, {lon} is on land. Try another place.")
    return p


def density(profile, compare_at):
    "Density minus 1000 (kg/m3) if all the water were brought to the depth compare_at, in metres."
    lat, lon = float(profile.lat), float(profile.lon)
    here, there = gsw.p_from_z(-profile.depth.values, lat), gsw.p_from_z(-compare_at, lat)
    SA = gsw.SA_from_SP(profile.S.values, here, lon, lat)
    CT = gsw.CT_from_t(SA, profile.measured_T.values, here)
    return profile.S.copy(data=gsw.rho(SA, CT, there) - 1000)


def axes_down(ax, xlabel):
    ax.invert_yaxis()
    ax.set(xlabel=xlabel, ylabel="depth (m)")
    ax.grid(alpha=0.3)


def draw_profile(values, xlabel, below=0, **style):
    "Draw one or more profiles against depth. values is a dictionary: label -> profile."
    fig, ax = plt.subplots(figsize=(5, 6))
    for label, v in values.items():
        v = v.where(v.depth >= below, drop=True)
        ax.plot(v, v.depth, "o-", ms=4, label=label, **style)
    axes_down(ax, xlabel)
    if len(values) > 1:
        ax.legend()
    plt.show()


def draw_section(name, lon, levels, label, south=-75, north=65):
    "A slice through the ocean from south to north along one longitude."
    s = ocean[name].sel(lon=lon % 360).sel(lat=slice(south, north))
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.set_facecolor("0.8")
    filled = ax.contourf(s.lat, s.depth, s, levels=levels, cmap="viridis", extend="both",
                         norm=BoundaryNorm(levels, 256, extend="both"))  # equal colour steps
    ax.contour(s.lat, s.depth, s, levels=levels, colors="k", linewidths=0.4)
    fig.colorbar(filled, label=label, ticks=levels).ax.set_yticklabels([f"{v:g}" for v in levels])
    axes_down(ax, "latitude (south is negative)")
    ax.set_title(f"Longitude {lon}. Grey: sea floor")
    plt.show()


def draw_map(name, depth, label, low, high):
    "A map at one depth."
    m = ocean[name].sel(depth=depth, method="nearest")
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.set_facecolor("0.8")
    shown = ax.pcolormesh(m.lon, m.lat, m, cmap="viridis", vmin=low, vmax=high)
    fig.colorbar(shown, label=label, extend="both")
    ax.set(xlabel="longitude (east)", ylabel="latitude", title=f"At {float(m.depth):.0f} m. Grey: land or sea floor")
    plt.show()


def volume():
    "The volume each grid point stands for (relative units)."
    z = ocean.depth.values
    edges = np.concatenate([[z[0]], (z[1:] + z[:-1]) / 2, [z[-1]]])
    thickness = xr.DataArray(np.diff(edges), dims="depth", coords={"depth": z})
    return (thickness * np.cos(np.deg2rad(ocean.lat))).where(ocean.T.notnull())
""", form=True)
code(r"""
ocean = load_ocean()
print("Ready:", ocean.sizes["lat"], "latitudes,", ocean.sizes["lon"], "longitudes,", ocean.sizes["depth"], "depths")
""")

md(r"""
---
# Part 1. Is the real ocean like the simple one? (class 4)

You drew a simple ocean: warmed only from above, never stirred, left for as long as you like. Keep that drawing
next to you.

`T` is the temperature with the effect of pressure removed. Part 2 explains why that is needed.

### 1.1 One profile

This is the middle of the Atlantic, on the equator.
""")
code(r"""
here = place(lat=0, lon=-25)
draw_profile({"T": here.T}, "temperature (°C)")
""")
md(r"""
Change `lat` and `lon` above and run it again. Try somewhere near Antarctica.

**What is different from your drawing?** *(write here)*

### 1.2 The whole tropical ocean

**Your prediction:** averaged over the tropics, how warm is the water at 4000 m? *(write here)*
""")
code(r"""
tropics = ocean.T.sel(lat=slice(-10, 10))
average = tropics.weighted(np.cos(np.deg2rad(tropics.lat))).mean(["lat", "lon"])

for depth in [0, 1000, 2000, 4000]:
    print(depth, "m:", round(float(average.sel(depth=depth)), 1), "°C")
""")
md(r"""
### 1.3 How much of the ocean is cold?

**Your prediction:** what share of all the water in the ocean is colder than 4 °C? *(write here)*
""")
code(r"""
colder_than = 4

v = volume()
share = float(v.where(ocean.T < colder_than).sum() / v.sum())
print(f"{100 * share:.0f}% of the ocean is colder than {colder_than} °C")
""")
md(r"""
Where could all that water have become so cold? *(write here)*

### 1.4 A slice from south to north

The Atlantic, along 30°W. Find **three places** where the lines do something your simple ocean would not do.
""")
code(r"""
draw_section("T", lon=-30, levels=[-1, 0, 1, 2, 3, 4, 6, 8, 10, 15, 20, 25], label="temperature (°C)")
""")
md(r"""
1. *(write here)*
2. *(write here)*
3. *(write here)*

### 1.5 The surface, from above
""")
code(r"""
draw_map("T", depth=0, label="temperature (°C)", low=-2, high=30)
draw_map("S", depth=0, label="salinity", low=31, high=38)
""")

md(r"""
---
# Part 2. Two traps (class 5)

### 2.1 Warmer at the bottom?

The deep western Pacific, below 3000 m. `measured_T` is what the thermometer read.
""")
code(r"""
pacific = place(lat=12, lon=133)
draw_profile({"measured": pacific.measured_T}, "temperature (°C)", below=3000)
""")
md(r"""
**Your vote:** is the sea floor heating the water? Is it about to overturn? *(write here)*

Now bring each sample up to the surface without letting any heat in or out, and read the thermometer there.
That is **potential temperature**, `T`.
""")
code(r"""
draw_profile({"measured": pacific.measured_T, "brought to the surface": pacific.T}, "temperature (°C)", below=3000)
""")
md(r"""
What does the second line say about this water? *(write here)*

### 2.2 Light water under heavy water?

The South Atlantic. We bring all the water to the surface and compare densities there.
""")
code(r"""
atlantic = place(lat=-25, lon=-30)
draw_profile({"compared at the surface": density(atlantic, compare_at=0)},
             "density minus 1000 (kg/m³)", below=2500)
""")
md(r"""
Look at the bottom of the profile. What seems to be wrong? *(write here)*

How much does water expand when it warms by 1 °C? That depends on how warm it already is, and on how deep it is:
""")
code(r"""
for temperature, depth in [(0, 0), (0, 4000), (25, 0)]:
    rho = gsw.rho(35.2, temperature, depth)          # 35.2 g/kg of salt; depth stands in for pressure
    lighter = rho - gsw.rho(35.2, temperature + 1, depth)
    print(f"Water at {temperature:2d} °C, {depth:4d} m: warming by 1 °C makes it lighter by {lighter:.2f} kg/m³")
""")
md(r"""
**Your prediction:** we now compare all the water at 4000 m instead. What will change? *(write here)*
""")
code(r"""
draw_profile({"compared at 4000 m": density(atlantic, compare_at=4000)},
             "density minus 1000 (kg/m³)", below=2500)
""")

md(r"""
---
# Part 3. Water with a fingerprint (class 8)

Plot it by hand first. Then compare: the same South Atlantic profile, salinity across and temperature up. Each
point is one depth.
""")
code(r"""
def fingerprint(profile, S_range=None, T_range=None):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(profile.S, profile["T"], "-", color="0.6", zorder=1)
    dots = ax.scatter(profile.S, profile["T"], c=profile.depth, cmap="viridis_r", zorder=2)
    fig.colorbar(dots, label="depth (m)").ax.invert_yaxis()
    ax.set(xlabel="salinity", ylabel="temperature (°C)", xlim=S_range, ylim=T_range)
    ax.grid(alpha=0.3)
    plt.show()


atlantic = place(lat=-25, lon=-30)
fingerprint(atlantic)
fingerprint(atlantic, S_range=(34.3, 35.0), T_range=(0, 5))     # the deep part, enlarged
""")
md(r"""
### How much of each water?

Choose the depths of two "pure" waters, and one depth in between. Salinity and temperature each give an answer.
""")
code(r"""
water_A = 2500      # metres
water_B = 5250
mixture = 4000

A, B, M = [atlantic.sel(depth=d) for d in (water_A, water_B, mixture)]
for name in ["S", "T"]:
    share = float((M[name] - B[name]) / (A[name] - B[name]))
    print(f"{name} says {100 * share:.0f}% of the water at {mixture} m is water A")
""")
md(r"""
Do the two answers agree? Now try a mixture at 1300 m, between waters at 900 m and 2500 m. What must be true
there? *(write here)*

**Try another place.** Change `lat` and `lon` in the cell that starts Part 3. Which corners are still there?
""")

md(r"""
---
# Part 4. Following the water (class 10)

The same slice of the Atlantic, now in salinity.
""")
code(r"""
draw_section("S", lon=-30, levels=[34.2, 34.3, 34.4, 34.5, 34.6, 34.7, 34.8, 34.9, 34.95, 35, 35.2, 35.5, 36, 37],
             label="salinity")
""")
md(r"""
### Follow one water

Pick a water, and move along the slice one latitude at a time. `between` is the range of depths to search.

- **Fresh water:** the lowest salinity between 300 and 1500 m
- **Salty water:** the highest salinity between 1500 and 4000 m
- **Cold water:** the temperature at the bottom
""")
code(r"""
def core(lat, find, between, lon=-30):
    S = place(lat, lon).S.sel(depth=slice(*between))
    if S.depth.size == 0:
        return print(f"latitude {lat:4d}: too shallow here")
    i = int(S.values.argmin() if find == "lowest" else S.values.argmax())
    edge = "   <- edge of the search, not a core" if i in (0, S.size - 1) else ""
    print(f"latitude {lat:4d}: salinity {float(S[i]):.2f} at {int(S.depth[i])} m{edge}")


for lat in [-45, -25, 0, 10]:
    core(lat, find="lowest", between=(300, 1500))
""")
code(r"""
for lat in [-45, -25, 0, 10]:
    core(lat, find="highest", between=(1500, 4000))
""")
code(r"""
for lat in range(-55, 15, 5):
    p = place(lat, -30)
    bottom = int(p.depth[-1])
    note = "" if bottom >= 4500 else "   <- a ridge: skip it"
    print(f"latitude {lat:4d}: {float(p['T'][-1]):5.2f} °C at {bottom} m{note}")
""")
md(r"""
Add more latitudes until you lose each water. Where does it reach the surface, or disappear? Which way does its
fingerprint fade? *(write here)*

Draw all three on your blank outline, with arrows.

### A surprise
""")
code(r"""
draw_map("S", depth=1500, label="salinity", low=34.5, high=35.4)
""")
md(r"""
Where is the saltiest patch in the Atlantic at this depth, and where could it have come from? *(write here)*
""")

notebook = new_notebook(cells=CELLS, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "colab": {"provenance": []}})
for i, cell in enumerate(notebook.cells):
    cell["id"] = f"cell-{i:02d}"
write(notebook, HERE / "00_first_look.ipynb")
