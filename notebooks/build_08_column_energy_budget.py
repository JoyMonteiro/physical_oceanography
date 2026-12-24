"""Generate notebooks/08_column_energy_budget.ipynb (a one-column ocean with an energy-budget rule).

    python notebooks/build_08_column_energy_budget.py

Edit this file, not the notebook: the notebook is regenerated from it. The model lives in
``column_core.py`` and is pasted into the notebook by ``core_cells``: the mixing rule in a cell
that students read, everything else in a collapsed one.

Sections 1 to 4 are one class; section 5, the deep column, is used on its own later and needs
only the collapsed cell. The notebook is saved without outputs, because its figures show values
of forcing_2011.nc, which is not public. For the same reason no text here may quote such a value
or the result of a run.
"""

import re
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

REPO = "JoyMonteiro/physical_oceanography"
NOTEBOOK = "notebooks/08_column_energy_budget.ipynb"
COLAB_URL = f"https://colab.research.google.com/github/{REPO}/blob/main/{NOTEBOOK}"

HERE = Path(__file__).resolve().parent
CORE = HERE / "column_core.py"
OUT = HERE / "08_column_energy_budget.ipynb"


# Added to the collapsed cell: what the other cells share. They are here from the start, so that a
# cell run too early can say what is missing, and they survive running the collapsed cell again.
SHARED = """

places = globals().get("places", Places())  # filled by the cell "Find the data"
runs = globals().get("runs", Runs())        # filled by the numbered runs
"""


def md(text):
    return new_markdown_cell(text.strip("\n"))


def code(text, form=False):
    cell = new_code_cell(text.strip("\n"))
    if form:  # Colab shows only the #@title line until the cell is opened
        cell.metadata["cellView"] = "form"
    return cell


def core_cells(rules):
    """The model as notebook cells: a collapsed one, then a visible one for each rule in ``rules``.

    The collapsed cell has to run first. Rules that are not asked for are left out altogether.
    """
    hidden, visible = [], {}
    section = hidden
    source = CORE.read_text().split('"""', 2)[2]  # without the docstring, which is about the file
    for line in source.splitlines():
        if opening := re.fullmatch(r"# --- visible: (\w+) ---", line):
            section = visible[opening[1]] = []
        elif line == "# --- end visible ---":
            section = hidden
        else:
            section.append(line)
    title = '#@title The model (run this cell; you do not need to read it) { display-mode: "form" }\n'
    plumbing = re.sub(r"\n{4,}", "\n\n\n", "\n".join(hidden).strip("\n"))
    cells = [code("\n".join(visible[rule])) for rule in rules]
    starts = {rule: cell.source.split("\n")[0] for rule, cell in zip(rules, cells)}
    return [code(f"{title}{plumbing}\n\nRULE_CELLS = {starts}\n{SHARED}", form=True)] + cells


INTRO = r"""
# How deep is the mixed layer? An ocean in one column

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](@COLAB_URL@)

Wind and cooling keep the top of the ocean stirred. In this **mixed layer** the water has the same
temperature and the same salinity from top to bottom. Below it, the water gets colder or saltier, and heavier.

**The question.** At 50–60°N the mixed layer in winter is much deeper in the North Atlantic than in the
North Pacific. The two places are equally far north. So why?

You will build each place as a single column of water, let a year of weather work on it, and then change one
thing at a time.

**How to use this notebook**

- Run the cells in order, from the top: click a cell and press Shift + Enter. A run takes a few seconds.
- Before each run there is a place for **your prediction**. Double-click it and write one, even if you are not
  sure. A wrong prediction that you can explain teaches you more than a right guess.
- In Colab, choose *File > Save a copy in Drive* first, or your notes will be lost.
"""

SETUP = r"""
## Set up

Run the next two cells. The first holds the model. The second finds two data files: average temperature and
salinity at a few places, and the heating, wind and mixed-layer depth of 2011. If it asks for
`forcing_2011.nc`, use the file your teacher gave you.
"""

DATA = """
# Find the data
places = load_places(*find_data())
print("Ready. The places are:", ", ".join(places))
"""

COLUMN = r"""
## 1. What the column has, and what it leaves out

Picture a stack of water 900 m tall, cut into layers 5 m thick. Each layer has one temperature and one salinity.

**What it has**

- *A start:* the average temperature and salinity of the place, measured from ships (the WOCE collection).
- *Heating and cooling* at the surface, which change from month to month.
- *Wind*, which stirs the water from the top.
- *A rule for mixing.* You will read it in section 2.

The run starts at the end of summer and lasts two years. The plots show the second year.

**What it leaves out**

- *Currents.* Nothing flows in or out through the sides. Over a whole year, most places gain or lose some heat
  at the surface, and in the real ocean currents make up the difference. Here a small, steady source of heat
  (or of cooling) in the top 300 m stands in for them.
- *Rain, evaporation, rivers and ice.* Mixing can move salt up and down, but the total stays the same.

A profile can show a kink at 300 m, usually a small one. It is not a feature of the ocean: the steady source that
stands in for currents stops there. The more heat a place gains or loses over the year, the larger the kink.

**What we assumed.** Keep this list in mind when you judge the results.

- The heating, the wind and the maps of mixed-layer depth are for one year, 2011. They come from an ocean model,
  not from direct measurements, and we are still tracing which model it was.
- The storms are made up. We only know the average wind of each month, so the computer adds random gusts that
  last a day or two. Over a long time the gusts double the energy for stirring.
- One number in the mixing rule, the *stirring constant*, was chosen by eye so that the column comes near these
  same maps.
- The starting temperature and salinity are averages over the whole year, not the values at the end of summer.
"""

RULE = r"""
## 2. The mixing rule: an energy budget

Cold water is heavier than warm water, and salty water is heavier than fresh water. The light water usually
lies on top. To mix heavier water up from below you must lift it, and lifting costs energy.

So the rule works like a budget, worked out again every hour.

- **Income.** The wind hands the ocean some stirring energy. In the code this is
  `stir_const * RHO0 * friction_speed ** 3 * dt`. The *friction speed* is the push of the wind on the water,
  written as a speed. Note the power of 3.
- **Spending.** To lift the next layer into the mixed layer costs
  ½ × gravity × (how much heavier the next layer is) × (its thickness) × (depth of the mixed layer so far).
- **When the money runs out,** the layer stops deepening. If there is not enough left for a whole layer, the
  rule mixes part of it.
- **Free mixing.** Cooling makes the surface water heavier. Once it is heavier than the water below, it sinks
  and mixes without any help from the wind.

Read the next cell, then run it. Lines that start with `#` are notes for you.
"""

RULE_QUESTIONS = r"""
**Talk about it with your neighbour**

1. Find the line that works out the income, and the line that works out the cost.
2. The friction speed doubles in a storm. How many times more energy does the ocean get?
3. The mixed layer is already deep. Is the next layer cheaper or more expensive to lift?
4. What could make the next layer *much* heavier than the mixed layer? Think of two different ways.
"""

TWO_PLACES = r"""
## 3. North Atlantic and North Pacific

Both boxes lie at 50–60°N. The Atlantic one is at 15–35°W, south of Iceland. The Pacific one is at 145–175°W,
south of Alaska.

First look at what each column is given. Heating is positive when the ocean gains heat. Wind stress is the push
of the wind on each square metre of water.
"""

TWO_PLACES_PLOT = """
#@title What each column is given { display-mode: "form" }
atlantic, pacific = places["North Atlantic"], places["North Pacific"]
fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
for place, look in ((atlantic, dict(color="#0072B2", ls="-", marker="o")),
                    (pacific, dict(color="#D55E00", ls="--", marker="^"))):
    axes[0, 0].plot(np.arange(12), place.heating, label=place.name, **look)
    axes[0, 1].plot(np.arange(12), place.stress, label=place.name, **look)
    axes[1, 0].plot(place.T, place.depth, label=place.name, **look)
    axes[1, 1].plot(place.S, place.depth, label=place.name, **look)
axes[0, 0].axhline(0, color="0.5", lw=0.8)
axes[0, 0].set(title="Heating at the surface, 2011", ylabel="heating (W/m²)")
axes[0, 1].set(title="Wind stress, 2011", ylabel="wind stress (N/m²)")
axes[0, 1].set_ylim(bottom=0)
axes[1, 0].set(title="Temperature at the start", xlabel="temperature (°C)", ylabel="depth (m)")
axes[1, 1].set(title="Salinity at the start", xlabel="salinity (about g/kg)", ylabel="depth (m)")
for ax in axes[0]:
    ax.set_xticks(np.arange(12), [name[:3] for name in MONTHS])
for ax in axes[1]:
    ax.set_ylim(900, 0)
for ax in axes.flat:
    ax.grid(alpha=0.3)
    ax.legend()
plt.show()
"""

LOOK = r"""
**Look before you run.** In which ways do the two places differ? Which of these differences could make one mixed
layer deeper than the other? Put them in order, with the one you think matters most first.

*Double-click here and write your list:* ...
"""

PREDICTION = r"""
**Your prediction** *(double-click here and fill in the gaps)*

{gaps}
"""

ATLANTIC = r"""
### Run 1. The North Atlantic

The mixed layer ends where the water is 0.03 kg/m³ heavier than the water near the surface. How deep will that be
in each season?
"""

ATLANTIC_GAPS = r"""
The layer will be deepest in the month of ..., at about ... m. It will be shallowest in ..., at about ... m. I
think so because ...
"""

ATLANTIC_RUN = """
atlantic = places["North Atlantic"]
runs[1] = run_column(atlantic, make_forcing(atlantic), "energy")
plot_year({"North Atlantic": runs[1]}, atlantic)
"""

ATLANTIC_DIFFER = r"""
**How does it differ?** Thick lines are averages over a month. The thin line is the depth day by day.

- Compare the column with your prediction: the month, and the depth.
- Compare it with the map. In which season is the column furthest off? Which item on the list in section 1 could
  be to blame?
- Is the layer deepest in the month when cooling is strongest? If not, why not?
"""

PACIFIC = r"""
### Run 2. The North Pacific

The same model and the same rule, with the Pacific's own water, heating and wind.
"""

PACIFIC_GAPS = r"""
Compared with the Atlantic column, the Pacific one will be deepest at about ... m, because ...
"""

PACIFIC_RUN = """
pacific = places["North Pacific"]
runs[2] = run_column(pacific, make_forcing(pacific), "energy")
plot_year({"North Atlantic (run 1)": runs[1], "North Pacific": runs[2]}, pacific)
"""

PACIFIC_DIFFER = r"""
**How does it differ?** The black line is now the map for the Pacific.

- Does the column agree with the map on which ocean has the deeper layer? Does it agree on the depth itself?
- Look at the winter profiles. How do temperature and salinity change just below the mixed layer in each ocean?
"""

SWAP = r"""
### Run 3. Pacific water, Atlantic weather

Now test one possible reason. Keep the Pacific's water, but give it the Atlantic's heating and wind. The steady
source that stands in for currents (section 1) then changes too: it becomes the Atlantic's.
"""

SWAP_GAPS = r"""
With Atlantic weather the Pacific layer will be deepest at about ... m. If weather were the whole story, it would
be about ... m.
"""

SWAP_RUN = """
pacific, atlantic = places["North Pacific"], places["North Atlantic"]
runs[3] = run_column(pacific, make_forcing(atlantic), "energy")
plot_year({"North Atlantic (run 1)": runs[1],
           "North Pacific (run 2)": runs[2],
           "Pacific water, Atlantic weather": runs[3]}, pacific)
"""

SWAP_DIFFER = r"""
**How does it differ?**

- How far did the change of weather move the Pacific layer? Compare that with the gap between runs 1 and 2.
- What did you expect from the size of the change in heating and wind?
- Look for the kink at 300 m. Why is it larger here than in run 2? (Section 1 says where it comes from.)
"""

UNIFORM = r"""
### Run 4. The Pacific without its salt layers

Go back to the Pacific's own heating and wind. This time change the salt: give every depth the salinity of the
surface. The temperature at the start stays as it was.
"""

UNIFORM_GAPS = r"""
With the same salinity at all depths, the Pacific layer will be deepest at about ... m, because ...
"""

UNIFORM_RUN = """
pacific = places["North Pacific"]
runs[4] = run_column(pacific, make_forcing(pacific), "energy", salinity="uniform")
plot_year({"North Atlantic (run 1)": runs[1],
           "North Pacific (run 2)": runs[2],
           "Pacific, same salinity at all depths": runs[4]}, pacific)
"""

UNIFORM_DIFFER = r"""
**How does it differ?**

- Compare with your prediction, and with what the change of weather did in run 3.
- Use the budget from section 2. Which part of it did you change here? Which parts did you change in run 3?
- In which months does the change matter, and in which does it make no difference? Why?
- Compare with the Atlantic column of run 1 too. Which of the two is deeper now, and why? The figure at the start of
  section 3 may help.

**Put it together.** Fill in the table. The lines printed under each plot have the numbers.

| Run | What was changed | Deepest month | Depth (m) |
|---|---|---|---|
| 2 | nothing | | |
| 3 | heating and wind | | |
| 4 | salt | | |

Look again at the list you wrote before run 1. Would you change the order? Write one or two sentences that answer
the question at the top, and one reason to doubt your answer.

*Double-click here and write:* ...
"""

FREE = r"""
## 4. Your own experiment

Choose a question first, then the knob that tests it. Change **one knob at a time**: if you change two, you
cannot tell which one did it. The plot compares your run with the same place left as it is.

Some questions to start from:

- Put a fresh lid on the North Atlantic. How strong must it be to make a real difference?
- What do the storms do? Turn them off.
- In which places does the wind matter more than the cooling? How could you find out?
- The stirring constant was chosen by eye, with these maps in view. How much does your answer to section 3 depend
  on it? And how much should it count when the column matches a map?

To give a place the weather of another place, copy the code of run 3 and change the names.
"""

FREE_RUN = """
# ---- knobs: change one at a time ----
place = "North Atlantic"  # "North Atlantic", "North Pacific", "Arabian Sea", "Bay of Bengal",
                          # "Southeast Pacific" or "South of Indian Ocean"
wind = 1.0                # multiplies the push of the wind; no units (0 to 2)
heat = 1.0                # multiplies both the heating and the cooling; no units (0 to 2)
storms = True             # True: gusty wind. False: the smooth monthly wind
fresh_lid = 0.0           # how much fresher the top 100 m is at the start, g/kg (0 to 2)
salinity = None           # None: the place's own. "uniform": the surface value at all depths.
                          # Or the name of another place, to start with its salinity
stir_const = 0.2          # stirring constant: how much energy the wind gives; no units (0 to 1)
# ---- end of knobs ----

here = places[place]
salt = salinity if salinity in (None, "uniform") else places[salinity]
as_it_is = run_column(here, make_forcing(here), "energy")
my_run = run_column(here, make_forcing(here, wind=wind, heat=heat, storms=storms), "energy",
                    fresh_lid=fresh_lid, salinity=salt, stir_const=stir_const)
plot_year({f"{place}, as it is": as_it_is, "with your knobs": my_run}, here)
check_water(my_run)
"""

FREE_DIFFER = r"""
**How does it differ?** Did the knob do what you expected, and in which season? Compare your run with the run as it
is, and then both with the map. If the notebook warns that the layer reached the bottom of the column, the column
is too short for that run, so do not trust the depth. The plot marks which run it was. If it warns that the water
gets too warm or too cold, do not trust that run either.

*Double-click here and write:* I changed ... because I wanted to know ... I expected ... I found ...
"""

DEEP = r"""
## 5. The deep ocean: rising water against mixing

*This section stands on its own. You need only the first cell of "Set up", the one called "The model".*

Now go below 1000 m. No sunlight reaches this far down, and the wind does not stir this water directly. The mixing
here is weak and comes mostly from waves inside the ocean.

Cold water sinks near the poles, spreads out along the bottom, and has to come up again somewhere. In this column
it rises slowly at every depth. This is **upwelling**.

- Upwelling carries cold water up from below.
- Mixing carries heat down from the warmer water above.

Wait long enough and the two balance. The temperature then stops changing, although the water keeps moving. The
cell below works out that final state directly, between 1000 m and 4000 m. It takes the temperatures at the two
ends from measurements in the North Pacific at 25–35°N.

**What we assumed.** Upwelling and mixing are the same at every depth, and nothing flows in or out through the
sides.

**What do you expect?** The cell also prints one distance: how far below 1000 m you must go before the
curve is much less steep (37% as steep as at 1000 m). Will this distance grow or shrink with faster upwelling?
With stronger mixing?

*Double-click here and write your prediction:* ...
"""

DEEP_RUN = """
# ---- knobs: change one at a time ----
upwelling = 1.0           # how fast the water rises, cm/day (0 to 5)
mixing = 1e-4             # how strong the mixing is, m²/s; 1e-4 means 0.0001 (1e-5 to 1e-3)
# ---- end of knobs ----

with xr.open_dataset(find_woce()) as ds:
    # theta is the temperature without the small warming that the pressure down there causes
    measured = ds.theta.sel(site="Subtropical North Pacific", depth=slice(1000, 4000)).load()
T_top, T_bottom = float(measured[0]), float(measured[-1])
depth, T = deep_steady(T_top, T_bottom, upwelling, mixing)

fig, ax = plt.subplots(figsize=(6, 6), layout="constrained")
ax.plot(measured, measured.depth, "ks", label="measured")
ax.plot(deep_steady(T_top, T_bottom, 1.0, 1e-4)[1], depth, color="#0072B2", lw=2,
        label="first try: 1 cm/day, 0.0001 m²/s")
ax.plot(T, depth, color="#D55E00", ls="--", lw=2.5,
        label=f"your knobs: {upwelling:g} cm/day, {mixing:g} m²/s")
ax.set(xlabel="temperature (°C)", ylabel="depth (m)", ylim=(4000, 1000),
       title="Subtropical North Pacific")
ax.grid(alpha=0.3)
ax.legend()
plt.show()

# How far below 1000 m is the curve only 37% (1/e) as steep as it is at 1000 m?
steepness = np.diff(T) / np.diff(depth)
steepness = steepness / steepness[0]
middle = (depth[1:] + depth[:-1]) / 2
if steepness.min() < np.exp(-1):
    k = np.argmax(steepness < np.exp(-1))  # the first point past 37%
    scale = np.interp(1, -np.log(steepness[k - 1:k + 1]), middle[k - 1:k + 1]) - middle[0]
    print(f"The curve is 37% as steep {scale:.0f} m further down.")
else:
    scale = np.inf
    print("The curve is still steeper than that at 4000 m: the distance is longer than this column.")
"""

DEEP_DIFFER = r"""
**How does it differ?** Fill in the table. Change the knobs, run the cell again, and write down the distance it
prints.

| Upwelling (cm/day) | Mixing (m²/s) | Distance (m) |
|---|---|---|
| 1 | 1e-4 | |
| 2 | 1e-4 | |
| 1 | 2e-4 | |
| 2 | 2e-4 | |

- Compare with your prediction. Which knob makes the distance grow, and which makes it shrink?
- Do any two rows give the same curve?
- Mixing is in m²/s and upwelling is a speed, which you can write in m/s. How can you combine the two to get a
  distance in m? Write your formula here before you run the next cell: ...
"""

DEEP_CHECK = """
# Check your formula, for the knobs you ran last.
if "scale" not in globals():
    print("Run the cell with the two knobs first.")
elif upwelling == 0:
    print("Without upwelling there is nothing to divide by. What does the curve look like?")
else:
    speed = upwelling / 100 / 86400  # cm/day into m/s
    ratio = mixing / speed
    print(f"mixing / upwelling:       {ratio:.0f} m")
    if np.isfinite(scale):
        print(f"distance from the curve:  {scale:.0f} m")
    else:
        print("distance from the curve:  it does not fit inside this 3000 m column")
"""

DEEP_END = r"""
**One more question.** How well does the first try fit the measured points? Now find a different pair of knobs that
fits just as well. What can the measured temperatures tell you about upwelling and mixing, and what can they not
tell you?
"""


def build():
    """The notebook."""
    cells = [md(INTRO.replace("@COLAB_URL@", COLAB_URL)), md(SETUP)]
    plumbing, rule = core_cells(["energy"])
    cells += [plumbing, code(DATA), md(COLUMN), md(RULE), rule, md(RULE_QUESTIONS),
              md(TWO_PLACES), code(TWO_PLACES_PLOT, form=True), md(LOOK)]
    for expect, gaps, run, differ in (
        (ATLANTIC, ATLANTIC_GAPS, ATLANTIC_RUN, ATLANTIC_DIFFER),
        (PACIFIC, PACIFIC_GAPS, PACIFIC_RUN, PACIFIC_DIFFER),
        (SWAP, SWAP_GAPS, SWAP_RUN, SWAP_DIFFER),
        (UNIFORM, UNIFORM_GAPS, UNIFORM_RUN, UNIFORM_DIFFER),
    ):
        cells += [md(expect), md(PREDICTION.format(gaps=gaps.strip("\n"))), code(run), md(differ)]
    cells += [md(FREE), code(FREE_RUN), md(FREE_DIFFER)]
    cells += [md(DEEP), code(DEEP_RUN), md(DEEP_DIFFER), code(DEEP_CHECK), md(DEEP_END)]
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
