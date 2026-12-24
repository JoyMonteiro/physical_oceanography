"""Generate notebooks/09_column_pwp.ipynb (a second mixing rule, PWP, compared with the energy budget).

    python notebooks/build_09_column_pwp.py

Edit this file, not the notebook: the notebook is regenerated from it. The model lives in
``column_core.py`` and is pasted into the notebook by ``core_cells``: the two mixing rules in cells
that students read, everything else in a collapsed one.

Section 4, the comparison, is used in class or on its own at home; it needs only the set-up cells and
the two rules. The notebook is saved without outputs, because its figures show values of
forcing_2011.nc, which is not public. For the same reason no text here may quote such a value or the
result of a run. The text must not say which model does better either: that is for the students.
"""

import inspect
from pathlib import Path

import matplotlib.pyplot as plt
import nbformat
import numpy as np
from build_08_column_energy_budget import DATA, REPO, code, core_cells, md
from column_core import LEGEND, LOOKS, MONTHS, STYLES
from nbformat.v4 import new_notebook

NOTEBOOK = "notebooks/09_column_pwp.ipynb"
COLAB_URL = f"https://colab.research.google.com/github/{REPO}/blob/main/{NOTEBOOK}"
OUT = Path(__file__).resolve().parent / "09_column_pwp.ipynb"


# ----------------------------------------------------------------- tools for the collapsed cell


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


def plot_storms(stormy, calm, places):
    """Mixed-layer depth with and without storms: one row for each place, one column for each model.

    ``stormy`` and ``calm`` hold a dict of runs, by model, for each place.
    """
    middle = np.arange(12) + 0.5
    _, axes = plt.subplots(len(stormy), 2, figsize=(10, 8), sharex=True, sharey="row",
                           squeeze=False, layout="constrained")
    print("Deepest month (monthly mean):")
    for row, name in zip(axes, stormy):
        deepest = places[name].mld.max()
        for ax, model in zip(row, stormy[name]):
            color, line, marker = STYLES[LOOKS[model]]
            for storms, runs, width, inside in (("with storms", stormy, 2.6, color),
                                                ("no storms", calm, 1.2, "white")):
                run = runs[name][model]
                note = " (reached the bottom)" * run.hit_floor
                ax.plot(middle, run.monthly_mld, color=color, ls=line, marker=marker, lw=width, ms=7,
                        mfc=inside, label=storms + note)
                deepest = max(deepest, run.monthly_mld.max())
                print(f"  {name}, {model}, {storms}: {run.monthly_mld.max():.0f} m in "
                      f"{MONTHS[run.monthly_mld.argmax()]}{note}")
            ax.plot(middle, places[name].mld, color="black", ls=":", marker="s", ms=4, lw=1.5,
                    label="2011 maps")
            ax.set_title(f"{name}: {model}", fontweight="bold")
            ax.set_xticks(middle, [month[:3] for month in MONTHS])
            ax.grid(alpha=0.3)
            ax.legend(**LEGEND)
        row[0].set(ylabel="mixed-layer depth (m)", ylim=(1.15 * deepest, 0))
    plt.show()


# Added to the collapsed cell after what notebook 08 has there.
TOOLS = f"""
LOOKS = {{"Energy budget": 0, "PWP": 1}}  # a model looks the same in every figure
LEGEND = dict(loc="lower center", bbox_to_anchor=(0.5, 1.07), ncols=3, frameon=False)  # above the panel


{inspect.getsource(check_water)}

{inspect.getsource(plot_storms)}"""


# ----------------------------------------------------------------- the text


INTRO = r"""
# Two models of the mixed layer: energy or shear?

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](@COLAB_URL@)

In notebook 08 the wind handed the ocean some energy, and the mixed layer deepened until the energy was spent.
That is one idea of how wind mixes the ocean. It is not the only one.

Here you meet a second model, called **PWP**. In PWP the wind drives a current, and the current does the mixing.

**The question.** Two models get the same weather. Where do they agree, where do they differ, and how would you
choose between them?

The notebook does not give you the answer. You collect the evidence, and you judge.

**How to use this notebook**

- Run the cells in order, from the top: click a cell and press Shift + Enter.
- One PWP run takes about 1 to 3 seconds on a laptop, and up to about 15 seconds with some settings of the knobs.
  Some cells make two or four such runs, and Colab can be slower than a laptop. Give a cell a minute before you
  worry.
- Before each run there is a place for **your prediction**. Double-click it and write one, even if you are not
  sure.
- In Colab, choose *File > Save a copy in Drive* first, or your notes will be lost.
- **Short of time?** Section 4, the comparison, needs only the two cells of "Set up" and the two rules in
  section 2.
"""

SETUP = r"""
## Set up

Run the next two cells. The first holds everything except the two mixing rules. The second finds the data files. If it
asks for `forcing_2011.nc`, use the file your teacher gave you.
"""

COLUMN = r"""
## 1. What the two models share

Both models are the column of notebook 08: a stack of water 900 m tall, in layers 5 m thick, with one temperature
and one salinity in each. They differ in one thing only: how the *wind* mixes the water. All of this is the same in
both:

- **the start:** the average temperature and salinity of the place, measured from ships;
- **heating and cooling** at the surface, month by month;
- **overturning:** when cooling makes the surface water heavier than the water below, it sinks and mixes;
- **a steady source of heat** (or of cooling) in the top 300 m, which stands in for the currents that bring heat
  in or take it away;
- **the wind and its storms,** down to every single gust;
- **how the depth is read off:** the mixed layer ends where the water is 0.03 kg/m³ heavier than near the surface;
- **what is left out:** rain, evaporation, rivers and ice.

So be careful when the two models agree. They may agree because of a part that they share. Two models that share so
much are not two independent witnesses.

A profile can show a kink at 300 m, and a mixed layer may stop there for a while. That is not a feature of the
ocean: the steady source stops at 300 m.

**What we assumed.** Keep this list in mind when you judge the results.

- The heating, the wind and the maps of mixed-layer depth are for one year, 2011. They come from an ocean model,
  not from direct measurements, and we are still tracing which model it was.
- The storms are made up. We only know the average wind of each month, so the computer adds random gusts that
  last a day or two. Over a long time the gusts leave the average push of the wind as it is, but they double the
  energy for stirring.
- The starting temperature and salinity are averages over the whole year, not the values at the end of summer.
- *Energy budget:* one number in it, the stirring constant, was chosen by eye so that the column comes near these
  same maps.
- *PWP:* two numbers in it say when shear wins. They come from studies in the laboratory and at sea, and we did
  not adjust them to these maps.
- *PWP:* the water starts at rest and only the wind moves it. Nothing slows the current down, except that it has to
  share its motion with more and more water as the layer deepens.
"""

RULES_IN_WORDS = r"""
## 2. Two rules for mixing by wind

The wind blows on the sea for an hour. How much deeper does the mixed layer get? The two rules ask different
questions to find out.

- **Energy budget:** *How much energy does the wind supply?* Lifting heavier water costs energy. The layer deepens
  until the energy of this hour is spent.
- **PWP:** *How fast does the current slide over the water below?* If it slides fast enough, the boundary between
  them breaks up, and the two waters mix.

### Rule 1. The energy budget

You know this one from notebook 08. The function `stir` spends the energy, and `energy_step` works out how much
the wind supplies. Run the cell.
"""

SHEAR = r"""
### Rule 2. PWP

PWP is named after Price, Weller and Pinkel, who published it in 1986.

**The current.** The wind pushes the mixed layer along. The Coriolis effect turns the current, to the right in the
north and to the left in the south, as in the Ekman layer. Here the whole mixed layer moves together, like a slab. The
water below does not feel the wind.

**Shear.** So the mixed layer slides over the water below. Put a pack of cards on the table and push the top card:
each card slides over the next. A current that changes with depth is called **shear**. Strong shear is unsteady. The
boundary rolls up into swirls, and the swirls mix the two waters.

**What resists.** Light water on top of heavy water is hard to mix, because the heavy water has to be lifted. The larger
the difference in density, the harder it is. A thick mixed layer also resists more than a thin one.

**Who wins?** The rule compares the two with one number, the **Richardson number**:

> how strongly the difference in density resists, divided by how strongly the shear pulls

A small number means that shear wins, and the water mixes. The pull goes with the *square* of the sliding speed:
slide twice as fast, and the pull is four times as strong.

Every hour, PWP makes two checks.

1. **The whole mixed layer against the water just below it.** If the number is less than 0.65, the layer takes in
   the next 5 m. It is now thicker, so the same push moves more water and the current is slower. Check again.
2. **Each layer against the next one, all the way down.** If the number is less than 0.25, the two are partly
   mixed. This smooths the sharp edge at the bottom of the mixed layer.

The other two numbers at the top of the cell, 0.3 and 200, only settle how the second check is carried out.

Overturning by cooling works as before: PWP uses the function `stir` from rule 1, but gives it no energy to spend.

In the code, `V` is the current in each layer. It holds two numbers in one, the speed towards the east and the speed
towards the north. Read the cell, then run it.
"""

RULE_QUESTIONS = r"""
**Talk about it with your neighbour**

1. Find the line in the PWP cell where the current turns, and the line where the wind adds its push.
2. What does each rule need to know that the other one does not use? Look for the latitude and the stirring
   constant.
3. Which rule remembers what the wind did in the last hours? Which one starts afresh every hour?
4. A steady wind blows for a week, always from the same side. In PWP, does the current grow all week? Think of what
   the Coriolis effect does to it.
"""

ALONE = r"""
## 3. PWP on its own
"""

PREDICTION = r"""
**Your prediction** *(double-click here and fill in the gaps)*

{gaps}
"""

RUN_1 = r"""
### Run 1. The North Pacific

You know this place from notebook 08: 50–60°N, south of Alaska, with fresher water on top. First run PWP as it is.
"""

RUN_1_GAPS = r"""
The energy budget gave a layer that was deepest in the month of ..., at about ... m (look it up in your notes of
notebook 08). I expect that PWP will be deepest in ..., at about ... m, because ...
"""

RUN_1_CODE = """
pacific = places["North Pacific"]
runs[1] = run_column(pacific, make_forcing(pacific), "pwp")
plot_year({"PWP": runs[1]}, pacific)
"""

RUN_1_DIFFER = r"""
**How does it differ?** Thick lines are averages over a month. The thin line is the depth day by day.

- Compare the run with your prediction, and then with the map. In which season is it furthest off?
- Look at the bottom of the mixed layer in the profiles. Is it a sharp step or a smooth one? Which of the two checks
  could do that?
"""

KNOBS = r"""
### Your own experiment

Choose a question first, then the knob that tests it. Change **one knob at a time**. The plot compares your run
with PWP at the same place, left as it is. Until you change a knob, the two are the same.

Some questions to start from:

- Double the wind. Does the layer get twice as deep?
- Put a fresh lid on the North Atlantic. What does it do to the number that decides who wins?
- Take a place closer to the equator and one far from it. Where does the wind matter more?

Leave `storms` alone if you will do section 4: you will predict its effect there. The stirring constant of notebook 08
is not here, because PWP has no such number.
"""

KNOBS_GAPS = r"""
I will change ... from ... to ... I expect the layer to get (deeper / shallower) in the season of ..., because ...
"""

KNOBS_CODE = """
# ---- knobs: change one at a time ----
place = "North Pacific"   # "North Atlantic", "North Pacific", "Arabian Sea", "Bay of Bengal",
                          # "Southeast Pacific" or "South of Indian Ocean"
wind = 1.0                # multiplies the push of the wind; no units (0 to 2)
heat = 1.0                # multiplies both the heating and the cooling; no units (0 to 2)
storms = True             # True: gusty wind. False: the smooth monthly wind
fresh_lid = 0.0           # how much fresher the top 100 m is at the start, g/kg (0 to 2)
salinity = None           # None: the place's own. "uniform": the surface value at all depths.
                          # Or the name of another place, to start with its salinity
# ---- end of knobs ----

here = places[place]
salt = salinity if salinity in (None, "uniform") else places[salinity]
as_it_is = run_column(here, make_forcing(here), "pwp")
my_run = run_column(here, make_forcing(here, wind=wind, heat=heat, storms=storms), "pwp",
                    fresh_lid=fresh_lid, salinity=salt)
plot_year({"PWP": as_it_is, "PWP with your knobs": my_run}, here)
check_water(my_run)
"""

KNOBS_DIFFER = r"""
**How does it differ?** Did the knob do what you expected, and in which season? Which part of the rule did it act on:
the push, the resistance, or neither? If the notebook warns you about a run, believe the warning.

*Double-click here and write:* I changed ... because I wanted to know ... I expected ... I found ...
"""

COMPARE = r"""
## 4. The two models side by side

**In class** this takes about 20 minutes, in pairs: 3 to predict, 5 for runs 2 and 3, 4 for run 4, 5 to fill in the
table, 3 to discuss. **At home,** do the same steps on your own, and write your answers to the questions under
"Discuss" in full sentences.

In each cell the weather is made *once* and handed to both models. They get the same heating, the same wind and the
same storms, hour by hour.

You will compare them at two places. The **North Atlantic** box lies at 50–60°N, south of Iceland. The **Arabian Sea**
box lies at 12–20°N, between Arabia and India, under the monsoon winds. Look first at what each place is given.
"""

SPREAD = """
#@title What each place is given { display-mode: "form" }
atlantic, arabian = places["North Atlantic"], places["Arabian Sea"]
fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
for place_shown, look in ((atlantic, dict(color="#444444", ls="-", marker="P")),
                          (arabian, dict(color="#CC79A7", ls="-.", marker="X"))):
    axes[0, 0].plot(np.arange(12), place_shown.heating, label=place_shown.name, **look)
    axes[0, 1].plot(np.arange(12), place_shown.stress, label=place_shown.name, **look)
    axes[1, 0].plot(place_shown.T, place_shown.depth, label=place_shown.name, **look)
    axes[1, 1].plot(place_shown.S, place_shown.depth, label=place_shown.name, **look)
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

PREDICT = r"""
### Predict

Heating is positive when the ocean gains heat. Look at the figure, and at the list of shared parts in section 1. For each
place, find the months in which cooling deepens the layer, and the months in which wind must do the work.

*Double-click here and fill in the gaps:*

- The two models should agree most in (place, season) ..., because ...
- They should differ most in (place, season) ..., because ...
"""

RUN_2 = r"""
### Run 2. The North Atlantic
"""

RUN_2_GAPS = r"""
In winter the two layers will be (close together / far apart), and in summer (close together / far apart), because ...
"""

RUN_2_CODE = """
atlantic = places["North Atlantic"]
weather = make_forcing(atlantic)  # made once: both models get the same heating, wind and storms
runs[2] = {"Energy budget": run_column(atlantic, weather, "energy"),
           "PWP": run_column(atlantic, weather, "pwp")}
plot_year(runs[2], atlantic)
"""

RUN_2_DIFFER = r"""
**How does it differ?**

- In which months are the two models close together? Which process deepens the layer then: one that they share, or
  one that they do not?
- In which months are they apart? Which one is nearer to the map in those months?
- Is there a season in which both miss the map in the same way? What could cause that, if the two rules are different?
"""

RUN_3 = r"""
### Run 3. The Arabian Sea
"""

RUN_3_GAPS = r"""
The layer will be deep in the months of ... The model with the deeper layer will be ..., because ...
"""

RUN_3_CODE = """
arabian = places["Arabian Sea"]
weather = make_forcing(arabian)   # made once, for both models
runs[3] = {"Energy budget": run_column(arabian, weather, "energy"),
           "PWP": run_column(arabian, weather, "pwp")}
plot_year(runs[3], arabian)
"""

RUN_3_DIFFER = r"""
**How does it differ?**

- The layer can be deep twice in a year here. Which of the two times goes with strong wind, and which with cooling?
- Compare the two models with each other, season by season, and then with the map.
- Did the models agree and differ where you said they would?

To try another place, copy the cell of run 3. Change the name of the place, and write `runs[5]` wherever the cell has
`runs[3]`.
"""

RUN_4 = r"""
### Run 4. Storms off

Now take the made-up gusts away in both places, and leave the smooth monthly wind. Over a long time, the average
push of the wind is the same as before.

The figure has one panel for each place and model. Thick lines with filled markers are the runs you have already
made, with storms. Thin lines with open markers are the new runs, without storms.
"""

RUN_4_GAPS = r"""
The model that changes more without storms will be ..., and the place where it matters more will be ..., because ...
"""

RUN_4_CODE = """
stormy = {"North Atlantic": runs[2], "Arabian Sea": runs[3]}
calm = {}
for name in stormy:
    weather = make_forcing(places[name], storms=False)  # made once, for both models
    calm[name] = {"Energy budget": run_column(places[name], weather, "energy"),
                  "PWP": run_column(places[name], weather, "pwp")}
runs[4] = calm
plot_storms(stormy, calm, places)
"""

RUN_4_DIFFER = r"""
**Which cares more, and why?** Compare across a row to see the two models at one place, and down a column to see one
model at two places.

- Which model changes more, and at which place? In which months?
- Is there a place or a season where the storms hardly matter to either model? What does the mixing there?
- *Energy budget:* what does the smooth wind still give the ocean every hour?
- *PWP:* the smooth wind pushes the same way day after day, while the Coriolis effect keeps turning the current. What
  happens to the speed of the current? What does a gust change?
- Remember that the storms were made up. What does that mean for a result that depends on them?
"""

JUDGE = r"""
### Judge

First write down what you found: the deepest month and its depth, from the lines printed with runs 2, 3 and 4.

| Place | Map | Energy budget, storms | PWP, storms | Energy budget, no storms | PWP, no storms |
|---|---|---|---|---|---|
| North Atlantic | | | | | |
| Arabian Sea | | | | | |

Now judge the two models. Double-click the table to fill it in, or copy it to paper. For the first question, look for
everything the rule needs: numbers, places, history. The deepest month is not everything: look at the other seasons too.

| Model | What must it be told? | What does it get right? | What does it get wrong? | What would you measure to choose? |
|---|---|---|---|---|
| Energy budget | | | | |
| PWP | | | | |
"""

DISCUSS = r"""
### Discuss

1. The one constant of the energy budget was chosen by eye, with these same maps in view. The two numbers of PWP were
   not. Does a good fit count equally for both?
2. Pick one month in which the two models agree. Is their agreement evidence that they are right? Which of the shared
   parts in section 1 could explain it?
3. The maps come from an ocean model too. What would you need before you said that one of these models fails?
4. You need the depth of the winter layer in the North Atlantic, and somebody else needs the summer layer in the
   Arabian Sea. Would you both use the same model? What result would change your mind?

*Double-click here and write your answers:* ...
"""


def build():
    """The notebook."""
    plumbing, energy, pwp = core_cells(["energy", "pwp"])
    plumbing.source = plumbing.source.rstrip("\n") + "\n" + TOOLS.rstrip("\n")

    def experiment(expect, gaps, run, differ):
        return [md(expect), md(PREDICTION.format(gaps=gaps.strip("\n"))), code(run), md(differ)]

    cells = [md(INTRO.replace("@COLAB_URL@", COLAB_URL)), md(SETUP), plumbing, code(DATA), md(COLUMN),
             md(RULES_IN_WORDS), energy, md(SHEAR), pwp, md(RULE_QUESTIONS), md(ALONE)]
    cells += experiment(RUN_1, RUN_1_GAPS, RUN_1_CODE, RUN_1_DIFFER)
    cells += experiment(KNOBS, KNOBS_GAPS, KNOBS_CODE, KNOBS_DIFFER)
    cells += [md(COMPARE), code(SPREAD, form=True), md(PREDICT)]
    cells += experiment(RUN_2, RUN_2_GAPS, RUN_2_CODE, RUN_2_DIFFER)
    cells += experiment(RUN_3, RUN_3_GAPS, RUN_3_CODE, RUN_3_DIFFER)
    cells += experiment(RUN_4, RUN_4_GAPS, RUN_4_CODE, RUN_4_DIFFER)
    cells += [md(JUDGE), md(DISCUSS)]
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
