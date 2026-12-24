"""Check the one-column ocean in notebooks/column_core.py on the runs that the class makes.

    python scripts/check_columns.py places
    python scripts/check_columns.py class7
    python scripts/check_columns.py sensitivity

``places``: is the deep layer of each pair of places the one that is observed to be deep?
``class7``: do three runs of the North Pacific, two of them with a change, keep to their limits?
``sensitivity``: does the depth depend on the thickness of the layers or on the time step?

Each prints a table and exits with status 1 if its check fails. Depths are monthly means over the
last year of a two-year run, in metres. ``places`` also reports, without judging it, how often the
pwp rule used every pass that one time step allows. The three can run at the same time; share the
processors between them with ``--workers``. Needs data/forcing_2011.nc, which is not in the
repository. ``class7`` also needs data/reference_2011.json, which is not there either: its key
"class7_limits" has the limits, by name of case, as {"above": m, "below": m} or one of the two.
Neither the limits nor what the runs give may be written here, because students can read this file.
"""

import argparse
import builtins
import contextlib
import io
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))

import column_core  # noqa: E402
from column_core import load_places, make_forcing, run_column  # noqa: E402

WOCE_SITES = ROOT / "data" / "woce_sites.nc"
FORCING = ROOT / "data" / "forcing_2011.nc"
REFERENCE = ROOT / "data" / "reference_2011.json"
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()

RULES = ("energy", "pwp")
PAIRS = (("North Atlantic", "North Pacific"),  # the first of each pair is observed to be deeper
         ("Southeast Pacific", "South of Indian Ocean"))

CLASS7_SEEDS = (1, 2, 3, 4, 5)
CLASS7_CASES = {  # name: (salinity, place that supplies heating and wind)
    "as is": (None, "North Pacific"),
    "uniform salinity": ("uniform", "North Pacific"),
    "Atlantic heating and wind": (None, "North Atlantic"),
}

SENSITIVITY_PLACES = ("Arabian Sea", "North Pacific")
SENSITIVITY_SEEDS = (1, 2, 3)
GRIDS = ((5.0, 3600.0), (2.5, 3600.0), (5.0, 1800.0), (2.5, 1800.0))  # layer (m), step (s)
HALVINGS = ((0, 1), (2, 3), (0, 2), (1, 3))  # pairs of GRIDS: halved layer twice, step twice


def run_case(case):
    """Monthly depths of one run, and whether its mixed layer reached the bottom.

    ``case`` is (place, place that supplies heating and wind, salinity, rule, seed, dz, dt).
    """
    place, source, salinity, rule, seed, dz, dt = case
    places = load_places(WOCE_SITES, FORCING)
    forcing = make_forcing(places[source], seed=seed, dt=dt)
    with contextlib.redirect_stdout(io.StringIO()):  # the tables mark runs that hit the bottom
        run = run_column(places[place], forcing, rule, salinity=salinity, dz=dz)
    return run.monthly_mld, run.hit_floor


@contextlib.contextmanager
def count_full_steps():
    """Counts, in ``.full``, the time steps in which the pwp rule uses all MOST_PASSES passes.

    The passes are a ``for`` loop over range(MOST_PASSES) that stops early once every pair of
    layers is steady. While this is active, the model sees a range that notices when such a loop
    runs to its end. Nothing in the results changes.
    """
    count = SimpleNamespace(full=0)

    def watched(*args):
        yield from builtins.range(*args)
        if args == (column_core.MOST_PASSES,):
            count.full += 1

    column_core.range = watched
    try:
        yield count
    finally:
        del column_core.range


def run_case_and_count(case):
    """The result of ``run_case``, and the share of time steps that used every pass."""
    with count_full_steps() as count:
        result = run_case(case)
    steps = round(2 * column_core.YEAR * 86400 / case[-1])
    return result, count.full / steps


def run_all(cases, workers, function=run_case):
    """Results of ``function`` by case."""
    with ProcessPoolExecutor(workers) as pool:
        return dict(zip(cases, pool.map(function, cases)))


def verdict(ok):
    return "pass" if ok else "FAIL"


def deepest(result):
    """The deepest month, for a table: depth, month, and a star if the bottom was reached."""
    depths, hit_floor = result
    return f"{depths.max():.0f} {MONTHS[depths.argmax()]}{'*' if hit_floor else ''}"


def places_pass(depth):
    """``depth``: deepest monthly depth by place. True if each pair is in the right order."""
    return all(depth[deep] > depth[shallow] for deep, shallow in PAIRS)


def read_limits(path):
    """The limits of ``class7`` by case. Exits with a message if the file does not have them."""
    try:
        limits = json.loads(path.read_text())["class7_limits"]
        good = set(limits) == set(CLASS7_CASES) and all(
            limit and set(limit) <= {"above", "below"}
            and all(isinstance(value, (int, float)) for value in limit.values())
            for limit in limits.values())
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        good = False
    if not good:
        sys.exit(f"{path} is missing, or it has no usable \"class7_limits\". It is not in the "
                 "repository; get it from the teacher. The top of this script says what it holds.")
    return limits


def class7_pass(depth, limits):
    """``depth``: deepest monthly depth by case, for one rule and seed. True if all keep to ``limits``."""
    return all(limit.get("above", -np.inf) < depth[case] < limit.get("below", np.inf)
               for case, limit in limits.items())


def sensitivity_pass(coarse, fine):
    """For each month, True if halving moved the depth by less than 10% or less than 5 m."""
    moved = np.abs(fine - coarse)
    return (moved < 0.1 * coarse) | (moved < 5)


def check_places(workers):
    places = load_places(WOCE_SITES, FORCING)
    cases = {(name, rule): (name, name, None, rule, 1, 5.0, 3600.0)
             for name in places for rule in RULES}
    counted = run_all(list(cases.values()), workers, run_case_and_count)
    results = {case: result for case, (result, _) in counted.items()}
    print("Deepest monthly mean (m), seed 1; * reached the bottom. Last column: share of the time"
          f"\nsteps in which pwp used all {column_core.MOST_PASSES} passes (reported only)")
    print(f"{'':24}{'map':>10}{'energy':>10}{'pwp':>10}{'all passes':>12}")
    for name, place in places.items():
        row = [deepest((place.mld, False))]
        row += [deepest(results[cases[name, rule]]) for rule in RULES]
        full = counted[cases[name, "pwp"]][1]
        print(f"{name:24}" + "".join(f"{cell:>10}" for cell in row) + f"{full:>12.2%}")
    ok = True
    for rule in RULES:
        depth = {name: results[cases[name, rule]][0].max() for name in places}
        rule_ok = places_pass(depth)
        ok = ok and rule_ok
        for deep, shallow in PAIRS:
            print(f"{rule}: {deep} {depth[deep]:.0f}, {shallow} {depth[shallow]:.0f}: "
                  f"{verdict(depth[deep] > depth[shallow])}")
    return ok


def check_class7(workers):
    limits = read_limits(REFERENCE)

    def case(name, rule, seed):
        salinity, source = CLASS7_CASES[name]
        return ("North Pacific", source, salinity, rule, seed, 5.0, 3600.0)

    runs = [(rule, seed) for rule in RULES for seed in CLASS7_SEEDS]
    results = run_all([case(name, *run) for run in runs for name in CLASS7_CASES], workers)
    print("North Pacific, deepest monthly mean (m); * reached the bottom")
    print("Passes when: " + ", ".join(
        f"{name} " + " and ".join(f"{side} {value:g}" for side, value in limits[name].items())
        for name in CLASS7_CASES))
    print(f"{'rule':8}{'seed':>4}" + "".join(f"{name:>28}" for name in CLASS7_CASES))
    ok = True
    for run in runs:
        three = [results[case(name, *run)] for name in CLASS7_CASES]
        run_ok = class7_pass({name: depths.max() for name, (depths, _) in zip(CLASS7_CASES, three)}, limits)
        ok = ok and run_ok
        print(f"{run[0]:8}{run[1]:>4}" + "".join(f"{deepest(r):>28}" for r in three)
              + f"  {verdict(run_ok)}")
    return ok


def check_sensitivity(workers):
    def case(name, rule, seed, grid):
        return (name, name, None, rule, seed, *grid)

    runs = [(name, rule, seed) for rule in RULES for name in SENSITIVITY_PLACES
            for seed in SENSITIVITY_SEEDS]
    slow_first = [case(*run, grid) for grid in GRIDS[::-1] for run in runs[::-1]]
    results = run_all(slow_first, workers)

    print("Monthly mean depth (m); * reached the bottom")
    print(f"{'':32}{'layer':>6}{'step':>7}" + "".join(f"{month:>6}" for month in MONTHS))
    for run in runs:
        for dz, dt in GRIDS:
            depths, hit_floor = results[case(*run, (dz, dt))]
            name = "{1:7}{0:15}seed {2}".format(*run)
            print(f"{name:32}{dz:>6}{dt / 60:>4.0f}min" + "".join(f"{d:6.0f}" for d in depths)
                  + "*" * hit_floor)

    print("\nLargest change in any month, in m and in % (not always the same month). Energy passes"
          "\nwhen each month moves by < 10% or < 5 m; pwp is reported only.")
    ok = True
    for run in runs:
        for a, b in HALVINGS:
            coarse, fine = (results[case(*run, GRIDS[k])][0] for k in (a, b))
            months = sensitivity_pass(coarse, fine)
            moved = np.abs(fine - coarse)
            what = "layer" if GRIDS[a][0] != GRIDS[b][0] else "step"
            other = f"{GRIDS[a][1] / 60:.0f} min" if what == "layer" else f"{GRIDS[a][0]} m"
            over = " ".join(MONTHS[m] for m in np.nonzero(~months)[0]) or "none"
            result = "reported"
            if run[1] == "energy":
                result = verdict(months.all())
                ok = ok and bool(months.all())
            name = "{1:7}{0:15}seed {2}".format(*run)
            print(f"{name:32}halve {what:5} (at {other:6}) {moved.max():5.1f} m "
                  f"{100 * (moved / coarse).max():5.1f}%  over the limit: {over}  {result}")
    return ok


CHECKS = {"places": check_places, "class7": check_class7, "sensitivity": check_sensitivity}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("check", choices=CHECKS)
    parser.add_argument("--workers", type=int, default=6, help="processes to use (default 6)")
    args = parser.parse_args()
    if not FORCING.exists():
        sys.exit(f"{FORCING} is missing. It is not in the repository; make it with "
                 "scripts/extract_column_data.py.")
    start = time.time()
    ok = CHECKS[args.check](args.workers)
    print(f"\n{args.check}: {verdict(ok)} ({time.time() - start:.0f} s)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
