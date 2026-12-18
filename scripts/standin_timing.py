"""Stand-in for a Colab timing of one movie of a notebook build script.

    python scripts/standin_timing.py notebooks/build_02_waves.py 7.2b

Runs the movie's cells (imports, setup, knobs, run, show: ``timing_cells`` of the build script) in a
fresh Python process limited to 2 threads, checks with ``ps`` that the process stays at or below 200%
CPU, and prints the wall time of the run and show cells, and of the check cell where the movie has one
(JAX compilation and the movie's rendering included), and 2× that, the stand-in for Colab's free CPU
(2 vCPUs; spec §9a.2). Pass ``--days D`` to override the movie's run length.

The thread limit: the plan's ``OMP_NUM_THREADS=2`` and
``XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"`` are set, but in
jaxlib 0.5.3 they do not limit XLA's CPU thread pool: a 1560 × 312 run used 570% CPU with them
(measured 2026-12-18 on an 11-core M3 Pro). The pool's size comes from ``NPROC`` (or ``PJRT_NPROC``),
read by the PJRT CPU client, so the script sets ``NPROC=2``; with it the same run averages 180%.
As a guard for the threads ``NPROC`` does not cover, the script also throttles the process to 2
CPU-seconds per second, as ``cpulimit`` does: a token bucket, refilled at 2 CPU-s/s and holding 0.1 s of
it, checked every 20 ms, stops the process (SIGSTOP) when it overdraws and continues it (SIGCONT) when the bucket
is refilled. ``--no-throttle`` turns the guard off. Needs psutil.
"""

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import time

import psutil

CHILD = r'''
import json, sys, time
cells = json.load(open(sys.argv[1]))
ns = {"__name__": "__main__"}
times, html = {}, []
for label, src in cells:
    print("CELL " + label, flush=True)
    t0 = time.perf_counter()
    if label == "show":   # keep the size of the HTML the notebook would embed
        exec("_show = show\ndef show(anim, **kw):\n    h = _show(anim, **kw)\n    _html.append(len(h.data))\n"
             "    return h", ns)
        ns["_html"] = html
    exec(compile(src, f"<{label}>", "exec"), ns)
    times[label] = time.perf_counter() - t0
print("TIMES " + json.dumps({"times": times, "html_bytes": sum(html)}), flush=True)
'''

ENV = {"OMP_NUM_THREADS": "2", "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2",
       "NPROC": "2", "JAX_PLATFORMS": "cpu", "MPLBACKEND": "Agg"}
CPU_LIMIT = 200.0
TICK = 0.02  # s, throttle period
BURST = 0.1  # s of CPU at the limit the bucket can hold


def throttle(proc, limit, stop, stats):
    """Keep ``proc`` at ≤ ``limit`` cores until ``stop`` is set: a token bucket that refills at
    ``limit`` CPU-seconds per second and holds at most ``BURST`` seconds' worth, so idle time is not
    banked."""
    ps = psutil.Process(proc.pid)
    last, tokens, cpu_last = time.perf_counter(), 0.0, 0.0
    while not stop.is_set():
        try:
            ct = ps.cpu_times()
        except psutil.NoSuchProcess:
            return
        now = time.perf_counter()
        cpu = ct.user + ct.system
        tokens = min(tokens + limit * (now - last), limit * BURST) - (cpu - cpu_last)
        last, cpu_last = now, cpu
        if tokens < 0:
            pause = -tokens / limit
            try:
                ps.suspend()
                time.sleep(pause)
                ps.resume()
            except psutil.NoSuchProcess:
                return
            stats["paused"] += pause
        else:
            time.sleep(TICK)


def load(path):
    spec = importlib.util.spec_from_file_location("build_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ps_sample(pid):
    """(%cpu, cumulative CPU time in s) of ``pid`` from ``ps``, or None."""
    out = subprocess.run(["ps", "-o", "%cpu=,time=", "-p", str(pid)], capture_output=True, text=True).stdout.split()
    if len(out) != 2:
        return None
    return float(out[0]), ps_seconds(out[1])


def ps_seconds(text):
    """Seconds in ps's ``[[dd-]hh:]mm:ss.ss`` time format."""
    days, _, clock = text.rpartition("-")
    secs = 0.0
    for part in clock.split(":"):
        secs = 60 * secs + float(part)
    return secs + 86400 * float(days or 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("build_script")
    ap.add_argument("movie")
    ap.add_argument("--days", type=float, default=None, help="override the movie's run length (days)")
    ap.add_argument("--no-throttle", action="store_true", help="do not cap the process at 200%% CPU")
    args = ap.parse_args()
    mod = load(args.build_script)
    runs = None
    if args.days is not None:
        runs = {args.movie: (args.days, mod.RUNS[args.movie][1])}
    cells = mod.timing_cells(args.movie, runs)

    with tempfile.TemporaryDirectory() as tmp:
        cells_path = os.path.join(tmp, "cells.json")
        child_path = os.path.join(tmp, "child.py")
        with open(cells_path, "w") as f:
            json.dump(cells, f)
        with open(child_path, "w") as f:
            f.write(CHILD)
        env = {**os.environ, **ENV}
        t0 = time.perf_counter()
        proc = subprocess.Popen([sys.executable, child_path, cells_path], env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        samples = []
        output = []

        current = ["start"]

        def reader():
            for line in proc.stdout:
                if line.startswith("CELL "):
                    current[0] = line[5:].strip()
                else:
                    output.append(line)

        th = threading.Thread(target=reader, daemon=True)
        th.start()
        stop, stats = threading.Event(), {"cpu": 0.0, "paused": 0.0}
        gov = None
        if not args.no_throttle:
            gov = threading.Thread(target=throttle, args=(proc, CPU_LIMIT / 100, stop, stats), daemon=True)
            gov.start()
        watched = psutil.Process(proc.pid)
        while proc.poll() is None:
            smp = ps_sample(proc.pid)
            if smp is not None:
                samples.append((current[0], time.perf_counter(), *smp))
            try:   # measured here, so it is right with or without the throttle
                ct = watched.cpu_times()
                stats["cpu"] = ct.user + ct.system
            except psutil.NoSuchProcess:
                pass
            time.sleep(0.5)
        stop.set()
        th.join()
        if gov is not None:
            gov.join()
        wall = time.perf_counter() - t0

    result = None
    for line in output:
        if line.startswith("TIMES "):
            result = json.loads(line[6:])
        elif "WARNING" in line and "Platform" not in line:
            print(line.rstrip())
        elif not line.startswith(("W0000", "I0000")):
            print("  | " + line.rstrip())
    if proc.returncode != 0 or result is None:
        sys.exit(f"movie {args.movie} failed (exit {proc.returncode})")
    t = result["times"]
    movie = t["run"] + t["show"] + t.get("check", 0.0)   # a check cell, where the notebook has one
    # CPU use over 2-s windows from ps's cumulative CPU time; ps's own %cpu is a near-instantaneous
    # value that also sees the bursts between two throttle pauses, so it is printed but not checked.
    peaks, ps_peak = {}, 0.0
    for i, (label, ts, pct, cpu) in enumerate(samples):
        ps_peak = max(ps_peak, pct)
        j = next((j for j in range(i, len(samples)) if samples[j][1] - ts >= 2.0), None)
        if j is not None:
            rate = 100 * (samples[j][3] - cpu) / (samples[j][1] - ts)
            peaks[label] = max(peaks.get(label, 0.0), rate)
    peak = max(peaks.values()) if peaks else None
    print(f"movie {args.movie}: imports+setup {t['imports'] + t['setup']:.1f} s, run {t['run']:.1f} s "
          f"(compile included), show {t['show']:.1f} s"
          + (f", check {t['check']:.1f} s" if "check" in t else "") + f", process {wall:.1f} s")
    # NPROC=2 sizes JAX's CPU thread pool and is what limits the run to two cores; the throttle is only
    # a guard that catches anything outside that pool. The CPU check below therefore mostly confirms
    # NPROC, and the paused time says how much the guard had to step in (it adds to the wall time).
    guard = "off" if args.no_throttle else f"on, paused the process {stats['paused']:.1f} s " \
        f"({100 * stats['paused'] / wall:.0f}% of the wall time)"
    print(f"  CPU limited by NPROC={ENV['NPROC']} (JAX's CPU pool); 200% throttle guard {guard}")
    print(f"  process CPU time {stats['cpu']:.1f} s (mean {100 * stats['cpu'] / wall:.0f}% of one core)")
    print(f"  embedded movie HTML: {result['html_bytes'] / 1e6:.1f} MB")
    if peak is None:
        print(f"  CPU: too short to check ({len(samples)} ps samples, no 2-s window)")
    else:
        print("  CPU over 2-s windows (ps cumulative time), peak by cell: "
              + ", ".join(f"{k} {v:.0f}%" for k, v in peaks.items()) + f"; ps %cpu peak {ps_peak:.0f}%")
        print(f"  CPU: peak {peak:.0f}% over {len(samples)} ps samples (limit {CPU_LIMIT:.0f}%)"
              f" -> {'OK' if peak <= CPU_LIMIT + 5 else 'OVER'}")
    print(f"  stand-in Colab time 2 × (run + show{' + check' if 'check' in t else ''}) = {2 * movie:.0f} s "
          f"({'under' if 2 * movie < 300 else 'OVER'} the 300 s budget)")
    if peak is not None and peak > CPU_LIMIT + 5:   # 5% for the throttle's granularity and ps's 0.01-s time
        sys.exit(1)


if __name__ == "__main__":
    main()
