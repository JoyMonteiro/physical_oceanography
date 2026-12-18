"""Render a climt-fv ``ModeRun`` as a movie of sea level d (cm) with current
arrows, a calibration arrow, a day counter and the wind structure."""

import math

import matplotlib.pyplot as plt
import numpy as np
from climt_fv.shallow_water.params import wind_profile
from matplotlib.animation import FuncAnimation
from matplotlib.ticker import MaxNLocator

_DAY = 86400.0
_CAL_SPEED = 0.1  # calibration arrow, m s⁻¹ (10 cm s⁻¹)
_N_BINS = 21     # colour bins; odd, so that the middle bin straddles 0 and round-off stays white
_AX_WIDTH = 7.0  # in, the map's width within a 9-in figure (the colour bar takes the rest)


def velocity_at_centres(u, v, domain):
    """u (ny, n_u) and v (ny + 1, nx) face fields averaged to cell centres."""
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    if domain.periodic_x:
        uc = 0.5 * (u + np.roll(u, -1, axis=1))
    else:
        uc = 0.5 * (u[:, :-1] + u[:, 1:])
    return uc, 0.5 * (v[:-1] + v[1:])


def arrow_vectors(u, v, sqrt_arrows=False):
    """Arrow components; with ``sqrt_arrows`` (C.9) (u, v)/|u|^{1/2}, so the
    arrow length is the square root of the speed (zero speed gives zero)."""
    if not sqrt_arrows:
        return u, v
    speed = np.hypot(u, v)
    scale = np.where(speed > 0, 1.0 / np.sqrt(np.where(speed > 0, speed, 1.0)), 0.0)
    return u * scale, v * scale


def _wind_arrows(domain, winds, every):
    """Static wind-structure arrows τ₀XY (N m⁻²) at a sparse set of centres."""
    lon, lat = domain.lon_c[::every], domain.lat_c[::every]
    x, y = domain.x_of(lon), domain.y_of(lat)
    tx = np.zeros((lat.size, lon.size))
    ty = np.zeros_like(tx)
    for w in winds:
        field = w.tau0 * np.outer(wind_profile(y, w.y_m, w.dy, "none", w.y_plateau),
                                  wind_profile(x, w.x_m, w.dx, w.x_flat))
        if w.component == "x":
            tx += field
        else:
            ty += field
    return lon, lat, tx, ty


def sea_level_movie(run, domain, *, mode_index=0, arrows=True, arrow_every=None,
                    sqrt_arrows=False, vmax=None, winds=(), title=""):
    """A FuncAnimation of sea level d (cm) of mode ``mode_index`` of ``run``.

    Besides the FuncAnimation interface it carries ``figure``, ``set_frame(i)``
    (draw frame i, as the player does), ``quiver`` (the current arrows, or
    None) and ``levels`` (the colour levels, cm)."""
    fr = run.frames[mode_index]
    d_cm = 100.0 * np.asarray(fr["d"], dtype=np.float64)
    n = d_cm.shape[0]
    if vmax is None:
        vmax = float(np.max(np.abs(d_cm))) or 1.0
    levels = np.linspace(-vmax, vmax, _N_BINS + 1)
    lon, lat = domain.lon_c, domain.lat_c
    if arrow_every is None:
        arrow_every = max(1, max(lon.size, lat.size) // 25)
    s = slice(None, None, arrow_every)

    # Height from the basin's aspect (equal axes), plus room for the title, keys and labels.
    aspect = (domain.lat_n - domain.lat_s) / (domain.lon_e - domain.lon_w)
    fig, ax = plt.subplots(figsize=(9, min(7.0, max(3.0, _AX_WIDTH * aspect + 1.6))), layout="constrained")
    shade = dict(levels=levels, cmap="RdBu_r", extend="both", zorder=0)  # zorder 0: arrows stay on top
    cf = ax.contourf(lon, lat, d_cm[0], **shade)
    ticks = [t for t in MaxNLocator(nbins=8, symmetric=True).tick_values(-vmax, vmax) if abs(t) <= vmax * (1 + 1e-9)]
    fig.colorbar(cf, ax=ax, label="sea level d (cm)", ticks=ticks)
    ax.set_aspect("equal")
    ax.set_xlabel("longitude (°E)")
    ax.set_ylabel("latitude (°N)")
    if title:
        ax.set_title(title, pad=22)  # room for the arrow keys drawn just above the map
    day = ax.text(0.02, 0.96, "", transform=ax.transAxes, va="top",
                  bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))

    if winds:
        w_every = max(1, 2 * arrow_every)
        wl, wp, tx, ty = _wind_arrows(domain, winds, w_every)
        tau_key = max(abs(w.tau0) for w in winds) or 1.0   # the key shows the strongest wind's τ₀
        # A fixed scale (τ₀ spans one wind-arrow spacing): matplotlib's autoscale divides by zero
        # when the sparse sample misses a narrow wind patch.
        wq = ax.quiver(wl, wp, tx, ty, color="tab:green", alpha=0.6, width=0.004, zorder=2,
                       angles="xy", scale_units="xy", scale=tau_key / (w_every * domain.res))
        ax.quiverkey(wq, 0.85, 1.03, tau_key, f"wind {tau_key:g} N m⁻²", labelpos="W", color="tab:green")

    quiver = None
    if arrows:
        # One scale for the whole run: the longest arrow of any frame spans one
        # arrow spacing (degrees); a run that is all at rest falls back to 1.
        longest = 0.0
        for i in range(n):
            uc, vc = velocity_at_centres(fr["u"][i], fr["v"][i], domain)
            longest = max(longest, float(np.max(np.hypot(*arrow_vectors(uc[s, s], vc[s, s], sqrt_arrows)))))
        spacing = arrow_every * domain.res
        scale = longest / spacing if longest > 0 and np.isfinite(longest) else 1.0
        uc, vc = velocity_at_centres(fr["u"][0], fr["v"][0], domain)
        qu, qv = arrow_vectors(uc[s, s], vc[s, s], sqrt_arrows)
        quiver = ax.quiver(lon[s], lat[s], qu, qv, color="k", width=0.003,
                           angles="xy", scale_units="xy", scale=scale, zorder=3)
        cal = math.sqrt(_CAL_SPEED) if sqrt_arrows else _CAL_SPEED
        ax.quiverkey(quiver, 0.15, 1.03, cal, "10 cm s⁻¹", labelpos="E")

    state = {"cf": cf}

    def update(i):
        state["cf"].remove()
        state["cf"] = ax.contourf(lon, lat, d_cm[i], **shade)
        day.set_text(f"day {run.t[i] / _DAY:.1f}")
        if quiver is not None:
            uc, vc = velocity_at_centres(fr["u"][i], fr["v"][i], domain)
            quiver.set_UVC(*arrow_vectors(uc[s, s], vc[s, s], sqrt_arrows))
        return []

    update(0)
    anim = FuncAnimation(fig, update, frames=n, interval=150, blit=False)
    anim.figure = fig
    anim.set_frame = update
    anim.quiver = quiver
    anim.levels = levels
    plt.close(fig)
    return anim


def show(anim, embed_limit=200.0):
    """The animation as IPython HTML (JavaScript player).

    ``embed_limit`` (MB) replaces matplotlib's 20 MB default, which silently
    truncates the player for real runs; 200 MB covers the rendered output of
    runs within the driver's 1 GB frame budget. It is set only for this call."""
    import matplotlib as mpl
    from IPython.display import HTML

    with mpl.rc_context({"animation.embed_limit": embed_limit}):
        return HTML(anim.to_jshtml())


def save_mp4(anim, path, fps=8):
    """Write the animation to ``path`` as MP4 (needs ffmpeg)."""
    anim.save(path, writer="ffmpeg", fps=fps)
