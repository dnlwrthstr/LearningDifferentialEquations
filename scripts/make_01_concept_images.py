#!/usr/bin/env python3
"""Concept sheet for notebooks/01_what_is_a_differential_equation.ipynb.

Recomputes every number on the sheet from the notebook's equations (Examples 1 and 2, the
slope-following errors of section 4.4, the equilibria of 4.5, the blow-up times of 4.6 and the
answers of Solutions 2 and 4) and checks them against the values the notebook prints. Everything
is deterministic, so the checks are exact up to the printed rounding. The values are the NOTEBOOK
constants below, copied into this script because committed notebooks carry no outputs: update
them when the notebook's printed numbers change.

Writes notebooks/img/01_what_is_a_differential_equation.png. Runs in a few seconds.

Run from anywhere:  python scripts/make_01_concept_images.py
"""
import numpy as np

from viz_style import (REPO, INK, INK2, MUTED, BLUE, ORANGE, AQUA, new_figure, grid, panel)
from viz_style import save as _save

NOTEBOOKS = REPO / "notebooks"

# Values printed by the notebook.
NOTEBOOK = {
    "x_half": 1.839397, "x_one": 0.676676, "half_life": 0.346574,
    "T10": 45.7516, "time_to_60": 5.5962,
    "euler_error": {10: 1.40e-01, 100: 1.36e-02, 1000: 1.35e-03, 10000: 1.35e-04},
    "equilibria_logistic": {0.0: "unstable", 1.0: "stable"},
    "equilibria_cubic": {-1.0: "unstable", 0.0: "stable", 1.0: "unstable"},
    "blowup_crossing": {1_000: 1.0180, 10_000: 1.0022, 100_000: 1.0003},
    "cake_k": 0.069315, "cake_t40": 30.0000, "c14_age": 9952.8,
}


def follow_slopes(f, t0, x0, t_end, n_steps, stop_above=None):
    """Euler's method, as in section 4.4 of the notebook."""
    h = (t_end - t0) / n_steps
    times, values = [t0], [x0]
    t_now, x_now = t0, x0
    for _ in range(n_steps):
        x_now = x_now + h * f(t_now, x_now)
        t_now = t_now + h
        times.append(t_now)
        values.append(x_now)
        if stop_above is not None and abs(x_now) > stop_above:
            break
    return np.array(times), np.array(values)


# ================================================================ compute
def compute():
    r = {}
    r["x_half"], r["x_one"] = 5 * np.exp(-1.0), 5 * np.exp(-2.0)
    r["half_life"] = np.log(2) / 2
    r["T10"] = 20 + 70 * np.exp(-1.0)
    r["time_to_60"] = 10 * np.log(7 / 4)

    r["euler_error"] = {}
    for n in NOTEBOOK["euler_error"]:
        _, x = follow_slopes(lambda t, x: -2 * x, 0.0, 5.0, 1.0, n)
        r["euler_error"][n] = abs(x[-1] - r["x_one"])

    def classify(f, x_star, h=1e-6):
        slope = (f(x_star + h) - f(x_star - h)) / (2 * h)
        return "stable" if slope < 0 else "unstable"

    r["equilibria_logistic"] = {x: classify(lambda s: s * (1 - s), x) for x in (0.0, 1.0)}
    r["equilibria_cubic"] = {x: classify(lambda s: s ** 3 - s, x) for x in (-1.0, 0.0, 1.0)}

    r["blowup_crossing"] = {}
    for n in NOTEBOOK["blowup_crossing"]:
        times, _ = follow_slopes(lambda t, x: x ** 2, 0.0, 1.0, 2.0, n, stop_above=1e6)
        r["blowup_crossing"][n] = times[-1]

    r["cake_k"] = np.log(2) / 10
    r["cake_t40"] = np.log(8) / r["cake_k"]
    r["c14_age"] = np.log(0.3) / (-np.log(2) / 5730.0)
    return r


def check(r):
    for key in ("x_half", "x_one", "half_life"):
        assert abs(r[key] - NOTEBOOK[key]) < 6e-7, (key, r[key])
    for key in ("T10", "time_to_60", "cake_t40"):
        assert abs(r[key] - NOTEBOOK[key]) < 6e-5, (key, r[key])
    assert abs(r["cake_k"] - NOTEBOOK["cake_k"]) < 6e-7
    assert abs(r["c14_age"] - NOTEBOOK["c14_age"]) < 0.06
    for n, err in NOTEBOOK["euler_error"].items():
        assert abs(r["euler_error"][n] - err) < 0.006 * err, (n, r["euler_error"][n])
    for n, t in NOTEBOOK["blowup_crossing"].items():
        assert abs(r["blowup_crossing"][n] - t) < 6e-5, (n, r["blowup_crossing"][n])
    assert r["equilibria_logistic"] == NOTEBOOK["equilibria_logistic"]
    assert r["equilibria_cubic"] == NOTEBOOK["equilibria_cubic"]


def slope_field(ax, f, t_range, x_range, n=17):
    T, X = np.meshgrid(np.linspace(*t_range, n), np.linspace(*x_range, n))
    t_scale = (t_range[1] - t_range[0]) / n
    x_scale = (x_range[1] - x_range[0]) / n
    dt, dx = np.ones_like(T) / t_scale, f(T, X) / x_scale
    length = np.hypot(dt, dx)
    ax.quiver(T, X, dt / length * t_scale, dx / length * x_scale, angles="xy", scale_units="xy",
              scale=1.4, headwidth=0, headlength=0, headaxislength=0, pivot="middle",
              color=MUTED, width=0.004)


# ================================================================ sheet
def sheet():
    r = compute()
    check(r)
    fig = new_figure("What is a differential equation",
                     "An equation for a function: a rule for how x(t) changes, plus where it starts, "
                     "fixes the whole path")
    gs = grid(fig)

    # [0,0] formulas
    panel(fig.add_subplot(gs[0, 0]), "The language", [
        r"IVP:   $x' = f(t, x)$,   $x(t_0) = x_0$",
        r"order, linear, autonomous ($x' = f(x)$)",
        r"check by substituting: residual $x' - f(t, x) = 0$",
        "",
        r"$x' = kx \;\Rightarrow\; x = x_0 e^{kt}$  (the only solution)",
        r"half-life / doubling time $\ln 2 / |k|$",
        r"cooling: $T = T_{env} + (T_0 - T_{env})\,e^{-kt}$",
        "",
        r"equilibrium $f(x^*) = 0$: stable if $f'(x^*) < 0$",
        r"Picard–Lindelöf: $f$ continuous + Lipschitz",
        r"$\Rightarrow$ exactly one solution near the start",
    ], fontsize=11.5, spacing=0.085)

    # [0,1] slope field
    ax = fig.add_subplot(gs[0, 1])
    slope_field(ax, lambda t, x: t - x, (0, 4), (-2, 4))
    t_line = np.linspace(0, 4, 300)
    for C in (-3, -1.5, 1, 2.5, 4, 5):
        ax.plot(t_line, t_line - 1 + C * np.exp(-t_line), color=BLUE, lw=1.8)
    ax.plot(t_line, t_line - 1, color=ORANGE, lw=2.6)
    ax.text(3.0, 1.2, r"$x = t - 1$", color=ORANGE, fontsize=11,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.text(2.05, 3.55, r"$x = t - 1 + Ce^{-t}$", color=BLUE, fontsize=11,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set_xlim(0, 4)
    ax.set_ylim(-2, 4)
    ax.set_xlabel("t")
    ax.set_ylabel("x")
    ax.set_title(r"Slope field of $x' = t - x$: curves follow it")
    ax.grid(True)

    # [0,2] exponentials
    ax = fig.add_subplot(gs[0, 2])
    t_line = np.linspace(0, 3, 300)
    colors = {1.0: BLUE, 0.5: AQUA, -0.5: INK2, -1.0: ORANGE}
    for rate, color in colors.items():
        ax.plot(t_line, np.exp(rate * t_line), lw=2, color=color, label=f"k = {rate:+.1f}")
    ax.plot([np.log(2)] * 2, [0, 0.5], ":", color=INK)
    ax.plot([0, np.log(2)], [0.5, 0.5], ":", color=INK)
    ax.text(np.log(2) + 0.06, 0.12, r"half-life $\ln 2$", fontsize=10)
    ax.plot([2 * np.log(2)] * 2, [0, 2], ":", color=INK)
    ax.plot([0, 2 * np.log(2)], [2, 2], ":", color=INK)
    ax.text(2 * np.log(2) + 0.06, 1.55, r"doubling $2\ln 2$", fontsize=10)
    ax.set_ylim(0, 5)
    ax.set_xlabel("t")
    ax.set_ylabel("x(t)")
    ax.set_title(r"$x' = kx$ from $x(0) = 1$")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=10)

    # [1,0] logistic
    ax = fig.add_subplot(gs[1, 0])
    logistic = lambda t, x: x * (1 - x)
    for x_start in (0.02, 0.1, 0.4, 1.3, 1.6, -0.02):
        times, values = follow_slopes(logistic, 0.0, x_start, 8.0, 8000, stop_above=2.0)
        ax.plot(times, values, lw=1.8, color=ORANGE if x_start < 0 else BLUE)
    ax.axhline(1, color=INK, lw=1, ls="--")
    ax.axhline(0, color=INK, lw=1, ls=":")
    ax.text(5.6, 1.08, "stable  x* = 1", fontsize=10)
    ax.text(5.6, 0.08, "unstable  x* = 0", fontsize=10)
    ax.set_ylim(-1, 1.7)
    ax.set_xlabel("t")
    ax.set_ylabel("x(t)")
    ax.set_title(r"Logistic $x' = x(1 - x)$: phase line in time")
    ax.grid(True)

    # [1,1] what can go wrong
    sub = gs[1, 1].subgridspec(1, 2, wspace=0.35)
    ax = fig.add_subplot(sub[0, 0])
    t_line = np.linspace(0, 2, 400)
    for c in (0.0, 0.5, 1.0, 1.5):
        ax.plot(t_line, np.where(t_line > c, (t_line - c) ** 3, 0.0), lw=1.8, color=BLUE)
    ax.plot(t_line, 0 * t_line, lw=2.4, color=INK)
    ax.set_xlabel("t")
    ax.set_title(r"$x' = 3x^{2/3}$, $x(0)=0$" + "\nmany solutions", fontsize=11.5)
    ax.grid(True)
    ax = fig.add_subplot(sub[0, 1])
    t_blow = np.linspace(0, 0.9999, 2000)
    ax.semilogy(t_blow, 1 / (1 - t_blow), lw=2, color=ORANGE, label=r"$x' = x^2$")
    t_exp = np.linspace(0, 1.5, 300)
    ax.semilogy(t_exp, np.exp(t_exp), lw=2, color=BLUE, label=r"$x' = x$")
    ax.axvline(1, color=INK, ls="--", lw=1)
    ax.set_ylim(0.8, 1e4)
    ax.set_xlabel("t")
    ax.set_title(r"$x(0) = 1$: blow-up" + "\nat t = 1 (log scale)", fontsize=11.5)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=9.5)

    # [1,2] numbers
    e = r["euler_error"]
    b = r["blowup_crossing"]
    panel(fig.add_subplot(gs[1, 2]), "What the numbers say", [
        rf"$5e^{{-2t}}$: x(1) = {r['x_one']:.6f}, half-life {r['half_life']:.6f}",
        f"coffee 90 → 20 °C, k = 0.1: T(10) = {r['T10']:.2f} °C,",
        f"   60 °C after {r['time_to_60']:.3f} min",
        "",
        f"following slopes, error at t = 1: {e[10]:.2e}, {e[100]:.2e},",
        f"   {e[1000]:.2e}, {e[10000]:.2e}  (10 → 10,000 steps)",
        r"$x^3 - x$: −1, 1 unstable; 0 stable",
        rf"$x' = x^2$ passes $10^6$ at t = {b[1000]:.4f}, {b[10000]:.4f}, {b[100000]:.4f}",
        "",
        f"cake 180 → 100 °C in 10 min: 40 °C at {r['cake_t40']:.0f} min",
        f"30% carbon-14 left: {r['c14_age']:,.0f} years",
    ], fontsize=11, spacing=0.08)

    _save(fig, folder=NOTEBOOKS / "img", name="01_what_is_a_differential_equation.png")


if __name__ == "__main__":
    sheet()
