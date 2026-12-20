#!/usr/bin/env python3
"""Concept sheet for notebooks/02_first_order_equations_by_hand.ipynb.

Recomputes every number on the sheet from the notebook's equations and seeds (Examples 1 and 3-6,
the low-pass measurements of Solution 4, the mixing tank of Solution 3, the extinction time of
Solution 6, the moving average of section 5.5) and checks them against the values the notebook
prints. Everything is deterministic, so the checks are exact up to the printed rounding. The
values are the NOTEBOOK constants below, copied into this script because committed notebooks
carry no outputs: update them when the notebook's printed numbers change.

Writes notebooks/img/02_first_order_equations_by_hand.png. Runs in a few seconds.

Run from anywhere:  python scripts/make_02_concept_images.py
"""
import numpy as np

from viz_style import (REPO, INK, INK2, MUTED, BLUE, ORANGE, AQUA, new_figure, grid, panel)
from viz_style import save as _save

NOTEBOOKS = REPO / "notebooks"

# Values printed by the notebook.
NOTEBOOK = {
    "ex1_x2": 14.778112, "ex4_x2": 1.666667, "ex5_x4": 45.0853, "ex5_t_star": 4.394449,
    "ex5_t90": 8.788898,
    "ema_discrete_10": 0.651322, "ema_continuous_10": 0.632121,
    "lowpass": {0.5: (0.8945, 0.4638), 1.0: (0.7072, 0.7853), 4.0: (0.2426, 1.3270)},
    "mixing_Q30": 22.5594, "mixing_t40": 80.4719, "extinction": 5.1441,
}


def follow_slopes(f, t0, x0, t_end, n_steps):
    """Euler's method, as in notebook 01, section 4.4."""
    h = (t_end - t0) / n_steps
    times, values = [t0], [x0]
    t_now, x_now = t0, x0
    for _ in range(n_steps):
        x_now = x_now + h * f(t_now, x_now)
        t_now = t_now + h
        times.append(t_now)
        values.append(x_now)
    return np.array(times), np.array(values)


def logistic_solution(t, r, K, x0):
    return K / (1 + (K - x0) / x0 * np.exp(-r * t))


# ================================================================ compute
def compute():
    r = {}
    r["ex1_x2"] = 2 * np.exp(2.0)
    r["ex4_x2"] = 4 / 3 + 2 / 6
    r["ex5_x4"] = logistic_solution(4.0, 0.5, 100.0, 10.0)
    r["ex5_t_star"] = np.log(9) / 0.5
    r["ex5_t90"] = np.log(81) / 0.5
    r["ema_discrete_10"] = 1 - 0.9 ** 10
    r["ema_continuous_10"] = 1 - np.exp(-1.0)
    r["mixing_Q30"] = 50 * (1 - np.exp(-30 / 50))
    r["mixing_t40"] = 50 * np.log(5)
    d = np.sqrt(0.3 - 0.25)
    r["extinction"] = np.arctan(1 / (2 * d)) / d

    # Solution 4: amplitude and lag measured from the slope follower, a = 1
    r["lowpass"] = {}
    for omega in NOTEBOOK["lowpass"]:
        period = 2 * np.pi / omega
        t_end = 20.0 + 3 * period
        times, values = follow_slopes(lambda t, x: np.sin(omega * t) - x, 0.0, 0.0, t_end, int(t_end * 2000))
        last = times > t_end - period
        peak = np.argmax(values[last])
        lag = (omega * times[last][peak] - np.pi / 2) % (2 * np.pi)
        r["lowpass"][omega] = (values[last][peak], lag)

    # section 5.5: noisy gradients, beta = 0.9, seed 0
    rng = np.random.default_rng(0)
    steps = np.arange(1, 61)
    gradients = 1.0 + 0.5 * rng.normal(size=len(steps))
    averages, m = [], 0.0
    for g in gradients:
        m = 0.9 * m + 0.1 * g
        averages.append(m)
    averages = np.array(averages)
    r["ema"] = (steps, gradients, averages, averages / (1 - 0.9 ** steps))
    return r


def check(r):
    for key in ("ex1_x2", "ex4_x2", "ex5_t_star", "ex5_t90", "ema_discrete_10", "ema_continuous_10"):
        assert abs(r[key] - NOTEBOOK[key]) < 6e-7, (key, r[key])
    for key in ("ex5_x4", "mixing_Q30", "mixing_t40", "extinction"):
        assert abs(r[key] - NOTEBOOK[key]) < 6e-5, (key, r[key])
    for omega, (amplitude, lag) in NOTEBOOK["lowpass"].items():
        assert abs(r["lowpass"][omega][0] - amplitude) < 6e-5, omega
        assert abs(r["lowpass"][omega][1] - lag) < 6e-5, omega


# ================================================================ sheet
def sheet():
    r = compute()
    check(r)
    fig = new_figure("First-order equations by hand",
                     "Separate the variables or multiply by an integrating factor: "
                     "closed forms for growth, relaxation, the sigmoid and the moving average")
    gs = grid(fig)

    # [0,0] recipes
    panel(fig.add_subplot(gs[0, 0]), "Two recipes", [
        r"separable  $x' = g(t)\,h(x)$:  roots of $h$ are equilibria;",
        r"   $\int dx/h(x) = \int g(t)\,dt + C$   (chain rule)",
        "",
        r"linear  $x' + p(t)\,x = q(t)$:  $\mu = e^{\int p\,dt}$",
        r"   $(\mu x)' = \mu q$   $\Rightarrow$   $x = (\int \mu q\,dt + C)/\mu$",
        "",
        r"$x' = -a(x - b)$:  $x = b + (x_0 - b)e^{-at}$,  $\tau = 1/a$",
        r"response: $x = e^{-at}x_0 + \int_0^t\, e^{-a(t-s)}q(s)\,ds$",
        "",
        r"logistic: $x = K\,\sigma(r(t - t^*))$",
        r"EMA: $m' = (g - m)/\tau$,  $\tau = 1/(1-\beta)$",
    ], fontsize=11.5, spacing=0.08)

    # [0,1] relaxation
    ax = fig.add_subplot(gs[0, 1])
    scaled = np.linspace(0, 5, 300)
    ax.plot(scaled, 2 * (1 - np.exp(-scaled)), color=BLUE, lw=2.4)
    for level, label in ((2 * (1 - np.exp(-1)), "63% at t = τ"), (1.9, "95% at t ≈ 3τ")):
        ax.axhline(level, color=MUTED, ls=":", lw=1.2)
        ax.text(3.2, level - 0.17, label, fontsize=10.5, color=INK2)
    ax.plot([1, 3], [2 * (1 - np.exp(-1)), 2 * (1 - np.exp(-3))], "o", color=ORANGE)
    ax.set_xlabel("t / τ")
    ax.set_ylabel("x")
    ax.set_title(r"Relaxation $x' = -a(x - 2)$, any $a$")
    ax.grid(True)

    # [0,2] logistic collapse
    ax = fig.add_subplot(gs[0, 2])
    s_line = np.linspace(-8, 8, 400)
    ax.plot(s_line, 1 / (1 + np.exp(-s_line)), color=MUTED, lw=6, alpha=0.5, label="sigmoid σ")
    rate, capacity = 0.5, 100.0
    for x0, color in ((2.0, BLUE), (10.0, AQUA), (30.0, ORANGE), (70.0, INK2)):
        shift = np.log((capacity - x0) / x0) / rate
        times = np.linspace(0, 40, 800)
        ax.plot(rate * (times - shift), logistic_solution(times, rate, capacity, x0) / capacity,
                color=color, lw=1.6, label=f"x0 = {x0:g}")
    ax.set_xlim(-8, 8)
    ax.set_xlabel(r"$r(t - t^*)$")
    ax.set_ylabel(r"$x / K$")
    ax.set_title(r"Logistic curves are sigmoids: $\sigma' = \sigma(1-\sigma)$")
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=9.5)

    # [1,0] low-pass
    ax = fig.add_subplot(gs[1, 0])
    omegas = np.logspace(-2, 2, 300)
    ax.loglog(omegas, 1 / np.sqrt(1 + omegas ** 2), color=BLUE, lw=2.2, label=r"$1/\sqrt{1 + \omega^2}$")
    measured = r["lowpass"]
    ax.loglog(list(measured), [v[0] for v in measured.values()], "o", color=ORANGE, markersize=8,
              label="measured (Solution 4)")
    ax.set_xlabel(r"input frequency $\omega$")
    ax.set_ylabel("steady-state amplitude")
    ax.set_title(r"$x' + x = \sin\omega t$: a low-pass filter")
    ax.grid(True, which="both")
    ax.legend(loc="lower left", fontsize=10)

    # [1,1] moving average
    ax = fig.add_subplot(gs[1, 1])
    steps, gradients, averages, corrected = r["ema"]
    ax.plot(steps, gradients, ".", color=MUTED, label="gradients")
    ax.plot(steps, averages, color=BLUE, lw=2, label=r"$m_n$, $\beta = 0.9$")
    ax.plot(steps, corrected, color=ORANGE, lw=2, label=r"$m_n / (1 - \beta^n)$")
    t_line = np.linspace(0, 60, 300)
    ax.plot(t_line, 1 - np.exp(-t_line / 10), "--", color=INK, lw=1.4, label=r"$1 - e^{-t/10}$")
    ax.set_xlabel("step n")
    ax.set_title("Momentum's average is a linear ODE")
    ax.set_ylim(-0.3, 2.6)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=9, ncol=2)

    # [1,2] numbers
    lp = r["lowpass"]
    panel(fig.add_subplot(gs[1, 2]), "What the numbers say", [
        rf"$x' = tx$, $x(0) = 2$: $2e^{{t^2/2}}$, x(2) = {r['ex1_x2']:.4f}",
        rf"$x' + x/t = t$, $x(1) = 1$: $t^2/3 + 2/(3t)$, x(2) = {r['ex4_x2']:.4f}",
        f"logistic r = 0.5, K = 100, x0 = 10: x(4) = {r['ex5_x4']:.2f},",
        f"   half capacity at {r['ex5_t_star']:.3f}, 90% at {r['ex5_t90']:.3f} = 2 t*",
        f"EMA after 10 steps: {r['ema_discrete_10']:.4f} vs continuous {r['ema_continuous_10']:.4f}",
        rf"low-pass, $\omega$ = 4: amplitude {lp[4.0][0]:.4f}, lag {lp[4.0][1]:.3f} rad",
        "",
        f"mixing tank: Q(30) = {r['mixing_Q30']:.2f} kg, 40 kg at {r['mixing_t40']:.2f} min",
        f"harvest H = 0.3 > 1/4: extinct at t = {r['extinction']:.3f}",
    ], fontsize=11, spacing=0.085)

    _save(fig, folder=NOTEBOOKS / "img", name="02_first_order_equations_by_hand.png")


if __name__ == "__main__":
    sheet()
