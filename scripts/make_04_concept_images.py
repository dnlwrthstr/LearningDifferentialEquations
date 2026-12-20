#!/usr/bin/env python3
"""Concept sheet for notebooks/04_second_order_equations.ipynb.

Recomputes every number on the sheet from the notebook's equations (Examples 3 and 4, the energy
runs of 4.5, the heavy-ball counts of 4.6, the pendulum period of Solution 3 and the suspension of
Solution 2) and checks them against the values the notebook prints. Everything is deterministic,
so the checks are exact up to the printed rounding. The values are the NOTEBOOK constants below,
copied into this script because committed notebooks carry no outputs: update them when the
notebook's printed numbers change.

Writes notebooks/img/04_second_order_equations.png. Runs in a few seconds.

Run from anywhere:  python scripts/make_04_concept_images.py
"""
import numpy as np

from viz_style import (REPO, INK, INK2, MUTED, BLUE, ORANGE, AQUA, new_figure, grid, panel)
from viz_style import save as _save

# numpy < 2 fallback: np.trapezoid was called np.trapz
if not hasattr(np, "trapezoid"):
    np.trapezoid = np.trapz

NOTEBOOKS = REPO / "notebooks"

# Values printed by the notebook.
NOTEBOOK = {
    "x5": {0.5: -0.036551, 2.0: 0.040428, 5.0: 0.368239},
    "peak_Omega": 0.989949, "peak_amplitude": 5.0252,
    "euler_overflow_period": 377, "rk4_energy": 0.768158, "leapfrog_min": 0.9753,
    "heavy_ball": {0.0: 1375, 0.81: 158, 0.99: 2733},
    "pendulum_170_ratio": 2.4394, "critical_c": 8000,
}


def oscillator_solution(gamma, omega0, x0, v0):
    discriminant = gamma ** 2 - 4 * omega0 ** 2
    if np.isclose(discriminant, 0.0):
        A, B = x0, v0 + omega0 * x0
        return lambda t: (A + B * t) * np.exp(-omega0 * t)
    if discriminant < 0:
        decay, omega_d = gamma / 2, np.sqrt(omega0 ** 2 - gamma ** 2 / 4)
        A, B = x0, (v0 + decay * x0) / omega_d
        return lambda t: np.exp(-decay * t) * (A * np.cos(omega_d * t) + B * np.sin(omega_d * t))
    r_plus, r_minus = (-gamma + np.sqrt(discriminant)) / 2, (-gamma - np.sqrt(discriminant)) / 2
    A = (v0 - r_minus * x0) / (r_plus - r_minus)
    return lambda t: A * np.exp(r_plus * t) + (x0 - A) * np.exp(r_minus * t)


def steady_amplitude(Omega, gamma, omega0=1.0):
    return 1.0 / np.sqrt((omega0 ** 2 - Omega ** 2) ** 2 + (gamma * Omega) ** 2)


def slowest_decay_rate(gamma, omega0=1.0):
    return -np.max(np.roots([1.0, gamma, omega0 ** 2]).real)


def leapfrog_step(acceleration, x, v, h):
    v_half = v + h / 2 * acceleration(x)
    x_new = x + h * v_half
    return x_new, v_half + h / 2 * acceleration(x_new)


def euler_step(acceleration, x, v, h):
    return x + h * v, v + h * acceleration(x)


def rk4_step(acceleration, x, v, h):
    def f(state):
        return np.array([state[1], acceleration(state[0])])
    s = np.array([x, v])
    k1 = f(s)
    k2 = f(s + h / 2 * k1)
    k3 = f(s + h / 2 * k2)
    k4 = f(s + h * k3)
    s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return s[0], s[1]


def energies(step, h, n_steps):
    x, v = 1.0, 0.0
    out = [1.0]
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(n_steps):
            x, v = step(lambda q: -q, x, v, h)
            out.append(x * x + v * v)
    return np.array(out)


# ================================================================ compute
def compute():
    r = {}
    r["x5"] = {g: oscillator_solution(g, 1.0, 1.0, 0.0)(5.0) for g in NOTEBOOK["x5"]}
    r["peak_Omega"] = np.sqrt(1 - 0.2 ** 2 / 2)
    r["peak_amplitude"] = steady_amplitude(r["peak_Omega"], 0.2)

    h = 2 * np.pi / 20
    n_steps = 20 * 1000
    r["energy"] = {name: energies(step, h, n_steps)
                   for name, step in (("euler", euler_step), ("rk4", rk4_step), ("leapfrog", leapfrog_step))}
    r["euler_overflow_period"] = round(np.argmax(~np.isfinite(r["energy"]["euler"])) / 20)
    r["rk4_energy"] = r["energy"]["rk4"][-1]
    r["leapfrog_min"] = r["energy"]["leapfrog"].min()

    r["heavy_ball"] = {}
    for beta in NOTEBOOK["heavy_ball"]:
        thetas = [1.0, 1.0]
        for _ in range(20000):
            thetas.append(thetas[-1] - 0.01 * thetas[-1] + beta * (thetas[-1] - thetas[-2]))
        thetas = np.abs(np.array(thetas[1:]))
        r["heavy_ball"][beta] = int(np.nonzero(thetas > 1e-6)[0][-1] + 1)

    k = np.sin(np.radians(170) / 2)
    phi = np.linspace(0, np.pi / 2, 200001)
    r["pendulum_170_ratio"] = 4 * np.trapezoid(1 / np.sqrt(1 - k ** 2 * np.sin(phi) ** 2), phi) / (2 * np.pi)
    r["critical_c"] = 2 * np.sqrt(40000 * 400)
    return r


def check(r):
    for g, value in NOTEBOOK["x5"].items():
        assert abs(r["x5"][g] - value) < 6e-7, g
    assert abs(r["peak_Omega"] - NOTEBOOK["peak_Omega"]) < 6e-7
    assert abs(r["peak_amplitude"] - NOTEBOOK["peak_amplitude"]) < 6e-5
    assert r["euler_overflow_period"] == NOTEBOOK["euler_overflow_period"], r["euler_overflow_period"]
    assert abs(r["rk4_energy"] - NOTEBOOK["rk4_energy"]) < 6e-7
    assert abs(r["leapfrog_min"] - NOTEBOOK["leapfrog_min"]) < 6e-5
    assert r["heavy_ball"] == NOTEBOOK["heavy_ball"], r["heavy_ball"]
    assert abs(r["pendulum_170_ratio"] - NOTEBOOK["pendulum_170_ratio"]) < 6e-4
    assert abs(r["critical_c"] - NOTEBOOK["critical_c"]) < 1e-9


# ================================================================ sheet
def sheet():
    r = compute()
    check(r)
    fig = new_figure("Second-order equations",
                     "Position and velocity: oscillation, damping, resonance, an integrator that keeps "
                     "the energy, and momentum as a heavy ball")
    gs = grid(fig)

    # [0,0] formulas
    panel(fig.add_subplot(gs[0, 0]), "The damped oscillator", [
        r"$x'' + \gamma x' + \omega_0^2 x = 0$:  try $e^{rt}$",
        r"$r^2 + \gamma r + \omega_0^2 = 0$  (= eigenvalues of the system)",
        r"$\gamma < 2\omega_0$: $e^{-\gamma t/2}(A\cos\omega_d t + B\sin\omega_d t)$",
        r"$\gamma = 2\omega_0$: $(A + Bt)e^{-\omega_0 t}$, fastest return",
        r"$\gamma > 2\omega_0$: $Ae^{r_+t} + Be^{r_-t}$, slow crawl",
        r"$E = \frac{1}{2}v^2 + \frac{1}{2}\omega_0^2x^2$,  $E' = -\gamma v^2$",
        r"forced: amplitude $F/\sqrt{(\omega_0^2-\Omega^2)^2 + \gamma^2\Omega^2}$",
        r"heavy ball: $\theta'' + \gamma\theta' + \nabla L = 0$,",
        r"   $\eta = h^2$, $\beta = 1 - \gamma h$  (Polyak momentum)",
    ], fontsize=11, spacing=0.098)

    # [0,1] regimes
    ax = fig.add_subplot(gs[0, 1])
    t_line = np.linspace(0, 15, 600)
    for gamma, color, label in ((0.5, BLUE, "γ = 0.5 under"), (2.0, AQUA, "γ = 2 critical"), (5.0, ORANGE, "γ = 5 over")):
        ax.plot(t_line, oscillator_solution(gamma, 1.0, 1.0, 0.0)(t_line), color=color, lw=2, label=label)
    ax.plot(t_line, np.exp(-0.25 * t_line), ":", color=BLUE, lw=1)
    ax.plot(t_line, -np.exp(-0.25 * t_line), ":", color=BLUE, lw=1)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("t")
    ax.set_ylabel("x(t)")
    ax.set_title(r"Three regimes, $\omega_0 = 1$, $x_0 = 1$ at rest")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=9.5)

    # [0,2] decay rate
    ax = fig.add_subplot(gs[0, 2])
    gammas = np.linspace(0.05, 8, 400)
    ax.plot(gammas, [slowest_decay_rate(g) for g in gammas], color=BLUE, lw=2.2)
    ax.axvline(2, color=INK, ls="--", lw=1)
    ax.text(2.15, 1.03, "critical γ = 2", fontsize=10, color=INK2)
    ax.set_ylim(0, 1.15)
    ax.set_xlabel(r"damping $\gamma$")
    ax.set_ylabel("rate of the slowest term")
    ax.set_title("Decay rate peaks at critical damping")
    ax.grid(True)

    # [1,0] resonance
    ax = fig.add_subplot(gs[1, 0])
    Omegas = np.linspace(0, 3, 800)
    for gamma, color in ((0.05, ORANGE), (0.2, BLUE), (0.5, AQUA), (1.5, INK2)):
        ax.semilogy(Omegas, steady_amplitude(Omegas, gamma), color=color, lw=2, label=f"γ = {gamma}")
    ax.plot(r["peak_Omega"], r["peak_amplitude"], "o", color=INK, markersize=6)
    ax.set_xlabel(r"driving frequency $\Omega$")
    ax.set_ylabel("steady amplitude")
    ax.set_title(r"Resonance near $\Omega = \omega_0 = 1$")
    ax.grid(True, which="both")
    ax.legend(loc="upper right", fontsize=9.5)

    # [1,1] energy
    ax = fig.add_subplot(gs[1, 1])
    periods = np.arange(20 * 1000 + 1) / 20
    for name, color in (("euler", ORANGE), ("rk4", BLUE), ("leapfrog", AQUA)):
        energy = np.where(np.isfinite(r["energy"][name]), r["energy"][name], 10.0)
        ax.plot(periods, np.minimum(energy, 10.0), color=color, lw=1.4, label=name)
    ax.axhline(1, color=INK, ls="--", lw=1)
    ax.set_ylim(0.6, 1.3)
    ax.set_xlabel("periods (20 steps each)")
    ax.set_ylabel("energy (axis from 0.6)")
    ax.set_title(r"$x'' = -x$: only leapfrog keeps the energy")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=9.5)

    # [1,2] numbers
    hb = r["heavy_ball"]
    panel(fig.add_subplot(gs[1, 2]), "What the numbers say", [
        f"x(5) from x0 = 1: under {r['x5'][0.5]:+.4f}, critical {r['x5'][2.0]:+.4f},",
        f"   over {r['x5'][5.0]:+.4f}",
        f"γ = 0.2: peak amplitude {r['peak_amplitude']:.3f} at Ω = {r['peak_Omega']:.4f}",
        f"1000 periods: Euler overflows after {r['euler_overflow_period']},",
        f"   RK4 energy {r['rk4_energy']:.3f}, leapfrog stays in [{r['leapfrog_min']:.3f}, 1]",
        "heavy ball on θ²/2, η = 0.01, iterations to 1e-6:",
        f"   β = 0: {hb[0.0]:,}   β = 0.81: {hb[0.81]}   β = 0.99: {hb[0.99]:,}",
        f"pendulum at 170°: period × {r['pendulum_170_ratio']:.2f} of small-angle",
        f"car suspension: critical damping c = {r['critical_c']:,.0f} N·s/m",
    ], fontsize=10.8, spacing=0.085)

    _save(fig, folder=NOTEBOOKS / "img", name="04_second_order_equations.png")


if __name__ == "__main__":
    sheet()
