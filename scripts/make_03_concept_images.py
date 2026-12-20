#!/usr/bin/env python3
"""Concept sheet for notebooks/03_numerical_methods.ipynb.

Recomputes every number on the sheet from the notebook's equations (Example 1, the convergence
study of 4.2, the cost comparison of 4.3, the stability limits of 4.4, gradient descent in 4.5,
the oscillator of 4.7 and the adaptive solver of Solution 6) and checks them against the values
the notebook prints. Everything is deterministic, so the checks are exact up to the printed
rounding. The values are the NOTEBOOK constants below, copied into this script because committed
notebooks carry no outputs: update them when the notebook's printed numbers change.

Writes notebooks/img/03_numerical_methods.png. Runs in a few seconds (the Euler cost
search of 4.3 takes sixteen million plain-float steps).

Run from anywhere:  python scripts/make_03_concept_images.py
"""
import numpy as np

from viz_style import (REPO, INK, INK2, MUTED, BLUE, ORANGE, AQUA, new_figure, grid, panel)
from viz_style import save as _save

NOTEBOOKS = REPO / "notebooks"

# Values printed by the notebook.
NOTEBOOK = {
    "example1_error": {"euler": 0.468282, "midpoint": 0.077657, "rk4": 0.000936},
    "evaluations_1e6": {"euler": 8388608, "midpoint": 16384, "rk4": 512},
    "limits": {"euler": 2.0000, "midpoint": 2.0000, "rk4": 2.7853},
    "gd_theta2_021": 117.390853,
    "euler_energy_period": 1.4829, "euler_energy_10": 51.4221741049, "rk4_energy_10": 0.9999991459,
    "adaptive_evaluations": 924, "adaptive_error": 4.0e-08, "fixed_evaluations": 14460,
}


def euler_step(f, t, x, h):
    return x + h * f(t, x)


def midpoint_step(f, t, x, h):
    return x + h * f(t + h / 2, x + h / 2 * f(t, x))


def rk4_step(f, t, x, h):
    k1 = f(t, x)
    k2 = f(t + h / 2, x + h / 2 * k1)
    k3 = f(t + h / 2, x + h / 2 * k2)
    k4 = f(t + h, x + h * k3)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


STEPPERS = {"euler": (euler_step, 1), "midpoint": (midpoint_step, 2), "rk4": (rk4_step, 4)}


def solve(stepper, f, t0, x0, t_end, n_steps):
    h = (t_end - t0) / n_steps
    times = t0 + h * np.arange(n_steps + 1)
    states = [np.asarray(x0, dtype=float)]
    for n in range(n_steps):
        states.append(stepper(f, times[n], states[-1], h))
    return times, np.array(states)


def solve_last(stepper, f, t0, x0, t_end, n_steps):
    # same as solve, keeping only the final state (for the long Euler run)
    h = (t_end - t0) / n_steps
    x = x0
    for n in range(n_steps):
        x = stepper(f, t0 + n * h, x, h)
    return x


def logistic(t, x):
    return 0.5 * x * (1 - x / 100)


LOGISTIC_EXACT = 100 / (1 + 9 * np.exp(-5.0))


def stiff(t, x):
    return -50.0 * (x - np.cos(t))


def stiff_exact(t):
    return (2500 * np.cos(t) + 50 * np.sin(t) - 2500 * np.exp(-50 * t)) / 2501


def backward_euler_stiff(h, n_steps):
    # backward Euler for the linear stiff equation: solve x_new = x + h * (-50) * (x_new - cos t_new)
    times = h * np.arange(n_steps + 1)
    values = [0.0]
    for n in range(n_steps):
        values.append((values[-1] + 50 * h * np.cos(times[n + 1])) / (1 + 50 * h))
    return times, np.array(values)


def oscillator(t, state):
    return np.array([state[1], -state[0]])


STABILITY = {
    "euler": lambda z: 1 + z,
    "midpoint": lambda z: 1 + z + z ** 2 / 2,
    "rk4": lambda z: 1 + z + z ** 2 / 2 + z ** 3 / 6 + z ** 4 / 24,
    "backward Euler": lambda z: 1 / (1 - z),
}


# ================================================================ compute
def compute():
    r = {}
    r["example1_error"] = {name: abs(np.e - solve(step, lambda t, x: x, 0.0, 1.0, 1.0, 2)[1][-1])
                           for name, (step, _) in STEPPERS.items()}

    r["convergence"] = {}
    step_counts = [2 ** k for k in range(1, 11)]
    for name, (step, _) in STEPPERS.items():
        r["convergence"][name] = [abs(solve(step, logistic, 0.0, 10.0, 10.0, n)[1][-1] - LOGISTIC_EXACT)
                                  for n in step_counts]
    r["h_values"] = 10.0 / np.array(step_counts)

    r["evaluations_1e6"] = {}
    for name, (step, cost) in STEPPERS.items():
        n = 1
        while abs(solve_last(step, logistic, 0.0, 10.0, 10.0, n) - LOGISTIC_EXACT) >= 1e-6:
            n *= 2
        r["evaluations_1e6"][name] = n * cost

    z_scan = -np.linspace(0, 10, 1_000_001)[1:]
    r["limits"] = {}
    for name in ("euler", "midpoint", "rk4"):
        unstable = np.abs(STABILITY[name](z_scan)) > 1 + 1e-12
        r["limits"][name] = -z_scan[np.argmax(unstable)]

    theta = np.array([1.0, 1.0])
    for _ in range(50):
        theta = theta - 0.21 * np.array([theta[0], 10 * theta[1]])
    r["gd_theta2_021"] = theta[1]

    h = 2 * np.pi / 100
    _, one_period = solve(euler_step, oscillator, 0.0, np.array([1.0, 0.0]), 2 * np.pi, 100)
    r["euler_energy_period"] = np.sum(one_period[-1] ** 2)
    r["orbits"] = {}
    for name in ("euler", "rk4"):
        _, states = solve(STEPPERS[name][0], oscillator, 0.0, np.array([1.0, 0.0]), 20 * np.pi, 1000)
        r["orbits"][name] = states
        r[f"{name}_energy_10"] = np.sum(states[-1] ** 2)
    backward = [np.array([1.0, 0.0])]
    step_matrix = np.eye(2) - h * np.array([[0.0, 1.0], [-1.0, 0.0]])
    for _ in range(1000):
        backward.append(np.linalg.solve(step_matrix, backward[-1]))
    r["orbits"]["backward Euler"] = np.array(backward)

    # Solution 6
    def switching_input(t):
        return np.tanh((t - 5.0) / 0.01)

    def follow_switch(t, x):
        return -(x - switching_input(t))

    fine = np.linspace(0.0, 10.0, 2_000_001)
    integrand = np.exp(fine) * switching_input(fine)
    cumulative = np.concatenate([[0.0], np.cumsum((integrand[1:] + integrand[:-1]) / 2 * np.diff(fine))])

    def exact(t):
        return np.exp(-t) * (-1.0 + np.interp(t, fine, cumulative))

    t, x, step_size, evaluations = 0.0, -1.0, 0.1, 0
    times, values = [t], [x]
    while t < 10.0 - 1e-15:
        step_size = min(step_size, 10.0 - t)
        full = rk4_step(follow_switch, t, x, step_size)
        half = rk4_step(follow_switch, t, x, step_size / 2)
        two_halves = rk4_step(follow_switch, t + step_size / 2, half, step_size / 2)
        evaluations += 11
        estimate = abs(two_halves - full) / 15
        if estimate <= 1e-8:
            t, x = t + step_size, two_halves
            times.append(t)
            values.append(x)
            step_size *= 2.0 if estimate == 0 else min(2.0, 0.9 * (1e-8 / estimate) ** 0.2)
        else:
            step_size /= 2
    times, values = np.array(times), np.array(values)
    r["adaptive_evaluations"] = evaluations
    r["adaptive_error"] = np.max(np.abs(values - exact(times)))
    n = 100
    while True:
        fixed_times, fixed_values = solve(rk4_step, follow_switch, 0.0, -1.0, 10.0, n)
        if np.max(np.abs(fixed_values - exact(fixed_times))) <= r["adaptive_error"]:
            break
        n = int(n * 1.1) + 1
    r["fixed_evaluations"] = 4 * n
    return r


def check(r):
    for name, value in NOTEBOOK["example1_error"].items():
        assert abs(r["example1_error"][name] - value) < 6e-7, name
    assert r["evaluations_1e6"] == NOTEBOOK["evaluations_1e6"], r["evaluations_1e6"]
    for name, value in NOTEBOOK["limits"].items():
        assert abs(r["limits"][name] - value) < 6e-5, name
    assert abs(r["gd_theta2_021"] - NOTEBOOK["gd_theta2_021"]) < 6e-7
    assert abs(r["euler_energy_period"] - NOTEBOOK["euler_energy_period"]) < 6e-5
    assert abs(r["euler_energy_10"] - NOTEBOOK["euler_energy_10"]) < 1e-9
    assert abs(r["rk4_energy_10"] - NOTEBOOK["rk4_energy_10"]) < 1e-9
    assert r["adaptive_evaluations"] == NOTEBOOK["adaptive_evaluations"]
    assert abs(r["adaptive_error"] - NOTEBOOK["adaptive_error"]) < 6e-10
    assert r["fixed_evaluations"] == NOTEBOOK["fixed_evaluations"]


# ================================================================ sheet
def sheet():
    r = compute()
    check(r)
    fig = new_figure("Numerical methods",
                     "Step along the slope field: order sets the accuracy, the stability limit sets "
                     "the largest step, implicit methods escape it")
    gs = grid(fig)

    # [0,0] methods
    panel(fig.add_subplot(gs[0, 0]), "Three steps and their limits", [
        r"Euler:  $x_{n+1} = x_n + h\,f(t_n, x_n)$,  order 1",
        r"midpoint:  slope at $t_n + h/2$,  order 2",
        r"RK4:  $\frac{h}{6}(k_1 + 2k_2 + 2k_3 + k_4)$,  order 4",
        r"order $p$: error $\approx Ch^p$,  $p \approx \log_2 \frac{e(h)}{e(h/2)}$",
        "",
        r"on $x' = \lambda x$:  $x_{n+1} = R(h\lambda)\,x_n$",
        r"Euler stable iff $h < 2/|\lambda|$",
        r"gradient descent = Euler on $\theta' = -\nabla L$",
        r"$\Rightarrow$  $\eta < 2/\lambda_{max}$",
        r"backward Euler $R = 1/(1 - z)$: stable for all $h$",
    ], fontsize=11.5, spacing=0.085)

    # [0,1] convergence
    ax = fig.add_subplot(gs[0, 1])
    colors = {"euler": ORANGE, "midpoint": AQUA, "rk4": BLUE}
    for name, color in colors.items():
        ax.loglog(r["h_values"], r["convergence"][name], "o-", color=color, markersize=4, lw=1.8, label=name)
    for order, name in ((1, "euler"), (2, "midpoint"), (4, "rk4")):
        anchor = r["convergence"][name][6]
        ax.text(r["h_values"][6], 0.12 * anchor, f"slope {order}", fontsize=10, color=INK2, va="top", ha="left")
    ax.set_xlabel("step size h")
    ax.set_ylabel("error at t = 10")
    ax.set_title("Logistic: error falls like $h^p$")
    ax.grid(True, which="both")
    ax.legend(loc="lower right", fontsize=10)

    # [0,2] stability functions
    ax = fig.add_subplot(gs[0, 2])
    z_line = np.linspace(-4, 0, 400)
    for (name, R), color in zip(STABILITY.items(), (ORANGE, AQUA, BLUE, INK2)):
        ax.plot(z_line, np.abs(R(z_line)), color=color, lw=2, label=name)
    ax.axhline(1, color=INK, ls="--", lw=1)
    ax.plot([-2, -r["limits"]["rk4"]], [1, 1], "o", color=INK, markersize=6)
    ax.text(-2.0, 1.15, "−2", ha="center", fontsize=10)
    ax.text(-r["limits"]["rk4"], 1.15, f"−{r['limits']['rk4']:.3f}", ha="center", fontsize=10)
    ax.set_ylim(0, 3)
    ax.set_xlabel(r"$z = h\lambda$")
    ax.set_ylabel(r"$|R(z)|$")
    ax.set_title("Stable where |R(z)| < 1")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=10)

    # [1,0] stiff equation
    ax = fig.add_subplot(gs[1, 0])
    t_line = np.linspace(0, 3, 600)
    ax.plot(t_line, stiff_exact(t_line), color=INK, lw=2.4, label="exact")
    times, values = solve(euler_step, stiff, 0.0, 0.0, 3.0, 100)
    ax.plot(times, values, "o-", color=BLUE, lw=1.2, markersize=3, label="Euler h = 0.03")
    times, values = solve(euler_step, stiff, 0.0, 0.0, 67 * 0.045, 67)
    ax.plot(times, values, "-", color=ORANGE, lw=0.8, alpha=0.6, label="Euler h = 0.045")
    times, values = backward_euler_stiff(0.3, 10)
    ax.plot(times, values, "o-", color=AQUA, lw=1.8, markersize=5, label="backward Euler h = 0.3")
    ax.set_ylim(-2, 2)
    ax.set_xlabel("t")
    ax.set_ylabel("x")
    ax.set_title(r"Stiff: $x' = -50(x - \cos t)$")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=9.5, frameon=True, facecolor="white", edgecolor="none", framealpha=0.95)

    # [1,1] oscillator
    ax = fig.add_subplot(gs[1, 1])
    for name, color in (("euler", ORANGE), ("backward Euler", INK2), ("rk4", BLUE)):
        orbit = r["orbits"][name]
        ax.plot(orbit[:, 0], orbit[:, 1], color=color, lw=1.1, label=name)
    ax.set_xlim(-8, 8)
    ax.set_ylim(-8, 10.5)
    ax.set_aspect("equal")
    ax.set_xlabel("position x")
    ax.set_ylabel("velocity v")
    ax.set_title(r"$x'' = -x$, 10 periods, 100 steps each")
    ax.grid(True)
    ax.legend(loc="upper center", fontsize=9, ncol=3, columnspacing=1.0, handlelength=1.5)

    # [1,2] numbers
    e1 = r["example1_error"]
    ev = r["evaluations_1e6"]
    panel(fig.add_subplot(gs[1, 2]), "What the numbers say", [
        f"x' = x, two steps of 0.5: errors {e1['euler']:.3f}, {e1['midpoint']:.3f}, {e1['rk4']:.5f}",
        "error < 1e-6 on the logistic problem costs",
        f"   {ev['euler']:,} / {ev['midpoint']:,} / {ev['rk4']:,} evaluations",
        f"stability limits h|λ|: {r['limits']['euler']:.0f}, {r['limits']['midpoint']:.0f}, {r['limits']['rk4']:.3f}",
        rf"GD on $\frac{{1}}{{2}}(\theta_1^2 + 10\theta_2^2)$, η = 0.21: $\theta_2$ = {r['gd_theta2_021']:.1f} after 50",
        "",
        f"Euler energy ×{r['euler_energy_period']:.4f} per period → {r['euler_energy_10']:.1f} after 10",
        f"RK4 energy after 10 periods: {r['rk4_energy_10']:.7f}",
        f"adaptive RK4: {r['adaptive_evaluations']} evaluations vs {r['fixed_evaluations']:,} fixed-step",
    ], fontsize=10.8, spacing=0.085)

    _save(fig, folder=NOTEBOOKS / "img", name="03_numerical_methods.png")


if __name__ == "__main__":
    sheet()
