#!/usr/bin/env python3
"""Concept sheet for notebooks/06_nonlinear_systems_and_stability.ipynb.

Recomputes every number on the sheet from the notebook's systems (Example 1, the linearization
check of 4.2, the Lotka-Volterra periods of 4.3, x' = -x^3 in 4.4, descent-ascent in 4.6, the Van
der Pol cycle of 4.7, and Solutions 4 and 6) and checks them against the values the notebook
prints. Everything is deterministic, so the checks are exact up to the printed rounding. The
values are the NOTEBOOK constants below, copied into this script because committed notebooks
carry no outputs: update them when the notebook's printed numbers change.

Writes notebooks/img/06_nonlinear_systems_and_stability.png. Runs in a few seconds.

Run from anywhere:  python scripts/make_06_concept_images.py
"""
import numpy as np

from viz_style import (REPO, INK, INK2, MUTED, BLUE, ORANGE, AQUA, BLUE_LIGHT, new_figure, grid, panel)
from viz_style import save as _save

NOTEBOOKS = REPO / "notebooks"

# Values printed by the notebook.
NOTEBOOK = {
    "top_eigenvalues": (0.780776, -1.280776),
    "linearization_ratio": 8.00,
    "lv_periods": {(3.2, 2.0): 7.257, (10.0, 1.0): 8.785},
    "cubic_x100": 0.070535,
    "game_radius": {"simultaneous": 1.6446, "alternating": 1.0234, "extragradient": 0.6081},
    "vdp_amplitude": 2.0086, "vdp_period": 6.6630,
    "sir_peak": 0.3038, "sir_s_inf": 0.0588,
    "damped_game_steps": {"simultaneous": 1389, "extragradient": 39},
}


def rk4_path(f, x0, t_end, n_steps):
    h = t_end / n_steps
    states = [np.asarray(x0, dtype=float)]
    for _ in range(n_steps):
        x = states[-1]
        k1 = f(x)
        k2 = f(x + h / 2 * k1)
        k3 = f(x + h / 2 * k2)
        k4 = f(x + h * k3)
        states.append(x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4))
    return np.linspace(0, t_end, n_steps + 1), np.array(states)


def expm_series(M, tolerance=1e-16):
    norm = np.linalg.norm(M, 1)
    squarings = max(0, int(np.ceil(np.log2(norm))) + 1) if norm > 0 else 0
    small = M / 2 ** squarings
    result, term, k = np.eye(len(M)), np.eye(len(M)), 1
    while True:
        term = term @ small / k
        result = result + term
        if np.linalg.norm(term, 1) < tolerance * np.linalg.norm(result, 1):
            break
        k += 1
    for _ in range(squarings):
        result = result @ result
    return result


def pendulum(s):
    return np.array([s[1], -np.sin(s[0]) - 0.5 * s[1]])


def lotka_volterra(s):
    return np.array([s[0] * (1.0 - 0.5 * s[1]), s[1] * (0.25 * s[0] - 0.75)])


def double_well_flow(s):
    return np.array([-4 * s[0] * (s[0] ** 2 - 1), -2 * s[1]])


def game_step(name, x, y, eta):
    if name == "simultaneous":
        return x - eta * y, y + eta * x
    if name == "alternating":
        x_new = x - eta * y
        return x_new, y + eta * x_new
    x_trial, y_trial = x - eta * y, y + eta * x
    return x - eta * y_trial, y + eta * x_trial


# ================================================================ compute
def compute():
    r = {}
    r["top_eigenvalues"] = tuple(sorted(np.roots([1.0, 0.5, -1.0]), reverse=True))

    J_bottom = np.array([[0.0, 1.0], [-1.0, -0.5]])
    errors = []
    for epsilon in (0.2, 0.1):
        _, path = rk4_path(pendulum, [epsilon, 0.0], 3.0, 3000)
        errors.append(np.linalg.norm(path[-1] - expm_series(J_bottom * 3.0) @ np.array([epsilon, 0.0])))
    r["linearization_ratio"] = errors[0] / errors[1]

    r["lv_periods"], r["lv_paths"] = {}, {}
    for start in ((3.2, 2.0), (6.0, 2.0), (10.0, 1.0)):
        times, path = rk4_path(lotka_volterra, list(start), 60.0, 60000)
        r["lv_paths"][start] = path[:12000]
        prey = path[:, 0] - 3.0
        up = np.nonzero((prey[:-1] < 0) & (prey[1:] >= 0))[0]
        crossings = times[up] - prey[up] * (times[1] - times[0]) / (prey[up + 1] - prey[up])
        r["lv_periods"][start] = np.diff(crossings).mean()

    _, path = rk4_path(lambda x: -x ** 3, [1.0], 100.0, 100000)
    r["cubic_x100"] = path[100000, 0]

    r["game_radius"], r["game_paths"] = {}, {}
    for name in ("simultaneous", "alternating", "extragradient"):
        x, y, points = 1.0, 0.0, [(1.0, 0.0)]
        for _ in range(100):
            x, y = game_step(name, x, y, 0.1)
            points.append((x, y))
        r["game_paths"][name] = np.array(points)
        r["game_radius"][name] = np.hypot(x, y)

    times, path = rk4_path(lambda s: np.array([s[1], (1 - s[0] ** 2) * s[1] - s[0]]), [0.1, 0.0], 100.0, 20000)
    late = times > 60.0
    x_late, t_late = path[late, 0], times[late]
    up = np.nonzero((x_late[:-1] < 0) & (x_late[1:] >= 0))[0]
    r["vdp_amplitude"], r["vdp_period"] = np.max(np.abs(x_late)), np.diff(t_late[up]).mean()

    _, path = rk4_path(lambda s: np.array([-0.3 * s[0] * s[1], 0.3 * s[0] * s[1] - 0.1 * s[1]]), [0.99, 0.01], 300.0, 30000)
    r["sir_peak"] = path[:, 1].max()
    s_inf = 0.5
    for _ in range(200):
        s_inf = 0.99 * np.exp(-3 * (1 - s_inf))
    r["sir_s_inf"] = s_inf

    epsilon = 0.1

    def gradients(x, y):
        return y + epsilon * x, x - epsilon * y

    def steps(method, eta):
        x, y = 1.0, 0.0
        for step in range(1, 100001):
            gx, gy = gradients(x, y)
            if method == "extragradient":
                gx, gy = gradients(x - eta * gx, y + eta * gy)
            x, y = x - eta * gx, y + eta * gy
            if np.hypot(x, y) < 1e-3:
                return step
        return None

    r["damped_game_steps"] = {"simultaneous": steps("simultaneous", epsilon / (1 + epsilon ** 2)),
                              "extragradient": steps("extragradient", 0.5)}

    # pendulum basins on a coarse grid (vectorized RK4)
    theta, omega = np.meshgrid(np.linspace(-2 * np.pi, 2 * np.pi, 121), np.linspace(-3.5, 3.5, 81))
    state = np.stack([theta, omega], axis=-1)

    def f_vec(s):
        return np.stack([s[..., 1], -np.sin(s[..., 0]) - 0.5 * s[..., 1]], axis=-1)

    h = 0.04
    for _ in range(1000):
        k1 = f_vec(state)
        k2 = f_vec(state + h / 2 * k1)
        k3 = f_vec(state + h / 2 * k2)
        k4 = f_vec(state + h * k3)
        state = state + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    r["basin"] = (theta, omega, np.round(state[..., 0] / (2 * np.pi)))
    return r


def check(r):
    for got, want in zip(r["top_eigenvalues"], NOTEBOOK["top_eigenvalues"]):
        assert abs(got - want) < 6e-7
    assert abs(r["linearization_ratio"] - NOTEBOOK["linearization_ratio"]) < 0.06
    for start, value in NOTEBOOK["lv_periods"].items():
        assert abs(r["lv_periods"][start] - value) < 6e-4, start
    assert abs(r["cubic_x100"] - NOTEBOOK["cubic_x100"]) < 6e-7
    for name, value in NOTEBOOK["game_radius"].items():
        assert abs(r["game_radius"][name] - value) < 6e-5, name
    assert abs(r["vdp_amplitude"] - NOTEBOOK["vdp_amplitude"]) < 6e-5
    assert abs(r["vdp_period"] - NOTEBOOK["vdp_period"]) < 6e-5
    assert abs(r["sir_peak"] - NOTEBOOK["sir_peak"]) < 6e-5
    assert abs(r["sir_s_inf"] - NOTEBOOK["sir_s_inf"]) < 6e-5
    assert r["damped_game_steps"] == NOTEBOOK["damped_game_steps"], r["damped_game_steps"]


# ================================================================ sheet
def sheet():
    r = compute()
    check(r)
    fig = new_figure("Nonlinear systems and stability",
                     "Linearize at each equilibrium, prove stability with a function that only decreases, "
                     "and watch games rotate")
    gs = grid(fig)

    # [0,0] formulas
    panel(fig.add_subplot(gs[0, 0]), "The tools", [
        r"equilibria $\mathbf{f}(\mathbf{x}^*) = 0$;  $\mathbf{u}' \approx J(\mathbf{x}^*)\,\mathbf{u}$,  $J_{ij} = \partial f_i/\partial x_j$",
        r"hyperbolic (no Re $\lambda$ = 0): same portrait as linear",
        r"centers, zero eigenvalues: nonlinear terms decide",
        r"conserved $V$ ($V' = 0$): closed orbits",
        r"Lyapunov $V > 0$, $V' \leq 0$: stable;  $V' < 0$: attracting",
        r"gradient flow: $L' = -\|\nabla L\|^2$, no cycles, no spirals",
        r"descent-ascent on $xy$: a center;  simultaneous steps",
        r"   spiral out, alternating cycle, extragradient converges",
        r"limit cycles, bifurcations: only in nonlinear systems",
    ], fontsize=10.9, spacing=0.095)

    # [0,1] pendulum
    ax = fig.add_subplot(gs[0, 1])
    theta, omega, basin = r["basin"]
    ax.pcolormesh(theta, omega, basin, cmap="coolwarm", shading="auto", alpha=0.3, vmin=-1.5, vmax=1.5)
    ax.streamplot(theta, omega, omega, -np.sin(theta) - 0.5 * omega, color=INK2, density=0.9, linewidth=0.6,
                  arrowsize=0.7)
    for k in (-2, 0, 2):
        ax.plot(k * np.pi, 0, "o", color=INK, markersize=7)
    for k in (-1, 1):
        ax.plot(k * np.pi, 0, "o", markerfacecolor="white", markeredgecolor=INK, markersize=7)
    ax.set_xlim(-2 * np.pi, 2 * np.pi)
    ax.set_ylim(-3.5, 3.5)
    ax.set_xlabel(r"angle $\theta$")
    ax.set_ylabel(r"$\omega$")
    ax.set_title("Damped pendulum: spirals, saddles, basins")

    # [0,2] double well
    ax = fig.add_subplot(gs[0, 2])
    gx, gy = np.meshgrid(np.linspace(-2, 2, 200), np.linspace(-1.6, 1.6, 200))
    ax.contour(gx, gy, (gx ** 2 - 1) ** 2 + gy ** 2, levels=np.linspace(0.05, 6, 14), colors=MUTED, linewidths=0.7)
    for angle in np.linspace(0, 2 * np.pi, 20, endpoint=False):
        start = [1.8 * np.cos(angle), 1.5 * np.sin(angle)]
        _, path = rk4_path(double_well_flow, start, 6.0, 300)
        ax.plot(path[:, 0], path[:, 1], color=ORANGE if start[0] > 0 else BLUE, lw=1.2)
    ax.axvline(0, color=INK, ls="--", lw=1)
    ax.plot([-1, 1], [0, 0], "o", color=INK, markersize=6)
    ax.plot(0, 0, "o", markerfacecolor="white", markeredgecolor=INK, markersize=7)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(r"Gradient flow on $(x^2 - 1)^2 + y^2$")

    # [1,0] Lotka-Volterra
    ax = fig.add_subplot(gs[1, 0])
    for start, color in zip(r["lv_paths"], (BLUE, AQUA, ORANGE)):
        path = r["lv_paths"][start]
        ax.plot(path[:, 0], path[:, 1], color=color, lw=1.8, label=f"start {list(start)}")
    ax.plot(3, 2, "o", color=INK, markersize=6)
    ax.set_xlabel("prey x")
    ax.set_ylabel("predators y")
    ax.set_title("Predator-prey: a conserved quantity, closed orbits")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=9.5)

    # [1,1] games
    ax = fig.add_subplot(gs[1, 1])
    circle = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(circle), np.sin(circle), "--", color=INK, lw=1.2, label="continuous (center)")
    for name, color in (("simultaneous", ORANGE), ("alternating", AQUA), ("extragradient", BLUE)):
        points = r["game_paths"][name]
        ax.plot(points[:, 0], points[:, 1], "-", color=color, lw=1.4, label=name)
    ax.set_aspect("equal")
    ax.set_xlim(-1.8, 1.8)
    ax.set_ylim(-1.8, 2.9)
    ax.set_xlabel("x (minimizes)")
    ax.set_ylabel("y (maximizes)")
    ax.set_title(r"Descent-ascent on $f = xy$, $\eta = 0.1$")
    ax.grid(True)
    ax.legend(loc="upper center", fontsize=8.5, ncol=2, columnspacing=1.0)

    # [1,2] numbers
    g = r["game_radius"]
    lv = r["lv_periods"]
    d = r["damped_game_steps"]
    panel(fig.add_subplot(gs[1, 2]), "What the numbers say", [
        f"pendulum top (γ = 0.5): eigenvalues {r['top_eigenvalues'][0]:.4f}, {r['top_eigenvalues'][1]:.4f}",
        f"linearization error ÷{r['linearization_ratio']:.2f} when ε halves ($\\sin\\theta$ has no $\\theta^2$)",
        f"predator-prey periods {lv[(3.2, 2.0)]:.3f} (small orbit) to {lv[(10.0, 1.0)]:.3f}",
        f"x' = −x³ from 1: x(100) = {r['cubic_x100']:.4f}, a 1/√t decay",
        f"game radii after 100 steps: {g['simultaneous']:.4f} / {g['alternating']:.4f} / {g['extragradient']:.4f}",
        f"damped game, steps to 1e-3: simultaneous {d['simultaneous']:,},",
        f"   extragradient {d['extragradient']}",
        f"Van der Pol (μ = 1): cycle amplitude {r['vdp_amplitude']:.3f}, period {r['vdp_period']:.3f}",
        f"SIR, R0 = 3: infected peak {r['sir_peak']:.4f}, never infected {r['sir_s_inf']:.4f}",
    ], fontsize=10.4, spacing=0.088)

    _save(fig, folder=NOTEBOOKS / "img", name="06_nonlinear_systems_and_stability.png")


if __name__ == "__main__":
    sheet()
