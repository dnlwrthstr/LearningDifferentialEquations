#!/usr/bin/env python3
"""Concept sheet for notebooks/08_diffusion_and_the_heat_equation.ipynb.

Recomputes every number on the sheet from the notebook's grids and seeds (the FTCS, implicit and
Crank-Nicolson errors of 4.2, the eigenvalue limit of 4.3, the Fokker-Planck run of 4.4, the
generated samples of 4.6 and the guidance factor 2 of Solution 6) and checks them against the
values the notebook prints. Everything is CPU numpy with fixed seeds, so the checks are exact up
to the printed rounding. The values are the NOTEBOOK constants below, copied into this script
because committed notebooks carry no outputs: update them when the notebook's printed numbers
change.

Writes notebooks/img/08_diffusion_and_the_heat_equation.png. Runs in a few seconds.

Run from anywhere:  python scripts/make_08_concept_images.py
"""
import numpy as np

from viz_style import (REPO, INK, INK2, MUTED, BLUE, ORANGE, AQUA, SEQ, new_figure, grid, panel)
from viz_style import save as _save

NOTEBOOKS = REPO / "notebooks"

# Values printed by the notebook.
NOTEBOOK = {
    "ftcs_errors": {0.48: 2.243e-04, 0.52: 6.739e-02},
    "implicit_error_001": 1.674e-02, "cn_error_001": 1.541e-04,
    "space_ratio": 4.00, "explicit_limit": 2.002e-04,
    "fp_right_well": 0.499,
    "left_fraction": {"data": 0.3011, "sde": 0.2991, "ode": 0.2935},
    "control_sd": 76.5355, "guidance2_sd": 0.012,
}

WEIGHTS = np.array([0.3, 0.7])
MEANS = np.array([-2.0, 1.5])
SDS = np.array([0.3, 0.5])


def normal_pdf(x, mean, variance):
    return np.exp(-(x - mean) ** 2 / (2 * variance)) / np.sqrt(2 * np.pi * variance)


def laplacian(n, dx):
    L = np.zeros((n, n))
    np.fill_diagonal(L, -2.0)
    idx = np.arange(n - 1)
    L[idx, idx + 1] = 1.0
    L[idx + 1, idx] = 1.0
    return L / dx ** 2


def heat_exact(x, t):
    return np.exp(-np.pi ** 2 * t) * np.sin(np.pi * x) + 0.5 * np.exp(-9 * np.pi ** 2 * t) * np.sin(3 * np.pi * x)


def heat_error(method, n, dt, t_end=0.1):
    dx = 1.0 / (n + 1)
    x = dx * np.arange(1, n + 1)
    L, I = laplacian(n, dx), np.eye(n)
    if method == "ftcs":
        step = I + dt * L
    elif method == "implicit":
        step = np.linalg.inv(I - dt * L)
    else:
        step = np.linalg.solve(I - dt / 2 * L, I + dt / 2 * L)
    u = heat_exact(x, 0.0)
    steps = int(round(t_end / dt))
    for _ in range(steps):
        u = step @ u
    return np.max(np.abs(u - heat_exact(x, steps * dt)))


def fokker_planck_matrix(x, drift, half_g2):
    n, dx = len(x), x[1] - x[0]
    faces = (x[:-1] + x[1:]) / 2
    A = np.zeros((n, n))
    for i in range(n - 1):
        f_face = drift(faces[i])
        left = f_face / 2 + half_g2(x[i]) / dx
        right = f_face / 2 - half_g2(x[i + 1]) / dx
        A[i, i] -= left / dx
        A[i, i + 1] -= right / dx
        A[i + 1, i] += left / dx
        A[i + 1, i + 1] += right / dx
    return A


def mixture_density(x, t):
    a = np.exp(-t / 2)
    v = a ** 2 * SDS ** 2 + 1 - a ** 2
    return sum(w * normal_pdf(x, a * m, vv) for w, m, vv in zip(WEIGHTS, MEANS, v))


def mixture_score(x, t):
    a = np.exp(-t / 2)
    v = a ** 2 * SDS ** 2 + 1 - a ** 2
    logs = np.array([np.log(w) - 0.5 * np.log(2 * np.pi * vv) - (x - a * m) ** 2 / (2 * vv)
                     for w, m, vv in zip(WEIGHTS, MEANS, v)])
    logs = logs - logs.max(axis=0)
    r = np.exp(logs)
    r = r / r.sum(axis=0)
    return np.sum(r * np.array([-(x - a * m) / vv for m, vv in zip(MEANS, v)]), axis=0)


def run_flow(start, factor=1.0, T_end=8.0, n=200, keep=0):
    h = T_end / n
    x = start.copy()
    paths = [x[:keep].copy()]
    for k in range(n):
        t = T_end - k * h

        def velocity(x_, t_):
            return x_ / 2 + 0.5 * factor * mixture_score(x_, t_)

        k1 = velocity(x, t)
        k2 = velocity(x + h / 2 * k1, t - h / 2)
        k3 = velocity(x + h / 2 * k2, t - h / 2)
        k4 = velocity(x + h * k3, t - h)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        paths.append(x[:keep].copy())
    return x, np.array(paths)


# ================================================================ compute
def compute():
    r = {}
    dx = 1.0 / 50
    r["ftcs_errors"] = {ratio: heat_error("ftcs", 49, ratio * dx ** 2) for ratio in (0.48, 0.52)}
    r["implicit_error_001"] = heat_error("implicit", 49, 0.01)
    r["cn_error_001"] = heat_error("cn", 49, 0.01)
    coarse = heat_error("ftcs", 39, 0.4 / 40 ** 2)
    fine = heat_error("ftcs", 79, 0.4 / 80 ** 2)
    r["space_ratio"] = coarse / fine
    r["explicit_limit"] = 2 / abs(np.linalg.eigvalsh(laplacian(49, dx)).min())

    # Fokker-Planck for the double well, T = 0.4
    def U(x):
        return 2 * (x ** 2 - 1) ** 2

    x_cells = np.linspace(-2.5, 2.5, 401)
    dxc = x_cells[1] - x_cells[0]
    A = fokker_planck_matrix(x_cells, lambda x: -8 * x * (x ** 2 - 1), lambda x: 0.4)
    step = np.linalg.inv(np.eye(len(x_cells)) - 0.01 * A)
    p = normal_pdf(x_cells, -1.0, 0.01)
    p /= p.sum() * dxc
    t_now, snapshots = 0.0, {}
    for t_target in (0.5, 5.0, 50.0, 300.0):
        while t_now < t_target - 1e-9:
            p = step @ p
            t_now += 0.01
        snapshots[t_target] = p.copy()
    r["fp"] = (x_cells, snapshots)
    r["fp_right_well"] = np.sum(snapshots[300.0][x_cells > 0]) * dxc
    boltzmann = np.exp(-U(x_cells) / 0.4)
    r["boltzmann"] = boltzmann / (boltzmann.sum() * dxc)

    # 4.6 generation, same generators and order as the notebook
    rng = np.random.default_rng(2)
    start = rng.normal(size=10_000)
    data_rng = np.random.default_rng(3)
    labels = data_rng.random(100_000) < WEIGHTS[0]
    data = np.where(labels, MEANS[0] + SDS[0] * data_rng.normal(size=100_000), MEANS[1] + SDS[1] * data_rng.normal(size=100_000))
    T_end, n_steps = 8.0, 800
    h = T_end / n_steps
    x_sde = start.copy()
    for k in range(n_steps):
        t = T_end - k * h
        x_sde = x_sde + (x_sde / 2 + mixture_score(x_sde, t)) * h + np.sqrt(h) * rng.normal(size=x_sde.shape)
    x_ode, ode_paths = run_flow(start, keep=40)
    x_naive = start.copy()
    for _ in range(n_steps):
        x_naive = x_naive + x_naive / 2 * h + np.sqrt(h) * rng.normal(size=x_naive.shape)
    r["left_fraction"] = {"data": np.mean(data < -0.4), "sde": np.mean(x_sde < -0.4), "ode": np.mean(x_ode < -0.4)}
    r["control_sd"] = x_naive.std()
    r["ode_paths"] = ode_paths
    r["generated"] = (x_sde, x_ode)
    r["guidance2_sd"] = run_flow(start, factor=2.0)[0].std()
    return r


def check(r):
    for ratio, value in NOTEBOOK["ftcs_errors"].items():
        assert abs(r["ftcs_errors"][ratio] / value - 1) < 3e-3, ratio
    assert abs(r["implicit_error_001"] / NOTEBOOK["implicit_error_001"] - 1) < 3e-3
    assert abs(r["cn_error_001"] / NOTEBOOK["cn_error_001"] - 1) < 3e-3
    assert abs(r["space_ratio"] - NOTEBOOK["space_ratio"]) < 6e-3
    assert abs(r["explicit_limit"] / NOTEBOOK["explicit_limit"] - 1) < 3e-3
    assert abs(r["fp_right_well"] - NOTEBOOK["fp_right_well"]) < 6e-4
    for key, value in NOTEBOOK["left_fraction"].items():
        assert abs(r["left_fraction"][key] - value) < 6e-5, key
    assert abs(r["control_sd"] - NOTEBOOK["control_sd"]) < 6e-5
    assert abs(r["guidance2_sd"] - NOTEBOOK["guidance2_sd"]) < 6e-4


# ================================================================ sheet
def sheet():
    r = compute()
    check(r)
    fig = new_figure("Diffusion and the heat equation",
                     "Densities spread like heat, Fokker-Planck moves them, and the score runs "
                     "diffusion backward from noise to data")
    gs = grid(fig)

    # [0,0] formulas
    panel(fig.add_subplot(gs[0, 0]), "The equations", [
        r"heat: $u_t = D u_{xx}$  (conservation + Fick: $J = -D u_x$)",
        r"kernel $G = \mathcal{N}(0, 2Dt)$ = density of $\sqrt{2D}\,W(t)$",
        r"modes $\sin k\pi x$ decay like $e^{-Dk^2\pi^2 t}$",
        r"FTCS stable iff $D\Delta t / \Delta x^2 \leq 1/2$",
        r"Fokker-Planck: $p_t = -(f p)_x + \frac{1}{2}(g^2 p)_{xx}$",
        r"zero flux $\Rightarrow$ Langevin stationary $p \propto e^{-U/T}$",
        r"reverse SDE: $dX = [f - g^2 \nabla \ln p_t]\,dt + g\,d\bar{W}$",
        r"probability flow: $x' = f - \frac{1}{2} g^2 \nabla \ln p_t$",
    ], fontsize=11.0, spacing=0.1)

    # [0,1] heat kernel
    ax = fig.add_subplot(gs[0, 1])
    x_line = np.linspace(-6, 6, 600)
    for t, color in ((0.0625, INK2), (0.25, AQUA), (1.0, BLUE), (4.0, ORANGE)):
        ax.plot(x_line, normal_pdf(x_line, 0.0, 2 * t), color=color, lw=2, label=f"t = {t}")
    ax.set_xlabel("x")
    ax.set_ylabel("u")
    ax.set_title("Heat kernel: 4x the time, half the peak")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=9.5)

    # [0,2] Fourier modes
    ax = fig.add_subplot(gs[0, 2])
    x_rod = np.linspace(0, 1, 300)
    for t, color in ((0.0, INK), (0.001, INK2), (0.005, AQUA), (0.02, BLUE), (0.1, ORANGE)):
        u = sum(np.exp(-k ** 2 * np.pi ** 2 * t) * np.sin(k * np.pi * x_rod) for k in (1, 4, 9))
        ax.plot(x_rod, u, color=color, lw=1.8, label=f"t = {t}")
    ax.set_xlabel("x")
    ax.set_ylabel("u")
    ax.set_title(r"Modes 1, 4, 9: rates $\propto k^2$")
    ax.set_ylim(-1.6, 3.4)
    ax.grid(True)
    ax.legend(loc="upper center", fontsize=8.5, ncol=3, columnspacing=0.8)

    # [1,0] Fokker-Planck
    ax = fig.add_subplot(gs[1, 0])
    x_cells, snapshots = r["fp"]
    for (t, p), color in zip(snapshots.items(), (INK2, AQUA, BLUE, ORANGE)):
        ax.plot(x_cells, p, color=color, lw=1.8, label=f"t = {t:g}")
    ax.plot(x_cells, r["boltzmann"], "--", color=INK, lw=1.2, label=r"$e^{-U/T}/Z$")
    ax.set_xlabel("x")
    ax.set_ylabel("density")
    ax.set_title(r"Fokker-Planck, double well, $T = 0.4$")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=9)

    # [1,1] probability flow
    ax = fig.add_subplot(gs[1, 1])
    t_axis = np.linspace(8.0, 0.0005, 200)
    x_axis = np.linspace(-4, 4, 200)
    image = np.array([mixture_density(x_axis, t) for t in t_axis]).T
    ax.pcolormesh(8.0 - t_axis, x_axis, image, cmap=SEQ, shading="auto", vmax=1.0)
    tau = np.linspace(0, 8.0, r["ode_paths"].shape[0])
    for k in range(r["ode_paths"].shape[1]):
        ax.plot(tau, r["ode_paths"][:, k], color=ORANGE, lw=0.8)
    ax.set_xlim(0, 8)
    ax.set_xlabel(r"$\tau = T - t$  (noise $\to$ data)")
    ax.set_ylabel("x")
    ax.set_title("Probability-flow ODE with the exact score")

    # [1,2] numbers
    e = r["ftcs_errors"]
    lf = r["left_fraction"]
    panel(fig.add_subplot(gs[1, 2]), "What the numbers say", [
        f"FTCS error at t = 0.1: r = 0.48 {e[0.48]:.1e},  r = 0.52 {e[0.52]:.1e}",
        f"explicit limit 2/|λ_min| = {r['explicit_limit']:.3e} ≈ Δx²/2",
        f"Δt = 0.01: implicit Euler {r['implicit_error_001']:.1e}, Crank-Nicolson {r['cn_error_001']:.1e}",
        f"FTCS, r fixed: error ÷{r['space_ratio']:.2f} when Δx halves",
        f"Fokker-Planck at t = 300: right well holds {r['fp_right_well']:.3f}",
        f"left-mode share: data {lf['data']:.3f},",
        f"   reverse SDE {lf['sde']:.3f}, probability-flow ODE {lf['ode']:.3f}",
        f"without the score: sd {r['control_sd']:.0f} (data 1.67)",
        f"score × 2: all samples collapse, sd {r['guidance2_sd']:.3f}",
    ], fontsize=10.6, spacing=0.092)

    _save(fig, folder=NOTEBOOKS / "img", name="08_diffusion_and_the_heat_equation.png")


if __name__ == "__main__":
    sheet()
