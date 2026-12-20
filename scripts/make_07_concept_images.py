#!/usr/bin/env python3
"""Concept sheet for notebooks/07_stochastic_differential_equations.ipynb.

Recomputes every number on the sheet by re-running the notebook's seeded simulations in the same
order (Example 2, the OU process of 4.3, the convergence study of 4.4, geometric Brownian motion
in 4.5, Langevin sampling in 4.6, SGD in 4.7, the escape rates of Solution 6) and checks them
against the values the notebook prints. Everything is CPU numpy with fixed seeds, so the checks
are exact up to the printed rounding. The values are the NOTEBOOK constants below, copied into
this script because committed notebooks carry no outputs: update them when the notebook's
printed numbers change.

Writes notebooks/img/07_stochastic_differential_equations.png. Runs in about ten seconds.

Run from anywhere:  python scripts/make_07_concept_images.py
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
    "example2": (0.947434, 0.662954),
    "ou_exact_variance": 0.0899,
    "orders": (0.62, 0.96),
    "gbm_mean_median": (164.93, 135.19),
    "langevin_crossings": {1.0: 12.15, 0.4: 0.58},
    "sgd_variance": {(0.1, 1): 0.05341, (0.1, 4): 0.01344},
    "kramers_slope": -1.97,
}

THETA, MU, SIGMA, X_START = 2.0, 1.0, 0.6, 3.0


def U(x):
    return 2 * (x ** 2 - 1) ** 2


def U_prime(x):
    return 8 * x * (x ** 2 - 1)


# ================================================================ compute
def compute():
    r = {}
    # 4.1 Brownian paths (only the first 20 are drawn)
    rng = np.random.default_rng(0)
    increments = rng.normal(0.0, np.sqrt(0.01), size=(10_000, 400))
    W = np.concatenate([np.zeros((10_000, 1)), np.cumsum(increments, axis=1)], axis=1)
    r["brownian"] = (np.linspace(0, 4, 401), W[:20])

    # Example 2
    x1 = 1 - 0.1 + 0.5 * np.sqrt(0.1) * 0.3
    r["example2"] = (x1, x1 - 0.1 * x1 + 0.5 * np.sqrt(0.1) * (-1.2))

    # 4.3 OU: Euler-Maruyama paths and the exact sampler
    rng = np.random.default_rng(2)
    state = np.full(20_000, X_START)
    kept = [state[:30].copy()]
    for _ in range(3000):
        state = state + (-THETA * (state - MU)) * 0.001 + SIGMA * np.sqrt(0.001) * rng.normal(size=state.shape)
        kept.append(state[:30].copy())
    r["ou"] = (np.linspace(0, 3, 3001), np.array(kept))
    rng = np.random.default_rng(3)
    x = np.full(20_000, X_START)
    decay = np.exp(-THETA * 0.25)
    for _ in range(12):
        x = MU + (x - MU) * decay + SIGMA * np.sqrt((1 - decay ** 2) / (2 * THETA)) * rng.normal(size=x.shape)
    r["ou_exact_variance"] = x.var()

    # 4.4 strong and weak orders on geometric Brownian motion
    rng = np.random.default_rng(4)
    n_paths, finest = 2000, 2 ** 10
    fine_dW = rng.normal(0.0, np.sqrt(1 / finest), size=(n_paths, finest))
    exact_T = np.exp((1.0 - 0.125) + 0.5 * fine_dW.sum(axis=1))
    strong, weak, steps = [], [], []
    for level in range(2, 9):
        n_steps = 2 ** level
        dW = fine_dW.reshape(n_paths, n_steps, finest // n_steps).sum(axis=2)
        h = 1 / n_steps
        S = np.ones(n_paths)
        for n in range(n_steps):
            S = S + S * h + 0.5 * S * dW[:, n]
        strong.append(np.mean(np.abs(S - exact_T)))
        weak.append(abs((1 + h) ** n_steps - np.e))
        steps.append(h)
    r["orders"] = (np.polyfit(np.log(steps), np.log(strong), 1)[0], np.polyfit(np.log(steps), np.log(weak), 1)[0])

    # 4.5 geometric Brownian motion
    rng = np.random.default_rng(5)
    W_years = rng.normal(0.0, np.sqrt(10.0), size=100_000)
    S_years = 100.0 * np.exp(0.03 * 10 + 0.2 * W_years)
    r["gbm_mean_median"] = (S_years.mean(), np.median(S_years))

    # 4.6 Langevin in the double well
    r["langevin"], r["langevin_crossings"] = {}, {}
    x_grid = np.linspace(-2.2, 2.2, 2001)
    for temperature, seed in ((1.0, 6), (0.4, 7)):
        rng = np.random.default_rng(seed)
        h = 0.002
        x = rng.choice([-1.0, 1.0], size=2000)
        side = np.sign(x)
        crossings = np.zeros(2000)
        for _ in range(int(50 / h)):
            x = x - U_prime(x) * h + np.sqrt(2 * temperature * h) * rng.normal(size=x.shape)
            new_side = np.where(np.abs(x) > 0.5, np.sign(x), side)
            crossings += new_side != side
            side = new_side
        density = np.exp(-U(x_grid) / temperature)
        density /= np.trapezoid(density, x_grid)
        r["langevin"][temperature] = (x, x_grid, density)
        r["langevin_crossings"][temperature] = crossings.mean()

    # 4.7 SGD (the configurations run in the notebook's order, sharing one generator)
    rng = np.random.default_rng(8)
    r["sgd_variance"] = {}
    for eta, batch in ((0.1, 1), (0.1, 4), (0.05, 1), (0.2, 1), (0.2, 4)):
        theta_sgd = np.zeros(5000)
        for _ in range(2000):
            theta_sgd = theta_sgd - eta * (theta_sgd + rng.normal(size=5000) / np.sqrt(batch))
        r["sgd_variance"][(eta, batch)] = theta_sgd.var()

    # Solution 6: escape rates
    rates = {}
    for temperature, seed in ((0.5, 15), (0.4, 16), (0.33, 17), (0.28, 18)):
        rng = np.random.default_rng(seed)
        h, x, arrival, t = 0.01, np.full(1000, -1.0), np.full(1000, np.nan), 0.0
        while np.isnan(arrival).any() and t < 3000.0:
            active = np.isnan(arrival)
            x[active] = x[active] - U_prime(x[active]) * h + np.sqrt(2 * temperature * h) * rng.normal(size=active.sum())
            t += h
            arrival[active & (x >= 1.0)] = t
        arrival[np.isnan(arrival)] = 3000.0
        rates[temperature] = 1 / arrival.mean()
    inverse_T = np.array([1 / T for T in rates])
    log_rates = np.log(np.array(list(rates.values())))
    r["kramers"] = (inverse_T, log_rates)
    r["kramers_slope"] = np.polyfit(inverse_T, log_rates, 1)[0]

    # 4.8 forward diffusion (snapshots only)
    rng = np.random.default_rng(9)
    centers = np.array([[2.0, 1.0], [-1.5, -1.0]])
    data = centers[rng.integers(0, 2, size=4000)] + 0.15 * rng.normal(size=(4000, 2))
    r["diffusion"] = {}
    for t in (0.0, 0.5, 1.0, 3.0, 6.0):
        r["diffusion"][t] = np.exp(-t / 2) * data + np.sqrt(1 - np.exp(-t)) * rng.normal(size=data.shape)
    return r


def check(r):
    for got, want in zip(r["example2"], NOTEBOOK["example2"]):
        assert abs(got - want) < 6e-7
    assert abs(r["ou_exact_variance"] - NOTEBOOK["ou_exact_variance"]) < 6e-5
    for got, want in zip(r["orders"], NOTEBOOK["orders"]):
        assert abs(got - want) < 6e-3
    for got, want in zip(r["gbm_mean_median"], NOTEBOOK["gbm_mean_median"]):
        assert abs(got - want) < 6e-3
    for T, value in NOTEBOOK["langevin_crossings"].items():
        assert abs(r["langevin_crossings"][T] - value) < 6e-3, T
    for key, value in NOTEBOOK["sgd_variance"].items():
        assert abs(r["sgd_variance"][key] - value) < 6e-6, key
    assert abs(r["kramers_slope"] - NOTEBOOK["kramers_slope"]) < 6e-3


# ================================================================ sheet
def sheet():
    r = compute()
    check(r)
    fig = new_figure("Stochastic differential equations",
                     r"$dX = f\,dt + g\,dW$: a drift plus Gaussian kicks of size $\sqrt{h}$ "
                     "— clouds instead of points, samplers, SGD noise and diffusion models")
    gs = grid(fig)

    # [0,0] formulas
    panel(fig.add_subplot(gs[0, 0]), "The rules", [
        r"$W(t) - W(s) \sim \mathcal{N}(0,\, t - s)$:  spread $\propto \sqrt{t}$",
        r"Euler-Maruyama: $X_{n+1} = X_n + f h + g\sqrt{h}\,Z_n$",
        r"   strong order 1/2, weak order 1",
        r"OU $dX = -\theta(X - \mu)dt + \sigma dW$ $\to$ $\mathcal{N}(\mu,\, \sigma^2/2\theta)$",
        r"Itô: $(dW)^2 = dt$,  $d\varphi = \varphi' dX + \frac{1}{2}\varphi'' g^2 dt$",
        r"Langevin $dX = -\nabla U dt + \sqrt{2T} dW$ samples $e^{-U/T}$",
        r"SGD near a minimum: variance $\approx \eta s^2 / (2\lambda B)$",
        r"diffusion forward: $X_t = e^{-t/2}x_0 + \sqrt{1 - e^{-t}}\,Z$",
    ], fontsize=11.0, spacing=0.1)

    # [0,1] Brownian paths
    ax = fig.add_subplot(gs[0, 1])
    times, paths = r["brownian"]
    for k in range(20):
        ax.plot(times, paths[k], lw=0.7, color=BLUE, alpha=0.55)
    ax.plot(times, 2 * np.sqrt(times), "--", color=INK, lw=1.8)
    ax.plot(times, -2 * np.sqrt(times), "--", color=INK, lw=1.8)
    ax.text(0.3, 3.4, r"dashed: $\pm 2\sqrt{t}$", fontsize=11)
    ax.set_xlabel("t")
    ax.set_ylabel("W(t)")
    ax.set_title("Brownian motion: spread like $\\sqrt{t}$")
    ax.grid(True)

    # [0,2] OU
    ax = fig.add_subplot(gs[0, 2])
    times, kept = r["ou"]
    for k in range(30):
        ax.plot(times, kept[:, k], lw=0.5, color=BLUE, alpha=0.5)
    mean = MU + (X_START - MU) * np.exp(-THETA * times)
    sd = np.sqrt(SIGMA ** 2 / (2 * THETA) * (1 - np.exp(-2 * THETA * times)))
    ax.plot(times, mean, color=INK, lw=2.2)
    ax.plot(times, mean + 2 * sd, "--", color=ORANGE, lw=1.6)
    ax.plot(times, mean - 2 * sd, "--", color=ORANGE, lw=1.6)
    ax.set_xlabel("t")
    ax.set_ylabel("X(t)")
    ax.set_title(r"OU: $dX = -2(X - 1)dt + 0.6\,dW$")
    ax.grid(True)

    # [1,0] Langevin
    ax = fig.add_subplot(gs[1, 0])
    for temperature, color in ((1.0, BLUE), (0.4, ORANGE)):
        samples, x_grid, density = r["langevin"][temperature]
        ax.hist(samples, bins=70, range=(-2, 2), density=True, color=color, alpha=0.35)
        ax.plot(x_grid, density, color=color, lw=2, label=f"T = {temperature}: $e^{{-U/T}}$")
    ax.set_xlim(-2, 2)
    ax.set_xlabel("x")
    ax.set_ylabel("density")
    ax.set_title(r"Langevin on $U = 2(x^2 - 1)^2$")
    ax.grid(True)
    ax.legend(loc="upper center", fontsize=9.5)

    # [1,1] forward diffusion
    sub = gs[1, 1].subgridspec(1, 3, wspace=0.08)
    circle = np.linspace(0, 2 * np.pi, 200)
    for k, t in enumerate((0.0, 1.0, 6.0)):
        ax = fig.add_subplot(sub[0, k])
        points = r["diffusion"][t]
        ax.scatter(points[:1200, 0], points[:1200, 1], s=2, color=BLUE, alpha=0.4)
        ax.plot(2 * np.cos(circle), 2 * np.sin(circle), "--", color=INK, lw=0.8)
        ax.set_xlim(-4, 4)
        ax.set_ylim(-4, 4)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"t = {t:g}", fontsize=10.5)
    fig.text(0.5, 0.385, "Diffusion forward process: data → N(0, I)", ha="center", fontsize=13, weight="bold")

    # [1,2] numbers
    o = r["orders"]
    g = r["gbm_mean_median"]
    c = r["langevin_crossings"]
    s = r["sgd_variance"]
    panel(fig.add_subplot(gs[1, 2]), "What the numbers say", [
        f"Example 2 by hand: X1 = {r['example2'][0]:.6f}, X2 = {r['example2'][1]:.6f}",
        f"OU exact sampler, h = 0.25: variance {r['ou_exact_variance']:.4f} (target 0.09)",
        f"Euler-Maruyama orders: strong {o[0]:.2f}, weak {o[1]:.2f}",
        f"GBM after 10 years: mean {g[0]:.2f}, median {g[1]:.2f} (Itô: σ²/2)",
        f"Langevin crossings per path: {c[1.0]:.2f} (T = 1), {c[0.4]:.2f} (T = 0.4)",
        f"escape rate vs 1/T: slope {r['kramers_slope']:.2f} (Kramers −ΔU = −2)",
        f"SGD variance, η = 0.1: B = 1 {s[(0.1, 1)]:.4f},  B = 4 {s[(0.1, 4)]:.4f}",
    ], fontsize=10.6, spacing=0.1)

    _save(fig, folder=NOTEBOOKS / "img", name="07_stochastic_differential_equations.png")


if __name__ == "__main__":
    sheet()
