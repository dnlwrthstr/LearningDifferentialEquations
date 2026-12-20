#!/usr/bin/env python3
"""Concept sheet for notebooks/05_linear_systems_and_eigenvalues.ipynb.

Recomputes every number on the sheet from the notebook's matrices and seeds (Examples 1 and 3,
gradient descent on the seeded 5-dimensional quadratic of 4.5, the linear recurrences of 4.6, the
coupled masses of 4.4, and Solutions 4, 5 and 6) and checks them against the values the notebook
prints. Everything is CPU numpy with fixed seeds, so the checks are exact up to the printed
rounding. The values are the NOTEBOOK constants below, copied into this script because committed
notebooks carry no outputs: update them when the notebook's printed numbers change.

Writes notebooks/img/05_linear_systems_and_eigenvalues.png. Runs in a few seconds.

Run from anywhere:  python scripts/make_05_concept_images.py
"""
import numpy as np

from viz_style import (REPO, INK, INK2, MUTED, BLUE, ORANGE, AQUA, new_figure, grid, panel)
from viz_style import save as _save

NOTEBOOKS = REPO / "notebooks"

# Values printed by the notebook.
NOTEBOOK = {
    "example1_x1": (0.785546, 0.685972), "example3_x2": 0.455938,
    "gd_steps": 327, "gd_prediction": 345,
    "rnn_ratio": {0.9: 2.389e-05, 1.1: 7.775e+03},
    "frequencies": (1.0, 1.732051),
    "tank_peak": 18.3940, "nonnormal_max": 2.5635, "nonnormal_time": 0.663,
    "h_limits": {"euler": 0.0769, "midpoint": 0.2712, "rk4": 0.5771},
}

A_NODE = np.array([[-2.0, 1.0], [1.0, -2.0]])
A_SADDLE = np.array([[1.0, 2.0], [2.0, 1.0]])
A_SPIRAL = np.array([[-1.0, -2.0], [2.0, -1.0]])
A_CENTER = np.array([[0.0, 1.0], [-1.0, 0.0]])
A_DEFECTIVE = np.array([[-1.0, 1.0], [0.0, -1.0]])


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


# ================================================================ compute
def compute():
    r = {}
    r["example1_x1"] = tuple(expm_series(A_NODE * 1.0) @ np.array([3.0, 1.0]))
    r["example3_x2"] = (expm_series(A_SPIRAL * np.pi / 4) @ np.array([1.0, 0.0]))[1]

    rng = np.random.default_rng(0)
    Q, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    curvatures = np.array([1.0, 3.0, 10.0, 25.0, 50.0])
    H = Q @ np.diag(curvatures) @ Q.T
    e0 = rng.normal(size=5)
    kappa = curvatures.max() / curvatures.min()
    eta = 2 / (curvatures.min() + curvatures.max())
    error, steps = e0.copy(), 0
    while np.linalg.norm(error) > 1e-6 * np.linalg.norm(e0):
        error = error - eta * H @ error
        steps += 1
    r["gd_steps"] = steps
    r["gd_prediction"] = round(np.log(1e6) / np.log((kappa + 1) / (kappa - 1)))

    rng = np.random.default_rng(1)
    W_raw = rng.normal(size=(20, 20)) / np.sqrt(20)
    radius = np.max(np.abs(np.linalg.eigvals(W_raw)))
    r["rnn_ratio"], r["rnn_norms"] = {}, {}
    for target in (0.9, 1.0, 1.1):
        W = W_raw * target / radius
        hidden = rng.normal(size=20)
        norms = [np.linalg.norm(hidden)]
        for _ in range(100):
            hidden = W @ hidden
            norms.append(np.linalg.norm(hidden))
        r["rnn_ratio"][target] = norms[-1] / norms[0]
        r["rnn_norms"][target] = np.array(norms) / norms[0]

    K = np.array([[2.0, -1.0], [-1.0, 2.0]])
    r["frequencies"] = tuple(np.sqrt(np.linalg.eigvalsh(K)))

    A_tanks = np.array([[-1.0, 0.0], [1.0, -1.0]]) / 50
    times = np.linspace(0, 300, 30001)[::100]
    r["tank_peak"] = max((expm_series(A_tanks * t) @ np.array([50.0, 0.0]))[1] for t in times)

    A_nonnormal = np.array([[-1.0, 10.0], [0.0, -2.0]])
    times = np.linspace(0, 5, 5001)
    amplification = np.array([np.linalg.norm(expm_series(A_nonnormal * t), 2) for t in times])
    r["nonnormal_max"] = amplification.max()
    r["nonnormal_time"] = times[np.argmax(amplification)]

    eigenvalues = np.linalg.eigvals(np.array([[-1.0, -5.0], [5.0, -1.0]]))
    stability = {"euler": lambda z: 1 + z, "midpoint": lambda z: 1 + z + z ** 2 / 2,
                 "rk4": lambda z: 1 + z + z ** 2 / 2 + z ** 3 / 6 + z ** 4 / 24}
    h_scan = np.linspace(1e-4, 1.0, 100000)
    r["h_limits"] = {}
    for name, R in stability.items():
        stable = np.all(np.abs(R(np.outer(h_scan, eigenvalues))) < 1, axis=1)
        r["h_limits"][name] = h_scan[np.argmin(stable)]
    return r


def check(r):
    for got, want in zip(r["example1_x1"], NOTEBOOK["example1_x1"]):
        assert abs(got - want) < 6e-7
    assert abs(r["example3_x2"] - NOTEBOOK["example3_x2"]) < 6e-7
    assert r["gd_steps"] == NOTEBOOK["gd_steps"] and r["gd_prediction"] == NOTEBOOK["gd_prediction"]
    for target, value in NOTEBOOK["rnn_ratio"].items():
        assert abs(r["rnn_ratio"][target] / value - 1) < 1e-3, target
    for got, want in zip(r["frequencies"], NOTEBOOK["frequencies"]):
        assert abs(got - want) < 6e-7
    assert abs(r["tank_peak"] - NOTEBOOK["tank_peak"]) < 6e-5
    assert abs(r["nonnormal_max"] - NOTEBOOK["nonnormal_max"]) < 6e-5
    assert abs(r["nonnormal_time"] - NOTEBOOK["nonnormal_time"]) < 6e-4
    for name, value in NOTEBOOK["h_limits"].items():
        assert abs(r["h_limits"][name] - value) < 6e-5, name


def portrait(ax, A, title):
    grid_points = np.linspace(-2, 2, 31)
    X, Y = np.meshgrid(grid_points, grid_points)
    ax.streamplot(X, Y, A[0, 0] * X + A[0, 1] * Y, A[1, 0] * X + A[1, 1] * Y, color=MUTED,
                  density=0.8, linewidth=0.7, arrowsize=0.7)
    eigenvalues, V = np.linalg.eig(A)
    for k in range(2):
        if abs(eigenvalues[k].imag) < 1e-12:
            d = V[:, k].real
            ax.plot([-3 * d[0], 3 * d[0]], [-3 * d[1], 3 * d[1]], color=ORANGE, lw=1.6)
    ax.plot(0, 0, "o", color=INK, markersize=4)
    ax.set_xlim(-2, 2)
    ax.set_ylim(-2, 2)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10.5, pad=4)


# ================================================================ sheet
def sheet():
    r = compute()
    check(r)
    fig = new_figure("Linear systems and eigenvalues",
                     "Eigenvectors are straight-line solutions, eigenvalues are rates: "
                     r"$\mathbf{x}' = A\mathbf{x}$ decouples, and $e^{At}$ solves it")
    gs = grid(fig)

    # [0,0] formulas
    panel(fig.add_subplot(gs[0, 0]), "The method", [
        r"$A\mathbf{v} = \lambda\mathbf{v}$  $\Rightarrow$  $e^{\lambda t}\mathbf{v}$ is a solution",
        r"$\mathbf{x}(t) = \sum_i c_i e^{\lambda_i t}\mathbf{v}_i$,  $\mathbf{c} = V^{-1}\mathbf{x}_0$",
        r"$\mathbf{x}(t) = e^{At}\mathbf{x}_0$,  $e^{At} = \sum_k (At)^k / k!$",
        r"   $= V e^{\Lambda t} V^{-1}$;  defective: $e^{\lambda t}(I + Nt)$",
        r"$\lambda = \alpha \pm i\beta$: rotate at $\beta$, scale by $e^{\alpha t}$",
        r"stable $\Leftrightarrow$ every Re $\lambda < 0$; time scale $1/|$Re $\lambda|$",
        r"2x2: $\tau$ = trace, $\Delta$ = det; $\Delta < 0$ saddle,",
        r"   $\tau^2 \gtrless 4\Delta$ node / spiral, $\tau = 0$ center",
        r"gradient flow: $\mathbf{e}' = -H\mathbf{e}$,  rates = curvatures",
    ], fontsize=10.8, spacing=0.098)

    # [0,1] trace-determinant plane
    ax = fig.add_subplot(gs[0, 1])
    tau = np.linspace(-5, 5, 400)
    ax.fill_between(tau, -4, 0, color=ORANGE, alpha=0.10)
    ax.fill_between(tau, 0, tau ** 2 / 4, color=AQUA, alpha=0.12)
    ax.fill_between(tau, tau ** 2 / 4, 7, color=BLUE, alpha=0.10)
    ax.plot(tau, tau ** 2 / 4, color=INK, lw=1.4)
    ax.axhline(0, color=INK, lw=1)
    ax.plot([0, 0], [0, 7], color=INK, lw=2.2)
    for name, A, offset in (("node", A_NODE, (6, 4)), ("saddle", A_SADDLE, (6, 4)), ("spiral", A_SPIRAL, (6, 4)),
                            ("center", A_CENTER, (6, 4)), ("defective", A_DEFECTIVE, (-60, 6))):
        point = (np.trace(A), np.linalg.det(A))
        ax.plot(*point, "o", color=INK, markersize=6)
        ax.annotate(name, point, textcoords="offset points", xytext=offset, fontsize=10)
    for text, position in (("saddles", (-4.5, -3)), ("nodes", (-4.9, 0.35)), ("spirals", (-1.6, 6.0)),
                           ("nodes", (3.6, 1.5))):
        ax.text(*position, text, fontsize=10.5, color=INK2)
    ax.set_xlim(-5, 5)
    ax.set_ylim(-4, 7)
    ax.set_xlabel(r"trace $\tau$  (stable for $\tau < 0$)")
    ax.set_ylabel(r"determinant $\Delta$")
    ax.set_title("Trace and determinant decide the type")
    ax.grid(True)

    # [0,2] portraits
    sub = gs[0, 2].subgridspec(2, 2, hspace=0.25, wspace=0.1)
    for k, (A, title) in enumerate(((A_NODE, "stable node"), (A_SADDLE, "saddle"),
                                    (A_SPIRAL, "stable spiral"), (A_CENTER, "center"))):
        portrait(fig.add_subplot(sub[k // 2, k % 2]), A, title)

    # [1,0] modes
    ax = fig.add_subplot(gs[1, 0])
    t_line = np.linspace(0, 6, 300)
    ax.semilogy(t_line, 2 * np.exp(-t_line), color=BLUE, lw=2, label=r"slow mode $2e^{-t}$, $\lambda = -1$")
    ax.semilogy(t_line, np.exp(-3 * t_line), color=ORANGE, lw=2, label=r"fast mode $e^{-3t}$, $\lambda = -3$")
    norms = [np.linalg.norm(expm_series(A_NODE * t) @ np.array([3.0, 1.0])) for t in t_line]
    ax.semilogy(t_line, norms, "--", color=INK, lw=1.4, label=r"$|\mathbf{x}(t)|$")
    ax.set_xlabel("t")
    ax.set_ylabel("size (log scale)")
    ax.set_title("Example 1: each mode at its own rate")
    ax.grid(True, which="both")
    ax.legend(loc="lower left", fontsize=9.5)

    # [1,1] gradient flow and descent
    ax = fig.add_subplot(gs[1, 1])
    H_bowl = np.diag([1.0, 10.0])
    g1, g2 = np.meshgrid(np.linspace(-6, 6, 200), np.linspace(-1.6, 1.6, 200))
    ax.contour(g1, g2, 0.5 * (g1 ** 2 + 10 * g2 ** 2), levels=np.geomspace(0.05, 20, 10), colors=MUTED,
               linewidths=0.7)
    flow = np.array([expm_series(-H_bowl * t) @ np.array([5.0, 1.0]) for t in np.linspace(0, 6, 200)])
    ax.plot(flow[:, 0], flow[:, 1], color=BLUE, lw=2.4, label="gradient flow")
    point, path = np.array([5.0, 1.0]), [np.array([5.0, 1.0])]
    for _ in range(25):
        point = point - 0.18 * H_bowl @ point
        path.append(point)
    path = np.array(path)
    ax.plot(path[:, 0], path[:, 1], "o-", color=ORANGE, lw=1.1, markersize=3.5, label="gradient descent, η = 0.18")
    ax.set_xlabel(r"$\theta_1$ (flat, $\lambda = 1$)")
    ax.set_ylabel(r"$\theta_2$ (steep, $\lambda = 10$)")
    ax.set_title(r"Ill-conditioned bowl, $\kappa = 10$")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=9.5)

    # [1,2] numbers
    h = r["h_limits"]
    panel(fig.add_subplot(gs[1, 2]), "What the numbers say", [
        f"Example 1: x(1) = ({r['example1_x1'][0]:.4f}, {r['example1_x1'][1]:.4f})",
        f"κ = 50 in 5-D, best η: {r['gd_steps']} descent steps (predicted {r['gd_prediction']})",
        f"coupled masses: frequencies {r['frequencies'][0]:.0f} and {r['frequencies'][1]:.3f}",
        f"two tanks (defective): peak {r['tank_peak']:.2f} kg = 50/e at t = 50 min",
        f"non-normal, eigenvalues −1, −2: grows ×{r['nonnormal_max']:.2f} by t = {r['nonnormal_time']:.2f}",
        f"λ = −1 ± 5i: largest stable h Euler {h['euler']:.4f},",
        f"   midpoint {h['midpoint']:.4f}, RK4 {h['rk4']:.4f}",
        "linear recurrence, 100 steps, spectral radius",
        f"   0.9: ×{r['rnn_ratio'][0.9]:.1e}     1.1: ×{r['rnn_ratio'][1.1]:.1e}",
    ], fontsize=10.4, spacing=0.085)

    _save(fig, folder=NOTEBOOKS / "img", name="05_linear_systems_and_eigenvalues.png")


if __name__ == "__main__":
    sheet()
