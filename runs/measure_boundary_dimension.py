"""Uncertainty exponent and basin-boundary dimension at fixed C, by Monte Carlo over the whole (x, y, alpha) energy level.

    python -m runs.measure_boundary_dimension [M] [T]   # default 100000 sample points, cutoff T_MAX
"""
import math
import sys
from functools import partial
import numpy as np
import matplotlib.pyplot as plt
from lib.sweep import grid_sweep
from systems.restricted.model import MU, R_COLL, R_ESC, omega
from systems.restricted.fate import FORBIDDEN, T_MAX, fate_fast, pixel_fixed_c

C = 3.2
SPAN = 1.5
SEED = 0
EPS = [10.0 ** -k for k in range(2, 15)]
REF = ("f78", "long double", 1e-17)
TOLS = [10.0 ** -k for k in range(4, 15)]   # Fehlberg 7(8) in double on the unshifted points; 1e-14 is the reference check
FIELDS = ("fates", "times", "drifts", "rhs")


def sample(i):
    """Point i: uniform in |x|, |y| <= SPAN and alpha in [0, 2 pi), redrawn until allowed at C."""
    rng = np.random.default_rng((SEED, i))
    while True:
        x, y = rng.uniform(-SPAN, SPAN, 2)
        if 2 * omega(x, y) >= C:
            return np.array([x, y, rng.uniform(0, 2 * math.pi)])


def run(i, j, cfg, t_max=T_MAX):
    """Fate of point i, shifted by EPS[j - 1] in a random (x, y, alpha) direction when j > 0 (1 radian = 1 length unit)."""
    p = sample(int(i))
    if j > 0:
        u = np.random.default_rng((SEED, int(i), int(j))).normal(size=3)
        p += EPS[int(j) - 1] * u / np.linalg.norm(u)
    integrate = partial(fate_fast, method=cfg[0], precision=cfg[1], tol=cfg[2])
    return pixel_fixed_c(p[0], p[1], C, t_max, integrate=integrate, alpha=p[2])


def flips(base, other, keep):
    """Fraction of kept points whose fate differs, and how many points were kept."""
    ok = keep & (other != FORBIDDEN)
    return np.mean(other[ok] != base[ok]), ok.sum()


if __name__ == "__main__":
    M = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
    T = float(sys.argv[2]) if len(sys.argv) > 2 else T_MAX
    folder = f"data/restricted/dimension3d_C{C:g}_mu{MU:g}_span{SPAN:g}_T{T:g}_coll{R_COLL:g}_esc{R_ESC:g}_M{M}_seed{SEED}"
    ids = np.arange(M, dtype=float)

    shifted = grid_sweep(partial(run, cfg=REF, t_max=T), ids, np.arange(len(EPS) + 1.0),
                         f"{folder}/shifts_{len(EPS)}eps_f78_longdouble_1e-17.npz", FIELDS)["fates"]
    base = shifted[0]
    every = np.ones(M, bool)
    f_all, n_all = np.array([flips(base, s, every) for s in shifted[1:]]).T
    f_nb, n_nb = np.array([flips(base, s, (base != 0) & (s != 0)) for s in shifted[1:]]).T

    tol = {t: grid_sweep(partial(run, cfg=("f78", "double", t), t_max=T), ids, np.zeros(1), f"{folder}/f78_double_{t:g}.npz",
                         FIELDS)["fates"][0] for t in TOLS}
    settled = tol[TOLS[-1]] == base
    wrong = [np.mean(tol[t][settled] != base[settled]) for t in TOLS[:-1]]

    eps = np.array(EPS)
    print(f"{M} points; reference agrees with double at rtol {TOLS[-1]:g} on {settled.mean():.3%}")
    print(f"{'eps':>7s} {'flip (all)':>11s} {'slope':>6s} {'flip (no bound)':>16s} {'slope':>6s}")
    slope = lambda f: np.r_[np.nan, np.diff(np.log(f)) / np.diff(np.log(eps))]
    for row in zip(eps, f_all, slope(f_all), f_nb, slope(f_nb)):
        print("{:7.0e} {:11.2e} {:6.2f} {:16.2e} {:6.2f}".format(*row))
    for t, w in zip(TOLS, wrong):
        print(f"f78 double rtol {t:7.0e}: wrong {w:.2e}")

    fit = lambda f, n: (eps <= 1e-4) & (f * n >= 10)   # enough flips for a log
    a_all, a_nb = (np.polyfit(np.log(eps[fit(f, n)]), np.log(f[fit(f, n)]), 1)[0] for f, n in ((f_all, n_all), (f_nb, n_nb)))
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    for f, n, a, color, label in ((f_all, n_all, a_all, "#2a78d6", "all fates"), (f_nb, n_nb, a_nb, "#eb6834", f"bound at t={T:g} left out")):
        ax.errorbar(eps, f, yerr=np.sqrt(f * (1 - f) / n), color=color, marker="o", ms=5, lw=2, capsize=3,
                    label=f"start shifted by ε, {label}: α = {a:.2f}, D = {3 - a:.2f}")
    ax.plot(TOLS[:-1], wrong, color="#1baf7a", marker="o", ms=5, lw=2, ls="--", label="Fehlberg 7(8) in double at rtol = ε, vs reference")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("ε: start shift, or integrator tolerance")
    ax.set_ylabel("fraction of points whose fate changes")
    ax.grid(True, which="major", color="#e4e3df", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title(f"Basin-boundary uncertainty at C = {C:g}, T = {T:g}: {M} random points over (x, y, α)\n"
                 f"α = fitted slope for ε ≤ 1e-4 (shifts with at least 10 flips); boundary dimension D = 3 − α", fontsize=11)
    fig.savefig(f"{folder}.png", dpi=150)
    print("saved", f"{folder}.png")
