"""MP4 of one launch in the inertial frame, black background for slides (needs ffmpeg on PATH).

    python -m runs.make_orbit_video
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation
from scipy.integrate import solve_ivp
from systems.restricted.model import MU, launch
from systems.restricted.fate import COLORS
from systems.restricted.reference import rhs

C, X0, Y0 = 3.2, 0.52, -0.195   # launch (rotating frame, alpha = 90 deg): swaps primaries ~15 times, leaves view at t ~ 77
T_END = 84.0
FPS, SPEED, SUB = 60, 2.5, 8   # video fps, time units per second, trail samples per frame
VIEW = 2.0                     # half-width of the frame
BODIES = [("primary 1", COLORS[2], 3, 1.2, 1.5), ("primary 2", COLORS[3], 3, 1.2, 1.5), ("test particle", "white", 1.5, 0.5, 6.0)]
# (label, colour, marker size, trail width, trail length in time units); not to scale: a primary's true radius is under a pixel

if __name__ == "__main__":
    sol = solve_ivp(rhs, (0, T_END), launch(X0, Y0, C), method="DOP853", rtol=1e-12, atol=1e-14, dense_output=True)
    t = np.arange(0, T_END, SPEED / (FPS * SUB))
    x, y = sol.sol(t)[:2]
    c, s = np.cos(t), np.sin(t)   # rotating -> inertial: rotate by angle t
    paths = [np.column_stack([-MU * c, -MU * s]), np.column_stack([(1 - MU) * c, (1 - MU) * s]),
             np.column_stack([x * c - y * s, x * s + y * c])]

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set(xlim=(-VIEW, VIEW), ylim=(-VIEW, VIEW), aspect="equal")
    lines = [(ax.plot([], [], color=color, lw=lw, alpha=0.6)[0], ax.plot([], [], "o", color=color, ms=ms, label=label)[0])
             for label, color, ms, lw, _ in BODIES]
    ax.legend(loc="upper right")
    fig.tight_layout()

    def show(f):
        k = f * SUB
        for (trail, dot), path, (*_, length) in zip(lines, paths, BODIES):
            trail.set_data(*path[max(0, k - round(length / SPEED * FPS * SUB)): k + 1].T)
            dot.set_data(path[k, :1], path[k, 1:])

    path = f"data/restricted/orbit_inertial_C{C:g}_x{X0:g}_y{Y0:g}_T{T_END:g}.mp4"
    FuncAnimation(fig, show, frames=len(t) // SUB).save(path, writer=FFMpegWriter(fps=FPS, extra_args=["-crf", "18"]), dpi=180)
    print("saved", path)
