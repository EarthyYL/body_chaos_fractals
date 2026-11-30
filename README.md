# Fractal basins in the three-body problem

![Basin map of the restricted three-body problem at C = 3.2](docs/basins_C3.2_N5001.png)

![Detail of the basin map at full resolution](docs/basins_C3.2_N5001_detail.png)

These fractals show the end behavior of a test particle launched from each point of the plane, in the circular restricted three-body problem (equimassive primaries, Jacobi constant C = 3.2). These images have been rendered at 5001x5001 px (25 MP).

## The model

We are primarily investigating the circular restricted three-body problem, in which a massless third body moves around two massive bodies (primaries) that themselves move in circular orbits about their common center of mass.
We choose to approach this problem in the frame rotating with the two primaries. Units: G = 1, total mass 1,
separation 1, angular velocity 1. Primaries of mass 1 − μ and μ sit at (−μ, 0) and (1 − μ, 0), and the test particle is
massless:

$$\ddot x = 2\dot y + x - \frac{(1-\mu)(x+\mu)}{r_1^3} - \frac{\mu\,(x-1+\mu)}{r_2^3}, \qquad
\ddot y = -2\dot x + y - \frac{(1-\mu)\,y}{r_1^3} - \frac{\mu\,y}{r_2^3}$$

The Jacobi constant $C = 2\Omega - v^2$, with $\Omega = \tfrac12(x^2+y^2) + \tfrac{1-\mu}{r_1} + \tfrac{\mu}{r_2}$, is
conserved. Fixing C and launching perpendicular to the position vector (counter-clockwise) reduces the 4D phase space to
a 2D map of launch positions (the angle sweep below repeats it for every launch angle α from the position vector). Points where $2\Omega < C$ are forbidden. Below C ≈ 3.4568 the necks at the L2 and L3
points open, so the particle can escape.

| Fate | Meaning |
|---|---|
| bound | nothing happening, still bound at t = 100 |
| escapes | beyond r = 10 from the centre of mass, with positive energy in the inertial frame |
| crashes into primary 1 or 2 | comes within 10⁻³ of that primary's centre |
| forbidden | the launch point is not reachable at this C |

## Setup

```bash
sudo apt install g++ make libboost-dev      # C++17 compiler, make and the Boost headers (Ubuntu)
conda env create -f environment.yml
conda activate body-chaos-fractals
make                                        # builds the C++ integrator; rerun after editing fast.cpp
python -m pytest                            # tests: the C++ integrator against the scipy reference
```

Without a C++ compiler (on Windows, for example), skip `apt` and `make`, and add `--scipy` to the commands below. It will use the scipy reference integrator, which is (near) identical, but about 200 times slower.

## Running

Run everything from the repository root:

```bash
python -m runs.restricted_basins fixed_c          # C = 3.2 map at 601 × 601 (runtime: ~seconds)
python -m runs.restricted_basins fixed_c 5001     # same map at 5001 × 5001: (runtime: ~minutes)
python -m runs.restricted_basins rest             # launches at rest in the rotating frame (each with its own C)
python -m runs.restricted_basins fixed_c_inset    # the 601 map with its centre recomputed 3 times finer
python -m runs.make_angle_sweep_video             # looping GIF: the C = 3.2 map as the launch angle turns through 360° (401 × 401, every 5°; ~6 min)
python -m runs.make_angle_sweep_video 601 2.5     # same at 601 × 601, every 2.5° (~25 min)
python -m runs.make_orbit_video                   # MP4 of one launch in the inertial frame, black background for slides (needs ffmpeg; ~1 min)
python -m runs.make_launch_diagram                # PNG of the α = 90° launch directions at C = 3.2 and the forbidden region, for slides
python -m runs.compare_integrator_accuracy        # accuracy vs cost of integrators, tolerances and float types (C = 3.2, 401 × 401; ~13 min)
python -m runs.compare_precision_and_tolerance    # wrong pixels at each tolerance in float, double and long double (shares the cache above)
python -m runs.measure_boundary_dimension         # boundary dimension at C = 3.2: fate changes vs start shift ε, 100k random (x, y, α) points (~45 min)
python -m runs.measure_boundary_dimension 50000 400   # same on 50k points, integrated to T = 400 instead of 100 (~50 min)
```

Results go to `data/` as `.npz` caches plus PNG figures (and GIFs for the angle sweep). Cache names encode every parameter, and re-running a
command resumes an interrupted run. C++ caches carry an `_f78` tag in their names and `--scipy` caches don't, so the two
integrators never mix in one map.

## Layout

| Path | Contents |
|---|---|
| `lib/` | system-independent tools: `sweep.py` (parallel, resumable grid sweeps over any `fn(x, y)`), `plotting.py` |
| `systems/restricted/` | restricted problem: `model.py` (constants, effective potential, launch rule), `fate.py` (fate of each pixel; calls the C++ integrator), `fast.cpp` (C++ equations of motion, events and integrator), `reference.py` (the same in Python with scipy, for testing) |
| `runs/` | scripts that produce the maps |
| `tests/` | pytest tests; run `python -m pytest` from the repository root |
| `Makefile` | builds `systems/restricted/_fast*.so` from `fast.cpp`, and `compile_flags.txt` |

## Accuracy

- **Integrator.** Maps use a 7(8)-order Runge–Kutta–Fehlberg method from Boost.Odeint (rtol 10⁻¹⁰, atol 10⁻¹²), compiled
  as a Python extension with pybind11. It is about 200 times faster than the original scipy `solve_ivp` (DOP853) code,
  which is kept in `systems/restricted/reference.py` for testing.
- **Chaos.** In chaotic regions, individual pixel fates are not reproducible. Shifting a launch by 10⁻⁹, or changing the
  integrator or its tolerance, can change them. The two integrators agree on 99.2% of the pixels of the 601 × 601 map,
  and essentially every disagreement sits on a basin boundary. The basin geometry and the fate statistics are robust;
  individual boundary pixels are not.
- **Event times.** The time of an escape or crash is taken at the end of the integration step in which it happened.
- **Symmetry.** With μ = 0.5, rotating a launch by 180° gives the same fate with the primaries swapped, so only half of
  each grid is integrated and the rest is mirrored.

## Why the restricted problem

We started with the full three-body problem, using the figure-eight orbit with one body's start shifted. However, that problem lives in a 12D phase space, and, when cutting a 2D slice through that space, there is little structure, mostly just noise and random blobs. Constricting the problem (to a 3D phase space) reveals interesting symmetries and contiguous phase volumes that are still readable to the human eye. For reference, the full three-body code is in the git history up to commit `fbdf65c`.
