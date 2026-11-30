"""Wrong-pixel fraction of Fehlberg 7(8) at each tolerance and precision type, at C = 3.2

    python -m runs.compare_precision_and_tolerance [N]   # default 401
"""
import sys
import numpy as np
from runs.compare_integrator_accuracy import REF, SPAN, study_folder, sweep
from systems.restricted.fate import FORBIDDEN

TOL_LIST = [10.0 ** -k for k in range(4, 17)]
PRECISIONS = {"float": np.float32, "double": np.float64, "long double": np.longdouble}   # long double: 80-bit on x86 Linux

if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 401
    folder = study_folder(N)
    xs = np.linspace(-SPAN, SPAN, N)
    ref = sweep(REF, xs, folder)["fates"]
    allowed = ref != FORBIDDEN

    rows = []
    for tol in TOL_LIST:
        cells = []
        for precision, dtype in PRECISIONS.items():
            if tol < np.finfo(dtype).eps / 100:   # far below round-off: cost explodes (float at 1e-10: ~6M RHS evaluations per launch)
                cells.append("-")
            else:
                fates = sweep(("f78", precision, tol, "double"), xs, folder)["fates"]
                cells.append(f"{100 * np.mean(fates[allowed] != ref[allowed]):#.3g}%")
        rows.append(cells)

    print(f"\nFehlberg 7(8): % of allowed pixels whose fate differs from the reference ({REF[1]}, {REF[2]:g})")
    print(f"{'tolerance':>9s}" + "".join(f"{p:>13s}" for p in PRECISIONS))
    for tol, cells in zip(TOL_LIST, rows):
        print(f"{tol:9.0e}" + "".join(f"{c:>13s}" for c in cells))
    print(f"{'eps':>9s}" + "".join(f"{np.finfo(t).eps:13.1e}" for t in PRECISIONS.values()))
