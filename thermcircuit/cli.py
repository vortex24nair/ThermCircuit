"""Command line: python -m thermcircuit case.yaml [-o outdir] [options]"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

from .case import Case
from .model import ThermalModel
from .report import write_outputs


def main(argv=None):
    """Console entry point: returns an exit code."""
    import sys
    args = sys.argv[1:] if argv is None else list(argv)
    if args and args[0] == "gui":
        from .gui.server import main as gui_main
        gui_main(args[1:])
        return 0
    run(args)
    return 0


def run(args):
    """Run a case from command-line arguments; returns the solved model."""
    ap = argparse.ArgumentParser(prog="thermcircuit",
                                 description="Build, solve and verify a lumped thermal network from surface meshes.")
    ap.add_argument("case", help="case YAML file")
    ap.add_argument("-o", "--out", default=None, help="output directory (default: <case>_results)")
    ap.add_argument("--no-sensitivity", action="store_true", help="skip the sensitivity study")
    ap.add_argument("--transient", nargs=2, type=float, metavar=("T_END", "DT"),
                    help="also run a transient from the air temperature (seconds)")
    ap.add_argument("--compare", metavar="CSV", help="CFD/test surface temperatures (x,y,z,T) to compare with")
    ap.add_argument("--compare-units", default="K", choices=["K", "C"], help="temperature units of --compare file")
    ap.add_argument("--quiet", action="store_true")
    ap.epilog = "Interactive 3D GUI: thermcircuit gui [case.yaml]"
    a = ap.parse_args(args)
    t0 = time.perf_counter()
    case = Case.from_yaml(a.case)
    out = a.out or os.path.splitext(a.case)[0] + "_results"
    m = ThermalModel(case, verbose=not a.quiet)
    m.run()
    if not a.no_sensitivity:
        ts = time.perf_counter()
        m.sensitivity()
        m.timing["sensitivity study"] = time.perf_counter() - ts
    tr = None
    if a.transient:
        ts = time.perf_counter()
        tr = m.solve_transient(m.net, a.transient[0], a.transient[1], T0=case.air_temperature,
                               save_every=max(1, int(round(a.transient[0] / a.transient[1] / 200))))
        m.timing["transient"] = time.perf_counter() - ts
    if a.compare:
        from .compare import compare
        compare(m, a.compare, a.compare_units)
    m.timing["total"] = time.perf_counter() - t0
    write_outputs(m, out, tr)
    c = m.log.counts()
    print(f"\nT max {m.T.max():.2f} K ({m.T.max() - 273.15:.2f} C) | {m.net.n} nodes | "
          f"{m.timing['total']:.1f} s | checks: " + ", ".join(f"{k} {v}" for k, v in c.items() if v))
    print(f"results in {out}/ (report.md)")
    return m


if __name__ == "__main__":
    main()
