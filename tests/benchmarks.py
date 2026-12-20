"""Print the validation benchmarks used in the README.  python tests/benchmarks.py"""
import time
import numpy as np
import trimesh
from thermcircuit import Case, ThermalModel
from thermcircuit.properties import SIGMA


def run(d):
    t = time.perf_counter()
    m = ThermalModel(Case.from_dict(d), verbose=False)
    m.run()
    return m, time.perf_counter() - t


rows = []
plate = trimesh.creation.box((0.2, 0.05, 0.002))
m, t = run({"bodies": [{"name": "p", "mesh": plate, "emissivity": 0.0}],
            "environment": {"convection": False, "air_temperature": 300},
            "fixed_temperatures": [{"region": {"min": [-1, -1, -1], "max": [-0.0995, 1, 1]}, "temperature": 300}],
            "loads": [{"region": {"min": [0.0995, -1, -1], "max": [1, 1, 1]}, "power": 5.0}],
            "discretisation": {"facet_size": 0.005, "initial_node_size": 0.05}})
ex = 5 * 0.2 / (167 * 0.05 * 0.002)
rows.append(("thin plate, 1-D conduction (shell)", ex, m.T.max() - 300, m.part.n, t))
L, k, Q = 0.05, 10.0, 2.0
for meth in ("bem", "tet"):
    m, t = run({"bodies": [{"name": "c", "mesh": trimesh.creation.box((L, L, L)),
                            "material": {"k": k, "rho": 1000, "cp": 1000}, "emissivity": 0.0, "method": meth}],
                "environment": {"convection": False, "air_temperature": 300},
                "fixed_temperatures": [{"region": {"min": [-1, -1, -1], "max": [1, 1, -L / 2 + 1e-4]}, "temperature": 300}],
                "loads": [{"region": {"min": [-1, -1, L / 2 - 1e-4], "max": [1, 1, 1]}, "power": Q}],
                "discretisation": {"facet_size": L / 8, "initial_node_size": L / 2}})
    rows.append((f"solid cube, 1-D conduction ({meth})", Q * L / (k * L * L), m.T.max() - 300, m.part.n, t))
a = trimesh.creation.box((0.02,) * 3); b = trimesh.creation.box((0.02,) * 3); b.apply_translation([0, 0, 0.02])
m, t = run({"bodies": [{"name": "a", "mesh": a, "material": "copper", "emissivity": 0.0, "method": "lump"},
                       {"name": "b", "mesh": b, "material": "copper", "emissivity": 0.0, "method": "lump"}],
            "contacts": [{"bodies": ["a", "b"], "conductance": 500}],
            "environment": {"convection": False, "air_temperature": 300},
            "fixed_temperatures": [{"body": "a", "temperature": 300}], "loads": [{"body": "b", "power": 1.0}],
            "discretisation": {"facet_size": 0.004}})
rows.append(("contact conductance between blocks", 1 / (500 * 4e-4), m.T.max() - 300, m.part.n, t))
m, t = run({"bodies": [{"name": "b", "mesh": trimesh.creation.box((0.05,) * 3), "material": "copper",
                        "emissivity": 0.6, "method": "lump"}],
            "environment": {"convection": False, "air_temperature": 250}, "loads": [{"body": "b", "power": 20.0}],
            "radiation": {"rays": 200000}})
ex = (250 ** 4 + 20 / (0.6 * SIGMA * 6 * 0.05 ** 2)) ** 0.25
rows.append(("radiating block in vacuum (T, K)", ex, m.T[0], m.part.n, t))
from thermcircuit.convection import nu_vertical_cc
from thermcircuit.properties import Fluid
m, t = run({"bodies": [{"name": "p", "mesh": trimesh.creation.box((0.2, 0.004, 0.2)), "emissivity": 0.0}],
            "environment": {"air_temperature": 300}, "fixed_temperatures": [{"body": "p", "temperature": 340}],
            "discretisation": {"facet_size": 0.02}})
side = [p for p in m.scene.patches if abs(p.normal[1]) > 0.99][0]
pr = Fluid("air").props(320.0)
Ra = 9.81 * pr.beta * 40 * 0.2 ** 3 / (pr.nu * pr.alpha)
rows.append(("vertical plate natural convection h (W/m2K)", nu_vertical_cc(Ra, pr.Pr) * pr.k / 0.2,
             m.hf[side.faces[0]], m.part.n, t))
print(f"| case | exact | thermcircuit | error | nodes | run time s |\n|---|---|---|---|---|---|")
for name, ex, got, n, t in rows:
    print(f"| {name} | {ex:.4g} | {got:.4g} | {100 * (got - ex) / ex:+.2f}% | {n} | {t:.1f} |")
