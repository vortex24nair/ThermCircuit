"""Validation against analytic solutions.  Run:  pytest -q tests/"""
import numpy as np
import pytest
import trimesh

from thermcircuit import Case, ThermalModel
from thermcircuit.convection import (nu_churchill_bernstein, nu_flat_plate, nu_hcyl_cc,
                                  nu_vertical_cc)
from thermcircuit.properties import SIGMA


def run(d, iters=None, verbose=False):
    m = ThermalModel(Case.from_dict(d), verbose=verbose)
    m.run(max_iterations=iters)
    return m


def status(m, check_substring):
    return [c.status for c in m.log.items if check_substring in c.check]


# ----------------------------------------------------------------- conduction
def test_shell_plate_1d_conduction():
    """Thin plate, one end fixed, other end heated, insulated: dT = Q L / (k A)."""
    plate = trimesh.creation.box((0.2, 0.05, 0.002))
    m = run({"bodies": [{"name": "p", "mesh": plate, "material": "aluminium_6061", "emissivity": 0.0}],
             "environment": {"convection": False, "air_temperature": 300},
             "fixed_temperatures": [{"region": {"min": [-1, -1, -1], "max": [-0.0995, 1, 1]}, "temperature": 300}],
             "loads": [{"region": {"min": [0.0995, -1, -1], "max": [1, 1, 1]}, "power": 5.0}],
             "discretisation": {"facet_size": 0.005, "initial_node_size": 0.05}})
    exact = 5.0 * 0.2 / (167 * 0.05 * 0.002)
    assert m.methods == ["shell"]
    assert abs((m.T.max() - 300) - exact) / exact < 0.01
    assert m.last_balance["rel"] < 1e-9


def test_open_surface_is_extruded_to_shell():
    """An open sheet with a given thickness behaves like the closed plate."""
    sheet = trimesh.Trimesh([[-0.1, -0.025, 0], [0.1, -0.025, 0], [0.1, 0.025, 0], [-0.1, 0.025, 0]],
                            [[0, 1, 2], [0, 2, 3]])
    m = run({"bodies": [{"name": "s", "mesh": sheet, "thickness": 0.002, "emissivity": 0.0}],
             "environment": {"convection": False, "air_temperature": 300},
             "fixed_temperatures": [{"region": {"min": [-1, -1, -1], "max": [-0.0995, 1, 1]}, "temperature": 300}],
             "loads": [{"region": {"min": [0.0995, -1, -1], "max": [1, 1, 1]}, "power": 5.0}],
             "discretisation": {"facet_size": 0.005, "initial_node_size": 0.05}})
    exact = 5.0 * 0.2 / (167 * 0.05 * 0.002)
    assert m.scene.bodies[0].extruded
    assert abs((m.T.max() - 300) - exact) / exact < 0.02


@pytest.mark.parametrize("method", ["bem", "tet"])
def test_solid_cube_conduction(method):
    """Cube, heat in through one face, other face fixed, sides insulated."""
    L, k, Q = 0.05, 10.0, 2.0
    cube = trimesh.creation.box((L, L, L))
    m = run({"bodies": [{"name": "c", "mesh": cube, "material": {"k": k, "rho": 1000, "cp": 1000},
                         "emissivity": 0.0, "method": method}],
             "environment": {"convection": False, "air_temperature": 300},
             "fixed_temperatures": [{"region": {"min": [-1, -1, -1], "max": [1, 1, -L / 2 + 1e-4]}, "temperature": 300}],
             "loads": [{"region": {"min": [-1, -1, L / 2 - 1e-4], "max": [1, 1, 1]}, "power": Q}],
             "discretisation": {"facet_size": L / 8, "initial_node_size": L / 2, "max_iterations": 4}})
    exact = Q * L / (k * L * L)
    hot = m.T.max() - 300
    fine = m.Tfine.max() - 300
    assert abs(fine - exact) / exact < 0.03, (fine, exact)
    assert abs(hot - exact) / exact < 0.05, (hot, exact)


def test_contact_conductance_between_lumped_blocks():
    """Two blocks in contact: dT across the joint = Q / (h_c A)."""
    a = trimesh.creation.box((0.02, 0.02, 0.02))
    b = trimesh.creation.box((0.02, 0.02, 0.02))
    b.apply_translation([0, 0, 0.02])
    hc = 500.0
    m = run({"bodies": [{"name": "a", "mesh": a, "material": "copper", "emissivity": 0.0, "method": "lump"},
                        {"name": "b", "mesh": b, "material": "copper", "emissivity": 0.0, "method": "lump"}],
             "contacts": [{"bodies": ["a", "b"], "conductance": hc}],
             "environment": {"convection": False, "air_temperature": 300},
             "fixed_temperatures": [{"body": "a", "temperature": 300}],
             "loads": [{"body": "b", "power": 1.0}],
             "discretisation": {"facet_size": 0.004}})
    exact = 1.0 / (hc * 0.02 * 0.02)
    assert abs((m.T.max() - 300) - exact) / exact < 0.01
    assert "USER" in [c.status for c in m.log.items if c.category == "contact"]


# ----------------------------------------------------------------- radiation
def test_view_factor_parallel_squares():
    from thermcircuit.clustering import Partition
    from thermcircuit.geometry import Scene
    from thermcircuit.radiation import node_view_factors, trace_facets
    a = trimesh.creation.box((1, 1, 0.01)); a.apply_translation([0, 0, -0.005])
    b = trimesh.creation.box((1, 1, 0.01)); b.apply_translation([0, 0, 1.005])
    s = Scene(Case.from_dict({"bodies": [{"name": "a", "mesh": a}, {"name": "b", "mesh": b}]}))
    s.build_patches()
    p = Partition(s)
    p.set_nodes([q.faces for q in s.patches])
    rad = trace_facets(s, 2_000_000, seed=1)
    F, Fa, sF, _, _ = node_view_factors(s, p, rad)
    ia = [q.pid for q in s.patches if q.body == 0 and q.normal[2] > 0.9][0]
    ib = [q.pid for q in s.patches if q.body == 1 and q.normal[2] < -0.9][0]
    exact = 0.19982  # Hottel, aligned unit squares at unit spacing
    assert abs(F[ia, ib] - exact) < 4 * sF[ia, ib] + 1e-3


def test_radiating_block_in_vacuum():
    """Convex lumped block radiating to a cold environment:
    Q = eps sigma A (T^4 - Te^4)."""
    blk = trimesh.creation.box((0.05, 0.05, 0.05))
    eps, Q, Te = 0.6, 20.0, 250.0
    m = run({"bodies": [{"name": "b", "mesh": blk, "material": "copper", "emissivity": eps, "method": "lump"}],
             "environment": {"convection": False, "air_temperature": Te},
             "loads": [{"body": "b", "power": Q}],
             "radiation": {"rays": 200000}})
    A = 6 * 0.05 ** 2
    exact = (Te ** 4 + Q / (eps * SIGMA * A)) ** 0.25
    assert abs(m.T[0] - exact) < 0.01


# ----------------------------------------------------------------- transient
def test_lumped_transient_exponential():
    """Copper cube with fixed h: T(t) = Tinf + (T0 - Tinf) exp(-t/tau)."""
    blk = trimesh.creation.box((0.02, 0.02, 0.02))
    h = 20.0
    c = Case.from_dict({"bodies": [{"name": "b", "mesh": blk, "material": "copper", "emissivity": 0.0,
                                    "method": "lump"}],
                        "environment": {"air_temperature": 300},
                        "convection_overrides": [{"body": "b", "h": h}],
                        "radiation": {"rays": 100000}})
    m = ThermalModel(c, verbose=False)
    m.run()
    t, H = m.solve_transient(m.net, 600.0, 0.5, T0=400.0)
    mat = m.scene.bodies[0].material
    tau = mat.rho * mat.cp * 0.02 ** 3 / (h * 6 * 0.02 ** 2)
    exact = 300 + 100 * np.exp(-t / tau)
    assert np.abs(H[:, 0] - exact).max() < 0.6   # backward Euler, dt/tau ~ 2e-3


# ----------------------------------------------------------------- convection
def test_correlation_values():
    assert abs(nu_vertical_cc(0.0, 0.71) - 0.825 ** 2) < 1e-12
    assert abs(nu_vertical_cc(1e9, 0.71) - 122.8) < 0.5
    assert abs(nu_flat_plate(1e5, 0.7) - 0.664 * 1e5 ** 0.5 * 0.7 ** (1 / 3)) < 1e-9
    assert abs(nu_hcyl_cc(0.0, 0.7) - 0.36) < 1e-9
    assert nu_churchill_bernstein(1e4, 0.7) > 40


def test_vertical_plate_natural_convection_h():
    """Isolated vertical plate: model h equals the Churchill-Chu value."""
    plate = trimesh.creation.box((0.2, 0.004, 0.2))
    m = run({"bodies": [{"name": "p", "mesh": plate, "emissivity": 0.0}],
             "environment": {"air_temperature": 300, "gravity": [0, 0, -9.81]},
             "fixed_temperatures": [{"body": "p", "temperature": 340}],
             "discretisation": {"facet_size": 0.02}}, iters=0)
    side = [p for p in m.scene.patches if abs(p.normal[1]) > 0.99][0]
    h_model = m.hf[side.faces[0]]
    from thermcircuit.properties import Fluid
    pr = Fluid("air").props(320.0)
    Ra = 9.81 * pr.beta * 40 * 0.2 ** 3 / (pr.nu * pr.alpha)
    h_exact = nu_vertical_cc(Ra, pr.Pr) * pr.k / 0.2
    assert abs(h_model - h_exact) / h_exact < 1e-6
    assert "PASS" in status(m, "boundary-layer interference")


def test_close_horizontal_plates_fail_boundary_layer_check():
    """Two horizontal plates 3 mm apart: isolated-plate correlations must be rejected."""
    a = trimesh.creation.box((0.2, 0.2, 0.002))
    b = trimesh.creation.box((0.2, 0.2, 0.002)); b.apply_translation([0, 0, 0.005])
    m = run({"bodies": [{"name": "a", "mesh": a, "emissivity": 0.5}, {"name": "b", "mesh": b, "emissivity": 0.5}],
             "environment": {"air_temperature": 300},
             "loads": [{"body": "a", "power": 5.0}],
             "discretisation": {"facet_size": 0.02}}, iters=0)
    fails = [c for c in m.log.items if c.check.startswith("boundary-layer interference") and c.status == "FAIL"]
    assert len(fails) >= 2


def test_forced_flow_windward_face_fails():
    blk = trimesh.creation.box((0.05, 0.05, 0.05))
    m = run({"bodies": [{"name": "b", "mesh": blk, "emissivity": 0.0, "method": "lump"}],
             "environment": {"air_temperature": 300, "flow_velocity": [3, 0, 0]},
             "loads": [{"body": "b", "power": 5.0}],
             "discretisation": {"facet_size": 0.01}})
    orient = [c for c in m.log.items if c.check == "surface orientation to flow"]
    assert any(c.status == "FAIL" for c in orient)
    assert any(c.check == "leading edge" and c.status == "WARN" for c in m.log.items)
    sens = m.sensitivity()
    assert any("FAIL" in r["case"] for r in sens)


# ----------------------------------------------------------------- workflow
def test_folded_open_sheet_contact_detected():
    """Mitred extrusion of a folded open surface keeps the floor skin flat, so a
    block resting on it is detected as in contact."""
    V = np.array([[-0.1, -0.075, 0], [0.1, -0.075, 0], [0.1, 0.075, 0], [-0.1, 0.075, 0],
                  [-0.1, -0.075, 0.05], [0.1, -0.075, 0.05]])
    tray = trimesh.Trimesh(V, [[0, 1, 2], [0, 2, 3], [0, 4, 5], [0, 5, 1]])
    blk = trimesh.creation.box((0.04, 0.04, 0.01)); blk.apply_translation([0, 0, 0.00075 + 0.005])
    c = Case.from_dict({"bodies": [{"name": "tray", "mesh": tray, "thickness": 0.0015},
                                   {"name": "m", "mesh": blk}],
                        "discretisation": {"facet_size": 0.005}})
    m = ThermalModel(c, verbose=False)
    area = 0.5 * m.scene.contact_area.sum()
    assert abs(area - 0.04 * 0.04) / 0.0016 < 0.05


def test_compare_against_own_fine_model(tmp_path):
    """Feeding the facet-level solution back as 'CFD' gives ~zero difference."""
    plate = trimesh.creation.box((0.2, 0.05, 0.002))
    m = run({"bodies": [{"name": "p", "mesh": plate, "material": "aluminium_6061", "emissivity": 0.0}],
             "environment": {"convection": False, "air_temperature": 300},
             "fixed_temperatures": [{"region": {"min": [-1, -1, -1], "max": [-0.0995, 1, 1]}, "temperature": 300}],
             "loads": [{"region": {"min": [0.0995, -1, -1], "max": [1, 1, 1]}, "power": 5.0}],
             "discretisation": {"facet_size": 0.005, "initial_node_size": 0.05}})
    f = tmp_path / "cfd.csv"
    c = m.scene.centroids
    np.savetxt(f, np.column_stack([c, m.Tfine]), delimiter=",", header="x,y,z,T", comments="")
    from thermcircuit.compare import compare
    res = compare(m, str(f))
    assert res["groups"]["all"]["rms_dT"] < 0.6


def test_surface_pick_selects_whole_patch_and_survives_refinement():
    """A picked point + normal selects the smooth patch it lies on, at any facet size."""
    from thermcircuit.case import Region
    from thermcircuit.geometry import Scene
    blk = trimesh.creation.box((0.1, 0.1, 0.1))
    for fs in (0.05, 0.01):
        s = Scene(Case.from_dict({"bodies": [{"name": "b", "mesh": blk}], "discretisation": {"facet_size": fs}}))
        s.build_patches()
        r = Region.parse({"surfaces": [[0.01, -0.02, 0.05, 0, 0, 1]]})
        m = r.select(s)
        assert abs(s.areas[m].sum() - 0.01) < 1e-9
        assert np.all(s.normals[m][:, 2] > 0.99)


def test_emissivity_override_on_one_face():
    """Lumped cube radiating to cold space, one face eps 0.9, others 0.1."""
    blk = trimesh.creation.box((0.05, 0.05, 0.05))
    m = run({"bodies": [{"name": "b", "mesh": blk, "material": "copper", "emissivity": 0.1, "method": "lump"}],
             "environment": {"convection": False, "air_temperature": 250},
             "emissivity_overrides": [{"surfaces": [[0, 0, 0.025, 0, 0, 1]], "emissivity": 0.9}],
             "loads": [{"body": "b", "power": 10.0}], "radiation": {"rays": 200000}})
    eA = (5 * 0.1 + 0.9) * 0.05 ** 2
    exact = (250 ** 4 + 10 / (SIGMA * eA)) ** 0.25
    assert abs(m.T[0] - exact) < 0.05


def test_gui_server_save_and_reload(tmp_path):
    """GUI back end: picked selections round-trip through the saved YAML."""
    import yaml
    from thermcircuit.gui.server import State, selection_payload, clean_case
    blk = trimesh.creation.box((50.0, 50.0, 10.0))
    blk.export(tmp_path / "blk.stl")
    st = State(str(tmp_path))
    st.case["bodies"] = [{"name": "b", "mesh": "blk.stl", "material": "copper", "method": "lump", "emissivity": 0.0}]
    st.case["discretisation"] = {"facet_size": 10.0}
    st.case["loads"] = [{"power": 5.0, "surfaces": [[0, 0, 5.0, 0, 0, 1]]}]
    st.case["convection_overrides"] = [{"h": 10.0, "body": "b"}]
    st.build_scene()
    sel = selection_payload(st)
    assert sel["loads"][0]["count"] > 0 and abs(sel["loads"][0]["area"] - 0.0025) < 1e-9
    with open(tmp_path / "case.yaml", "w") as f:
        yaml.safe_dump(clean_case(st.case), f)
    c = Case.from_yaml(str(tmp_path / "case.yaml"))
    m = ThermalModel(c, verbose=False)
    T = m.run()
    A = 2 * (0.05 * 0.05) + 4 * (0.05 * 0.01)
    assert abs((T[0] - 293.15) - 5.0 / (10.0 * A)) < 1e-6


def test_user_lumped_region_is_one_unchecked_node():
    """A picked lumped region becomes one node, is never split, and is reported USER."""
    plate = trimesh.creation.box((0.2, 0.05, 0.002))
    m = run({"bodies": [{"name": "p", "mesh": plate, "emissivity": 0.0}],
             "environment": {"convection": False, "air_temperature": 300},
             "fixed_temperatures": [{"region": {"min": [-1, -1, -1], "max": [-0.0995, 1, 1]}, "temperature": 300}],
             "loads": [{"region": {"min": [0.0995, -1, -1], "max": [1, 1, 1]}, "power": 5.0}],
             "lumped_regions": [{"name": "hot_half", "region": {"min": [0.0, -1, -1], "max": [0.0995, 1, 1]}}],
             "checks": {"biot_shell": 0.2},
             "discretisation": {"facet_size": 0.005, "initial_node_size": 0.05}})
    ul = m.stats["user_lumped"]
    assert ul.sum() == 1
    g = m.part.nodes[int(np.where(ul)[0][0])]
    assert m.scene.centroids[g][:, 0].min() >= -0.003 and len(g) > 100
    assert any(c.status == "USER" and "lumped region hot_half" in c.scope for c in m.log.items)
    assert any(c.check == "assumption-check limits changed" for c in m.log.items)
    # lumping the hot half removes its conduction resistance: dT ~ Q (L/2) / (kA)
    exact_half = 5.0 * 0.1 / (167 * 0.05 * 0.002)
    assert abs((m.T.max() - 300) - exact_half) / exact_half < 0.08


def test_assume_lumped_body_skips_biot_check():
    blk = trimesh.creation.box((0.1, 0.1, 0.1))
    m = run({"bodies": [{"name": "b", "mesh": blk, "material": "abs", "emissivity": 0.0, "assume_lumped": True}],
             "environment": {"air_temperature": 300}, "convection_overrides": [{"body": "b", "h": 50}],
             "loads": [{"body": "b", "power": 5.0}], "discretisation": {"facet_size": 0.02}})
    c = [c for c in m.log.items if c.check.startswith("lumped body")][0]
    assert c.status == "USER" and c.value > 0.1 and m.methods == ["lump"]


def test_profile_and_circuit_outputs(tmp_path):
    """Profiles, circuits and netlists are produced and consistent with the solution."""
    from thermcircuit.circuit import reduce
    from thermcircuit.report import write_outputs
    a = trimesh.creation.box((0.02,) * 3)
    b = trimesh.creation.box((0.02,) * 3); b.apply_translation([0, 0, 0.02])
    m = run({"bodies": [{"name": "a", "mesh": a, "material": "copper", "emissivity": 0.5, "method": "lump"},
                        {"name": "b", "mesh": b, "material": "copper", "emissivity": 0.5, "method": "lump"}],
             "contacts": [{"bodies": ["a", "b"], "conductance": 500}],
             "environment": {"air_temperature": 300},
             "loads": [{"body": "b", "power": 1.0}],
             "outputs": {"profiles": [{"name": "up", "start": [0.0101, 0, -0.01], "end": [0.0101, 0, 0.03]}],
                         "circuits": ["body", "node"], "circuit_capacitors": True},
             "discretisation": {"facet_size": 0.004}})
    write_outputs(m, str(tmp_path))
    for f in ("profile_up.png", "profile_up.csv", "circuit_body.png", "circuit_body.svg", "circuit_body.cir",
              "circuit_node.png"):
        assert (tmp_path / f).exists(), f
    assert not m.figure_errors
    D = reduce(m, "body")
    # heat balance of every group in the equivalent circuit
    for g in range(2):
        out = D["Qconv"][g] + D["Qenv"][g] + sum(q if a2 == g else -q for (a2, b2, k), q in D["edges"].items()
                                                 if g in (a2, b2))
        assert abs(out - D["Qload"][g]) < 1e-6
    net = (tmp_path / "circuit_body.cir").read_text()
    assert "I1 0 N1 1" in net and ".end" in net


def test_check_limits_change_status():
    """Tightening a limit turns a PASS into a non-PASS (Biot limit on a lumped body)."""
    blk = trimesh.creation.box((0.05, 0.05, 0.05))
    base = {"bodies": [{"name": "b", "mesh": blk, "material": "steel_carbon", "emissivity": 0.0, "method": "lump"}],
            "environment": {"air_temperature": 300}, "convection_overrides": [{"body": "b", "h": 20}],
            "loads": [{"body": "b", "power": 5.0}], "discretisation": {"facet_size": 0.01}}
    m1 = run(base)
    bi = [c for c in m1.log.items if c.check.startswith("lumped body")][0]
    assert bi.status == "PASS"
    m2 = run({**base, "checks": {"biot_lumped": bi.value / 2}})
    assert [c for c in m2.log.items if c.check.startswith("lumped body")][0].status == "FAIL"


def test_netlist_reproduces_solution_patch_level(tmp_path):
    """Solving the written netlist (R, I and V sources) recovers every group
    temperature, including paths written as fixed heat flows."""
    from thermcircuit.circuit import reduce, _netlist
    import re
    blk = trimesh.creation.box((0.1, 0.06, 0.03))
    m = run({"bodies": [{"name": "b", "mesh": blk, "material": "steel_carbon", "emissivity": 0.8, "method": "tet"}],
             "environment": {"air_temperature": 300},
             "loads": [{"region": {"min": [-1, -1, 0.0149], "max": [-0.02, 1, 1]}, "power": 10.0}],
             "discretisation": {"facet_size": 0.01, "initial_node_size": 0.03}})
    D = reduce(m, "patch")
    f = tmp_path / "c.cir"
    _netlist(D, str(f), "patch")
    names = {}
    def idx(n):
        if n not in names:
            names[n] = len(names)
        return names[n]
    Rs, Is, Vs = [], [], {}
    for line in f.read_text().splitlines():
        line = line.split(";")[0].strip()
        if not line or line.startswith("*") or line.startswith("."):
            continue
        t = line.split()
        if t[0].startswith("R"):
            Rs.append((t[1], t[2], float(t[3])))
        elif t[0].startswith("I"):
            Is.append((t[1], t[2], float(t[3])))
        elif t[0].startswith("V"):
            Vs[t[1]] = float(t[3])
    nodes = sorted({x for r in Rs for x in r[:2]} | {x for i in Is for x in i[:2]} - {"0"})
    unk = [n for n in nodes if n not in Vs and n != "0"]
    ui = {n: k for k, n in enumerate(unk)}
    A = np.zeros((len(unk), len(unk))); rhs = np.zeros(len(unk))
    for a, b, R in Rs:
        for p_, q_ in ((a, b), (b, a)):
            if p_ in ui:
                A[ui[p_], ui[p_]] += 1 / R
                if q_ in ui: A[ui[p_], ui[q_]] -= 1 / R
                else: rhs[ui[p_]] += Vs.get(q_, 0.0) / R
    for a, b, I in Is:          # current I flows out of node a, into node b
        if a in ui: rhs[ui[a]] -= I
        if b in ui: rhs[ui[b]] += I
    T = np.linalg.solve(A, rhs)
    n_if = sum(1 for a, b, _ in Is if a != "0")
    assert n_if > 0          # the case really contains fixed-flow paths
    for g in range(len(D["names"])):
        assert abs(T[ui[f"N{g}"]] - D["T"][g]) < 1e-3
    assert len(D["edges"]) > 3
