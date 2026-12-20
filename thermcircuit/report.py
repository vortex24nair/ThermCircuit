"""Result files: Markdown report, check log, node/conductor tables, VTK."""
from __future__ import annotations

import csv
import json
import os

import numpy as np

from .checks import ORDER


def _fmt(v, p=4):
    if v is None:
        return ""
    if isinstance(v, (float, np.floating)):
        if v == 0:
            return "0"
        if abs(v) >= 1e5 or abs(v) < 1e-3:
            return f"{v:.{p - 1}e}"
        return f"{v:.{p}g}"
    return str(v)


def write_vtk(model, path):
    s = model.scene
    V = s.mesh.vertices
    F = s.mesh.faces
    fn = model.part.face_node
    data = {
        "T_node_K": model.T[fn],
        "T_facet_fine_K": model.Tfine,
        "node_id": fn.astype(float),
        "patch_id": s.face_patch.astype(float),
        "h_W_m2K": model.hf,
        "body_id": s.face_body.astype(float),
        "contact": s.hidden.astype(float),
    }
    with open(path, "w") as f:
        f.write("# vtk DataFile Version 3.0\nthermcircuit result\nASCII\nDATASET POLYDATA\n")
        f.write(f"POINTS {len(V)} double\n")
        np.savetxt(f, V, fmt="%.9g")
        f.write(f"POLYGONS {len(F)} {4 * len(F)}\n")
        np.savetxt(f, np.column_stack([np.full(len(F), 3), F]), fmt="%d")
        f.write(f"CELL_DATA {len(F)}\n")
        for k, v in data.items():
            f.write(f"SCALARS {k} double 1\nLOOKUP_TABLE default\n")
            np.savetxt(f, np.asarray(v, float), fmt="%.7g")


def make_figures(model, outdir, transient=None):
    """Profiles, transient graph and circuit diagrams requested in the case."""
    from . import circuit, plots
    figs, errors = [], []
    for prof in model.case.profiles:
        try:
            figs.append(plots.plot_profile(model, prof, outdir))
        except Exception as e:
            errors.append(f"profile {prof.get('name')}: {e}")
    if transient is not None:
        try:
            figs.append(plots.plot_transient(model, transient[0], transient[1], outdir))
        except Exception as e:
            errors.append(f"transient graph: {e}")
    for level in model.case.circuits:
        try:
            figs.append(circuit.draw(model, level, outdir, capacitors=model.case.circuit_capacitors))
        except Exception as e:
            errors.append(f"circuit {level}: {e}")
    model.figures, model.figure_errors = figs, errors
    return figs, errors


def write_outputs(model, outdir, transient=None):
    os.makedirs(outdir, exist_ok=True)
    make_figures(model, outdir, transient)
    s, net, T = model.scene, model.net, model.T
    part = model.part
    nb = part.node_body()
    # ---------------- nodes.csv
    Gc = model.Gc
    with open(os.path.join(outdir, "nodes.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["node", "body", "method", "T_K", "T_C", "T_fine_mean_K", "spread_K", "area_exposed_m2",
                    "capacity_J_K", "load_W", "fixed", "G_conv_W_K", "x_m", "y_m", "z_m", "n_facets"])
        for i in range(net.n):
            b = s.bodies[nb[i]]
            w.writerow([i, b.name, model.methods[nb[i]], f"{T[i]:.4f}", f"{T[i] - 273.15:.4f}",
                        f"{model.stats['fine_mean'][i]:.4f}", f"{model.stats['spread'][i]:.4f}",
                        f"{net.area[i]:.6g}", f"{net.C[i]:.6g}", f"{net.Q[i]:.6g}", int(net.fixed[i]),
                        f"{Gc[i]:.6g}", *[f"{x:.6g}" for x in net.centroid[i]], len(part.nodes[i])])
    # ---------------- conductors.csv (linear + radiative + to environment)
    with open(os.path.join(outdir, "conductors.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["i", "j", "type", "G_W_K_or_R_W_K4", "heat_i_to_j_W"])
        for i, j, g, k in zip(net.I, net.J, net.G, net.kind):
            w.writerow([i, j, k, f"{g:.6g}", f"{g * (T[i] - T[j]):.6g}"])
        iu, ju = np.nonzero(np.triu(net.R, 1) > 0)
        for i, j in zip(iu, ju):
            r = net.R[i, j]
            w.writerow([i, j, "radiation", f"{r:.6g}", f"{r * (T[i] ** 4 - T[j] ** 4):.6g}"])
        for i in range(net.n):
            if net.Ramb[i] > 0:
                w.writerow([i, "env_rad", "radiation", f"{net.Ramb[i]:.6g}",
                            f"{net.Ramb[i] * (T[i] ** 4 - model.T_rad ** 4):.6g}"])
            if Gc[i] > 0:
                w.writerow([i, "air", "convection", f"{Gc[i]:.6g}", f"{Gc[i] * (T[i] - model.T_air):.6g}"])
    # ---------------- network.json (for use in another solver)
    net_json = dict(
        units="SI", T_air=model.T_air, T_rad_env=model.T_rad,
        nodes=[dict(id=i, body=s.bodies[nb[i]].name, C=float(net.C[i]), Q=float(net.Q[i]),
                    fixed=bool(net.fixed[i]), T_fixed=float(net.Tfix[i]) if net.fixed[i] else None,
                    G_conv=float(Gc[i]), R_env=float(net.Ramb[i]), T=float(T[i])) for i in range(net.n)],
        linear=[dict(i=int(i), j=int(j), G=float(g), type=str(k)) for i, j, g, k in zip(net.I, net.J, net.G, net.kind)],
        radiative=[dict(i=int(i), j=int(j), R=float(net.R[i, j])) for i, j in zip(*np.nonzero(np.triu(net.R, 1) > 0))],
    )
    with open(os.path.join(outdir, "network.json"), "w") as f:
        json.dump(net_json, f)
    model.log.to_json(os.path.join(outdir, "checks.json"))
    write_vtk(model, os.path.join(outdir, "result.vtk"))
    if transient is not None:
        t, H = transient
        with open(os.path.join(outdir, "transient.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time_s", "T_max_K", "T_mean_K"] + [f"node_{i}" for i in range(net.n)])
            for k in range(len(t)):
                w.writerow([f"{t[k]:.6g}", f"{H[k].max():.5f}", f"{np.average(H[k], weights=np.maximum(net.C, 1e-30)):.5f}"]
                           + [f"{x:.4f}" for x in H[k]])
    if getattr(model, "comparison", None):
        from .compare import write_comparison
        write_comparison(model.comparison, os.path.join(outdir, "comparison.csv"))
    _markdown(model, os.path.join(outdir, "report.md"), transient)


def _markdown(model, path, transient):
    s, net, T, log = model.scene, model.net, model.T, model.log
    nb = model.part.node_body()
    b = model.last_balance
    L = []
    L.append("# thermcircuit report\n")
    cnt = log.counts()
    worst = log.worst()
    L.append(f"**Overall validity: {worst}** — " + ", ".join(f"{k}: {v}" for k, v in cnt.items()) + "\n")
    L.append("| quantity | value |\n|---|---|")
    L.append(f"| max temperature | {T.max():.2f} K ({T.max() - 273.15:.2f} °C), node {int(np.argmax(T))} "
             f"({s.bodies[nb[int(np.argmax(T))]].name}) |")
    L.append(f"| max facet temperature (fine model) | {model.Tfine.max():.2f} K ({model.Tfine.max() - 273.15:.2f} °C) |")
    L.append(f"| min temperature | {T.min():.2f} K |")
    L.append(f"| air / radiation environment | {model.T_air:.2f} K / {model.T_rad:.2f} K |")
    L.append(f"| heat load | {b['load']:.4g} W |")
    L.append(f"| to air (convection) | {b['convection']:.4g} W |")
    L.append(f"| to environment (radiation) | {b['radiation_to_env']:.4g} W |")
    L.append(f"| into fixed-temperature nodes | {-b['from_fixed']:.4g} W |")
    L.append(f"| energy balance error | {b['rel']:.1e} |")
    L.append(f"| nodes / linear conductors / radiative pairs | {net.n} / {len(net.G)} / "
             f"{int((np.triu(net.R, 1) > 0).sum())} |")
    L.append(f"| facets / rays traced | {s.nf} / {model.rad['total']:,} |")
    L.append("")
    L.append("## Bodies\n")
    L.append("| body | method | material | k W/mK | emissivity | T range K |\n|---|---|---|---|---|---|")
    for bi, body in enumerate(s.bodies):
        m = nb == bi
        L.append(f"| {body.name} | {model.methods[bi]} | {body.material.name} | {body.material.k:g} | "
                 f"{body.emissivity:g}{'' if body.emissivity_user else ' (assumed)'} | "
                 f"{T[m].min():.2f} – {T[m].max():.2f} |")
    L.append("\n## Run time\n")
    L.append("| step | seconds |\n|---|---|")
    for k, v in model.timing.items():
        L.append(f"| {k} | {v:.2f} |")
    for h in model.history:
        L.append(f"| refinement iter {h['iteration']} ({h['nodes']} nodes): assemble / solve / fine check | "
                 f"{h['t_assemble']:.2f} / {h['t_solve']:.3f} / {h['t_fine']:.2f} |")
    L.append("\n## Refinement history\n")
    L.append("| iter | nodes | T max K | max node spread K | max coarse-fine mismatch K | tolerance K |\n|---|---|---|---|---|---|")
    for h in model.history:
        L.append(f"| {h['iteration']} | {h['nodes']} | {h['Tmax']:.2f} | {h['max_spread']:.2f} | "
                 f"{h['max_mismatch']:.2f} | {h['tol']:.2f} |")
    if getattr(model, "sens", None):
        L.append("\n## Sensitivity to unverified inputs\n")
        L.append("Each line re-solves the network with one group of inputs changed.\n")
        L.append("| change | max abs dT over nodes K | dT at hottest node K |\n|---|---|---|")
        for r in model.sens:
            L.append(f"| {r['case']} | {r['max_abs_dT']:.2f} | {r['dT_at_hottest']:+.2f} |")
    if transient is not None:
        t, H = transient
        L.append("\n## Transient\n")
        L.append(f"Simulated {t[-1]:.4g} s in {len(t) - 1} saved steps; final T max {H[-1].max():.2f} K. "
                 f"See transient.csv.\n")
    cmp = getattr(model, "comparison", None)
    if cmp:
        L.append("\n## Comparison with CFD / test data\n")
        L.append(f"{cmp['matched']} of {cmp['points']} points matched to the surface; "
                 f"{cmp['nodes_compared']} nodes compared. dT = network - CFD, area-weighted.\n")
        L.append("| nodes | count | mean dT K | RMS dT K | max abs dT K |\n|---|---|---|---|---|")
        for k, g in cmp["groups"].items():
            L.append(f"| {k} | {g['nodes']} | {g['mean_dT']:+.2f} | {g['rms_dT']:.2f} | {g['max_abs_dT']:.2f} |")
        L.append("\nOnly the 'checks passed' row is an independent test of the CFD: there every assumption of "
                 "the network was verified. Large differences on flagged nodes are expected. See comparison.csv.\n")
    # checks
    L.append("\n## Validity checks needing attention\n")
    bad = [c for c in log.sorted() if c.status in ("FAIL", "ASSUMED", "WARN")]
    if not bad:
        L.append("None: every automatic check passed.\n")
    else:
        L.append("| status | category | check | applies to | value | limit | note |\n|---|---|---|---|---|---|---|")
        for c in bad:
            L.append(f"| **{c.status}** | {c.category} | {c.check} | {c.scope} | {_fmt(c.value)} | "
                     f"{c.limit or ''} | {c.message} |")
    L.append("\n## Convection per patch\n")
    L.append("| patch | body | kind | area m² | correlation / source | h W/m²K | worst check |\n|---|---|---|---|---|---|---|")
    per = {}
    for c in log.items:
        if c.category == "convection" and c.scope.startswith("patch"):
            pid = int(c.scope.split()[1])
            per.setdefault(pid, []).append(c)
    for pid, cs in sorted(per.items()):
        p = s.patches[pid]
        corr = next((c for c in cs if c.check in ("correlation", "h override")), None)
        w = min((c.status for c in cs), key=lambda x: ORDER[x])
        h = corr.value if corr else 0
        L.append(f"| {pid} | {s.bodies[p.body].name} | {p.kind} | {p.area:.4g} | "
                 f"{corr.message.split(';')[0] if corr else ''} | {_fmt(h, 3)} | {w} |")
    L.append("\n## All checks\n")
    L.append("| status | category | check | applies to | value | limit |\n|---|---|---|---|---|---|")
    for c in log.sorted():
        if c.category == "convection" and c.scope.startswith("patch") and c.status == "PASS":
            continue
        L.append(f"| {c.status} | {c.category} | {c.check} | {c.scope} | {_fmt(c.value)} | {c.limit or ''} |")
    L.append("\n(Passing per-patch convection checks are listed in checks.json.)\n")
    figs = getattr(model, "figures", [])
    if figs or getattr(model, "figure_errors", []):
        L.append("\n## Figures\n")
        for f in figs:
            title = {"profile": f"Temperature and heat flux along '{f['name']}'",
                     "transient": "Transient", "circuit": f"Equivalent thermal circuit ({f['name']} level)"}[f["type"]]
            L.append(f"### {title}\n\n![{title}]({f['png']})\n")
            extra = [x for x in (f.get("csv"), f.get("svg"), f.get("cir")) if x]
            if extra:
                L.append("Files: " + ", ".join(f"`{x}`" for x in extra) + "\n")
        for e in getattr(model, "figure_errors", []):
            L.append(f"- could not make {e}")
    L.append("\n## Files\n")
    L.append("- `nodes.csv` node temperatures, capacities, loads\n- `conductors.csv` every conductor and the heat it "
             "carries\n- `network.json` the network, for use in another solver\n- `checks.json` every validity check\n"
             "- `result.vtk` facet mesh with node/fine temperatures, node ids, patches and h (ParaView)\n")
    with open(path, "w") as f:
        f.write("\n".join(L))
