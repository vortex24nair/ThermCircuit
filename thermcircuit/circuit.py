"""Thermal-circuit diagrams (schemdraw) and SPICE-style netlists.

The solved network is reduced to groups (level "body", "patch" or "node").
Every element is an *equivalent* at the solved operating point:

    heat between groups a, b:   Q_ab = sum of conductor flows between their nodes
                                  (linear: G (T_i - T_j); radiation: R (T_i^4 - T_j^4))
    group temperature:          T_a = area-weighted mean of its node temperatures
    equivalent resistance:      R_ab = (T_a - T_b) / Q_ab   [K/W]

so the *complete* equivalent (the netlist) reproduces the solved temperatures
and heat flows exactly.  R is a secant value at that state (radiation included),
not a model that stays valid when loads change.  Because a group is not
isothermal, heat can flow between two groups against the difference of their
mean temperatures (R_ab would be negative); such a path is written as a fixed
heat-flow source instead of a resistor, which keeps the equivalent exact.  Convection goes to the AIR node (T_air), radiation to the
environment to the ENV node (T_env).  Heat loads are current sources;
fixed temperatures are voltage sources; optionally each group's heat capacity
is a capacitor to ground (for transient use).  Paths carrying less than
`min_fraction` of the largest flow, or that are not among a node's `per_node`
strongest paths, are left out of the drawing (and counted in the caption);
the netlist always contains every path.
"""
from __future__ import annotations

import os

import numpy as np

COLORS = {"conduction": "#24292f", "contact": "#8a5a00", "radiation": "#d4651a", "convection": "#1f6feb",
          "env": "#bf3989"}


def groups_for(model, level):
    s, part = model.scene, model.part
    nb = part.node_body()
    if level == "body":
        gid = nb.copy()
        names = [b.name for b in s.bodies]
    elif level == "patch":
        pid = np.array([s.face_patch[g[np.argmax(s.areas[g])]] for g in part.nodes])
        uniq = np.unique(pid)
        gid = np.searchsorted(uniq, pid)
        lump = {i for i, m in enumerate(model.methods) if m == "lump"}
        names = [s.bodies[s.patches[p].body].name if s.patches[p].body in lump
                 else f"{s.bodies[s.patches[p].body].name}/p{p}" for p in uniq]
    elif level == "node":
        gid = np.arange(part.n)
        names = [f"n{i}" for i in range(part.n)]
    else:
        raise ValueError(f"unknown circuit level '{level}' (body | patch | node)")
    return gid, names


def reduce(model, level):
    net, T = model.net, model.T
    gid, names = groups_for(model, level)
    ng = len(names)
    w = np.maximum(net.area, 1e-12)
    Tg = np.bincount(gid, weights=w * T, minlength=ng) / np.bincount(gid, weights=w, minlength=ng)
    cen = np.zeros((ng, 3))
    np.add.at(cen, gid, net.centroid * w[:, None])
    cen /= np.bincount(gid, weights=w, minlength=ng)[:, None]
    edges = {}

    def add(a, b, kind, q):
        if a == b:
            return
        if a > b:
            a, b, q = b, a, -q
        edges[(a, b, kind)] = edges.get((a, b, kind), 0.0) + q

    for i, j, g, k in zip(net.I, net.J, net.G, net.kind):
        kind = "contact" if k == "contact" else "conduction"
        add(gid[i], gid[j], kind, g * (T[i] - T[j]))
    T4 = T ** 4
    iu, ju = np.nonzero(np.triu(net.R, 1) > 0)
    for i, j in zip(iu, ju):
        add(gid[i], gid[j], "radiation", net.R[i, j] * (T4[i] - T4[j]))
    Qconv = np.bincount(gid, weights=model.Gc * (T - model.T_air), minlength=ng)
    Qenv = np.bincount(gid, weights=net.Ramb * (T4 - model.T_rad ** 4), minlength=ng)
    Qload = np.bincount(gid, weights=net.Q, minlength=ng)
    C = np.bincount(gid, weights=net.C, minlength=ng)
    fixed = np.bincount(gid, weights=net.fixed.astype(float), minlength=ng) > 0
    Tfix = np.array([net.Tfix[(gid == g) & net.fixed].mean() if fixed[g] else np.nan for g in range(ng)])
    return dict(names=names, T=Tg, cen=cen, edges=edges, Qconv=Qconv, Qenv=Qenv, Qload=Qload, C=C,
                fixed=fixed, Tfix=Tfix, T_air=model.T_air, T_env=model.T_rad)


def _layout(model, cen):
    """2-D positions: horizontal = main horizontal spread, vertical = height
    against gravity, then pushed apart so labels do not collide."""
    up = model.conv.up
    n = len(cen)
    if n == 1:
        return np.array([[0.0, 0.0]])
    c = cen - cen.mean(0)
    h = c - np.outer(c @ up, up)
    _, _, vt = np.linalg.svd(h, full_matrices=False)
    x = h @ vt[0]
    y = c @ up
    if np.ptp(y) < 1e-9 * max(np.ptp(x), 1e-30):
        y = h @ vt[1] if len(vt) > 1 else np.zeros(n)
    P = np.column_stack([x, y])
    span = max(np.ptp(P[:, 0]), np.ptp(P[:, 1]), 1e-30)
    P *= (4.5 * np.sqrt(n)) / span
    for _ in range(400):  # simple repulsion to a minimum spacing
        d = P[:, None, :] - P[None, :, :]
        r = np.linalg.norm(d, axis=2) + np.eye(n)
        push = np.clip(4.2 - r, 0, None) / r
        np.fill_diagonal(push, 0)
        step = (d * push[:, :, None]).sum(1) * 0.5
        if np.abs(step).max() < 1e-3:
            break
        P += step
    return P


def _keep_edges(D, min_fraction, per_node):
    """Readable subset of group-to-group paths: a path is drawn if it carries at
    least min_fraction of the largest flow and is among the `per_node`
    strongest paths of one of its ends.  (The netlist keeps every path.)"""
    items = [(k, abs(q)) for k, q in D["edges"].items()]
    if not items:
        return set()
    qmax = max(q for _, q in items)
    by = {}
    for (a, b, kind), q in items:
        by.setdefault(a, []).append(((a, b, kind), q))
        by.setdefault(b, []).append(((a, b, kind), q))
    keep = set()
    for g, lst in by.items():
        for k, q in sorted(lst, key=lambda x: -x[1])[:per_node]:
            if q >= min_fraction * qmax:
                keep.add(k)
    return keep


def draw(model, level, outdir, capacitors=False, min_fraction=0.01, celsius=True, per_node=3):
    import matplotlib
    matplotlib.use("Agg")
    import schemdraw
    import schemdraw.elements as elm
    schemdraw.use("matplotlib")
    if level == "node" and model.part.n > 60:
        raise ValueError(f"node-level circuit has {model.part.n} nodes; drawing is limited to 60 "
                         f"(use 'body' or 'patch', or the netlist)")
    D = reduce(model, level)
    n = len(D["names"])
    P = _layout(model, D["cen"])
    off = 273.15 if celsius else 0.0
    tu = "°C" if celsius else "K"
    flows = [abs(q) for q in D["edges"].values()] + list(np.abs(D["Qconv"])) + list(np.abs(D["Qenv"]))
    qmax = max(flows + [1e-30])
    dropped = 0
    y_air = P[:, 1].min() - 4.0
    y_env = P[:, 1].max() + 4.0
    xlo, xhi = P[:, 0].min() - 3.5, P[:, 0].max() + 3.5

    def rlabel(dT, q):
        if abs(q) < 1e-15:
            return ""
        R = dT / q
        return f"{R:.3g} K/W\n{abs(q):.3g} W" if R > 0 else f"{abs(q):.3g} W"

    with schemdraw.Drawing(show=False, fontsize=9) as d:
        d.config(unit=2.0, lw=1.1)
        # reference rails
        d += elm.Line().at((xlo, y_air)).to((xhi, y_air)).color(COLORS["convection"])
        d += elm.Label().at((xlo, y_air - 0.55)).label(f"AIR  {D['T_air'] - off:.2f} {tu}", loc="right", halign="left")
        if (D["Qenv"] != 0).any():
            d += elm.Line().at((xlo, y_env)).to((xhi, y_env)).color(COLORS["env"])
            d += elm.Label().at((xlo, y_env + 0.55)).label(f"ENV (radiation)  {D['T_env'] - off:.2f} {tu}",
                                                            loc="right", halign="left")
        # group-to-group elements; parallel paths between one pair are fanned out
        pair_k = {}
        keep = _keep_edges(D, min_fraction, per_node)
        for (a, b, kind), q in sorted(D["edges"].items()):
            if (a, b, kind) not in keep:
                dropped += 1
                continue
            k = pair_k.get((a, b), 0)
            pair_k[(a, b)] = k + 1
            pa, pb = P[a], P[b]
            t = pb - pa
            nrm = np.array([-t[1], t[0]]) / max(np.linalg.norm(t), 1e-9)
            o = nrm * (1.3 * ((k + 1) // 2) * (1 if k % 2 else -1)) if k else np.zeros(2)
            col = COLORS[kind]
            lab = rlabel(D["T"][a] - D["T"][b], q)
            if (D["T"][a] - D["T"][b]) * q <= 0 and abs(q) > 1e-15:
                # flow against the group-mean difference: fixed heat-flow source
                src, dst = (pa, pb) if q > 0 else (pb, pa)
                d += elm.SourceI().endpoints(tuple(src), tuple(dst)).color(col) \
                    .label(f"{abs(q):.3g} W\n(fixed flow)", fontsize=7)
                continue
            if k:
                d += elm.Line().endpoints(tuple(pa), tuple(pa + o + 0.35 * t / max(np.linalg.norm(t), 1e-9))).color(col)
                d += elm.Resistor().endpoints(tuple(pa + o + 0.35 * t / max(np.linalg.norm(t), 1e-9)),
                                              tuple(pb + o - 0.35 * t / max(np.linalg.norm(t), 1e-9))).color(col).label(lab, fontsize=7)
                d += elm.Line().endpoints(tuple(pb + o - 0.35 * t / max(np.linalg.norm(t), 1e-9)), tuple(pb)).color(col)
            else:
                d += elm.Resistor().endpoints(tuple(pa), tuple(pb)).color(col).label(lab, fontsize=7)
        # legs to the rails are staggered so that a leg passing another group's
        # node column never touches that group's own leg
        col = [np.where(np.abs(P[:, 0] - P[g, 0]) < 3.0)[0] for g in range(n)]
        below = [int((P[c, 1] < P[g, 1]).sum()) for g, c in enumerate(col)]
        above = [int((P[c, 1] > P[g, 1]).sum()) for g, c in enumerate(col)]
        for g in range(n):
            x, y = P[g]
            # convection: right of the node, straight down to the AIR rail
            if abs(D["Qconv"][g]) >= min_fraction * qmax:
                xc = x + 1.5 + 0.8 * below[g]
                d += elm.Line().endpoints((x, y), (xc, y)).color(COLORS["convection"])
                d += elm.Resistor().endpoints((xc, y), (xc, y_air)).color(COLORS["convection"]) \
                    .label(rlabel(D["T"][g] - D["T_air"], D["Qconv"][g]), fontsize=7, loc="bottom")
            elif D["Qconv"][g] != 0:
                dropped += 1
            # radiation to environment: left of the node, straight up to the ENV rail
            if abs(D["Qenv"][g]) >= min_fraction * qmax:
                xe = x - 1.5 - 0.8 * above[g]
                d += elm.Line().endpoints((x, y), (xe, y)).color(COLORS["env"])
                d += elm.Resistor().endpoints((xe, y), (xe, y_env)).color(COLORS["env"]) \
                    .label(rlabel(D["T"][g] - D["T_env"], D["Qenv"][g]), fontsize=7)
            elif D["Qenv"][g] != 0:
                dropped += 1
            # free directions around the node for sources (away from its other wires)
            used = [np.arctan2(*(P[b2] - P[g])[::-1]) for (a2, b2, _k) in D["edges"] if a2 == g] + \
                   [np.arctan2(*(P[a2] - P[g])[::-1]) for (a2, b2, _k) in D["edges"] if b2 == g] + \
                   [0.0, np.pi, np.radians(135), np.radians(-45)]   # rail legs: up-left, down-right
            cands = [np.radians(a) for a in (-120, -60, -150, -30, 120, 60, 150, 30)]
            free = sorted(cands, key=lambda c: -min(abs(np.angle(np.exp(1j * (c - u)))) for u in used))
            if D["Qload"][g] > 0:
                a0 = free.pop(0)
                base = (x + 2.4 * np.cos(a0), y + 2.4 * np.sin(a0))
                d += elm.Ground().at(base)
                d += elm.SourceI().endpoints(base, (x + 0.15 * np.cos(a0), y + 0.15 * np.sin(a0))).color("#cf222e") \
                    .label(f"{D['Qload'][g]:.3g} W", fontsize=7, loc="bottom")
            if D["fixed"][g]:
                a0 = free.pop(0)
                base = (x + 2.4 * np.cos(a0), y + 2.4 * np.sin(a0))
                d += elm.Ground().at(base)
                d += elm.SourceV().endpoints(base, (x + 0.15 * np.cos(a0), y + 0.15 * np.sin(a0))).color("#0550ae") \
                    .label(f"{D['Tfix'][g] - off:.2f} {tu}", fontsize=7)
            if capacitors and D["C"][g] > 0:
                base = (x + 1.2, y + 1.7)
                d += elm.Capacitor().endpoints((x + 0.1, y + 0.1), base).color("#6e7781") \
                    .label(f"{D['C'][g]:.3g} J/K", fontsize=7)
                d += elm.Ground().at(base)
            d += elm.Dot(radius=0.14).at((x, y)).label(f"{D['names'][g]}\n{D['T'][g] - off:.2f} {tu}",
                                                        loc="top", fontsize=9, ofst=0.25)
        cap = (f"ThermCircuit equivalent circuit ({level} level) at the solved state (secant resistances; "
               f"circles between nodes are fixed heat flows that run against the mean temperature difference). "
               f"Black: conduction, brown: contact, orange: radiation (linearised), blue: convection, "
               f"pink: radiation to environment."
               + (f"  {dropped} weaker paths omitted for readability (each node keeps its {per_node} strongest paths "
                  f"carrying > {100 * min_fraction:g}% of the largest flow); the .cir netlist has all of them."
                  if dropped else ""))
        d += elm.Label().at((xlo, y_air - 1.6)).label(cap, loc="right", halign="left", fontsize=7)
        base = os.path.join(outdir, f"circuit_{level}")
        d.save(base + ".svg")
        d.save(base + ".png", dpi=140)
    _netlist(D, base + ".cir", level)
    return dict(type="circuit", name=level, png=f"circuit_{level}.png", svg=f"circuit_{level}.svg",
                cir=f"circuit_{level}.cir", dropped=dropped)


def _netlist(D, path, level):
    """SPICE-style netlist of the equivalent circuit: voltage = temperature (K),
    current = heat (W), R in K/W, C in J/K.  Node 0 = 0 K reference."""
    names = [f"N{i}" for i in range(len(D["names"]))]
    L = [f"* ThermCircuit equivalent thermal circuit, {level} level, exact at the solved state",
         "* volts = kelvin, amps = watts, ohms = K/W, farads = J/K; node 0 is the 0 K reference",
         "* R = dT/Q are secant values at this state (re-solve ThermCircuit if loads change);",
         "* IF sources are heat flows that run against the group-mean temperature difference"]
    for i, nm in enumerate(D["names"]):
        L.append(f"* {names[i]} = {nm}  (T = {D['T'][i]:.4f} K)")
    L.append(f"VAIR AIR 0 {D['T_air']:.4f}")
    L.append(f"VENV ENV 0 {D['T_env']:.4f}")
    k = 0
    for (a, b, kind), q in sorted(D["edges"].items()):
        dT = D["T"][a] - D["T"][b]
        if abs(q) <= 1e-15:
            continue
        k += 1
        if dT * q > 0:
            L.append(f"R{k} {names[a]} {names[b]} {dT / q:.6g}  ; {kind}, {q:.4g} W")
        else:   # heat flows against the group-mean difference: fixed flow from a to b
            L.append(f"IF{k} {names[a]} {names[b]} {q:.6g}  ; {kind}, fixed heat flow (dT = {dT:.4g} K)")
    for g in range(len(names)):
        for ref, Q, Tref, kind in (("AIR", D["Qconv"][g], D["T_air"], "convection"),
                                   ("ENV", D["Qenv"][g], D["T_env"], "radiation")):
            dT = D["T"][g] - Tref
            if abs(Q) > 1e-15 and dT / Q > 0:
                k += 1
                L.append(f"R{k} {names[g]} {ref} {dT / Q:.6g}  ; {kind}, {Q:.4g} W")
        if D["Qload"][g] > 0:
            L.append(f"I{g} 0 {names[g]} {D['Qload'][g]:.6g}")
        if D["fixed"][g]:
            L.append(f"VFIX{g} {names[g]} 0 {D['Tfix'][g]:.4f}")
        if D["C"][g] > 0:
            L.append(f"C{g} {names[g]} 0 {D['C'][g]:.6g}")
    L.append(".op")
    L.append(".end")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
