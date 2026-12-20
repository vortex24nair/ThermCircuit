"""Compare the network with CFD (or test) surface temperatures.

Input: CSV with columns x, y, z, T (header names are matched case-
insensitively; x/y/z in the case length units, T in K or C).  Each point is
assigned to the nearest facet within `max_distance`, CFD temperatures are
area-averaged per node, and differences are reported separately for nodes
whose assumptions all passed and for nodes with flagged assumptions, because
only the former are a meaningful test of the CFD.
"""
from __future__ import annotations

import csv

import numpy as np
from scipy.spatial import cKDTree

from .checks import ORDER


def node_validity(model):
    """Worst check status per node (convection patch checks + body checks)."""
    s = model.scene
    patch_worst = {}
    for c in model.log.items:
        if c.category == "convection" and c.scope.startswith("patch"):
            pid = int(c.scope.split()[1])
            cur = patch_worst.get(pid, "PASS")
            patch_worst[pid] = min(cur, c.status, key=lambda x: ORDER[x])
    body_worst = {}
    for c in model.log.items:
        if c.scope.startswith("body ") and c.category in ("biot", "conduction", "geometry", "radiation"):
            name = c.scope[5:]
            if c.status in ("FAIL", "WARN", "ASSUMED"):
                body_worst[name] = min(body_worst.get(name, "PASS"), c.status, key=lambda x: ORDER[x])
    out = []
    for g in model.part.nodes:
        st = "PASS"
        for pid in np.unique(s.face_patch[g]):
            st = min(st, patch_worst.get(int(pid), "PASS"), key=lambda x: ORDER[x])
        st = min(st, body_worst.get(s.bodies[s.face_body[g[0]]].name, "PASS"), key=lambda x: ORDER[x])
        out.append(st if st != "USER" else "PASS")
    return np.array(out)


def load_points(path, scale, temperature_units="K"):
    with open(path) as f:
        rows = list(csv.reader(f))
    head = [h.strip().lower() for h in rows[0]]
    def col(*names):
        for n in names:
            if n in head:
                return head.index(n)
        raise ValueError(f"column {names} not found in {head}")
    ix, iy, iz = col("x", "x [m]", "x[m]"), col("y", "y [m]", "y[m]"), col("z", "z [m]", "z[m]")
    it = col("t", "temperature", "t [k]", "t[k]", "t [c]", "t[c]")
    D = np.array([[float(r[i]) for i in (ix, iy, iz, it)] for r in rows[1:] if r])
    P = D[:, :3] * scale
    T = D[:, 3] + (273.15 if temperature_units.upper().startswith("C") else 0.0)
    return P, T


def compare(model, path, temperature_units="K", max_distance=None):
    s = model.scene
    P, Tc = load_points(path, model.case.scale, temperature_units)
    tree = cKDTree(s.centroids)
    d, f = tree.query(P)
    lim = max_distance or 2.0 * s.facet_size
    ok = d < lim
    fn = model.part.face_node[f[ok]]
    n = model.part.n
    cnt = np.bincount(fn, minlength=n)
    Tn = np.bincount(fn, weights=Tc[ok], minlength=n) / np.maximum(cnt, 1)
    has = cnt > 0
    val = node_validity(model)
    dT = model.T - Tn
    res = dict(points=len(P), matched=int(ok.sum()), nodes_compared=int(has.sum()))
    groups = {}
    for name, mask in (("all", has), ("checks passed", has & (val == "PASS")),
                       ("flagged (WARN)", has & (val == "WARN")),
                       ("flagged (FAIL/ASSUMED)", has & np.isin(val, ["FAIL", "ASSUMED"]))):
        if mask.any():
            w = model.net.area[mask]
            groups[name] = dict(nodes=int(mask.sum()), mean_dT=float(np.average(dT[mask], weights=w)),
                                rms_dT=float(np.sqrt(np.average(dT[mask] ** 2, weights=w))),
                                max_abs_dT=float(np.abs(dT[mask]).max()))
    res["groups"] = groups
    res["per_node"] = [dict(node=i, T_network=float(model.T[i]), T_cfd=float(Tn[i]), dT=float(dT[i]),
                            validity=str(val[i]), samples=int(cnt[i])) for i in np.where(has)[0]]
    model.comparison = res
    return res


def write_comparison(res, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["node", "T_network_K", "T_cfd_K", "dT_network_minus_cfd_K", "validity", "samples"])
        for r in res["per_node"]:
            w.writerow([r["node"], f"{r['T_network']:.4f}", f"{r['T_cfd']:.4f}", f"{r['dT']:.4f}",
                        r["validity"], r["samples"]])
