"""Grey-diffuse radiation exchange.

1. Monte Carlo ray tracing at *facet* level, done once: every exposed facet
   emits cosine-distributed rays; the first facet hit (or the ambient, if the
   ray escapes) is recorded.  This gives facet-to-facet view factors F_fg.
2. Node view factors are aggregated from facet ones for any partition, so
   adaptive refinement never re-traces rays:
       F_ij = sum_{f in i} (A_f / A_i) sum_{g in j} F_fg
3. Multiple diffuse reflections are included with Gebhart factors B_ij
   (fraction of i's emission absorbed by j after any number of reflections):
       B = (I - F diag(1-eps))^-1 [F | F_amb] diag([eps | 1])
   The radiative conductor is R_ij = sigma * eps_i * A_i * B_ij so that
       Q_ij = R_ij (T_i^4 - T_j^4).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .geometry import orthonormal_frame
from .properties import SIGMA


def _trace(scene, nr, rng, chunk=1_000_000):
    """Trace nr[f] cosine-distributed rays from every facet f.
    Returns hit counts (nf x nf+1, last column = escaped to ambient) and the
    number of back-side hits per facet."""
    nf = scene.nf
    src = np.repeat(np.arange(nf), nr)
    tri = scene.mesh.triangles
    eps_off = 1e-6 * scene.size
    rows, cols = [], []
    back = np.zeros(nf)
    for s in range(0, len(src), chunk):
        f = src[s:s + chunk]
        n = scene.normals[f]
        r1, r2 = rng.random(len(f)), rng.random(len(f))
        sq = np.sqrt(r1)
        T = tri[f]
        P = (1 - sq)[:, None] * T[:, 0] + (sq * (1 - r2))[:, None] * T[:, 1] + (sq * r2)[:, None] * T[:, 2]
        u1, u2 = rng.random(len(f)), rng.random(len(f))
        phi = 2 * np.pi * u1
        st, ct = np.sqrt(u2), np.sqrt(1 - u2)
        t1, t2 = orthonormal_frame(n)
        d = (st * np.cos(phi))[:, None] * t1 + (st * np.sin(phi))[:, None] * t2 + ct[:, None] * n
        hit = np.asarray(scene.intersector.intersects_first(P + n * eps_off, d), int)
        ok = hit >= 0
        bk = np.zeros(len(f), bool)
        bk[ok] = np.einsum("ij,ij->i", scene.normals[hit[ok]], d[ok]) > 0
        np.add.at(back, f[bk], 1)
        rows.append(f)
        cols.append(np.where(ok, hit, nf))
    rows = np.concatenate(rows) if rows else np.zeros(0, int)
    cols = np.concatenate(cols) if cols else np.zeros(0, int)
    H = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(nf, nf + 1)).tocsr()
    H.sum_duplicates()
    return H, back


def _finish(rad):
    nr = rad["nrays"]
    inv = np.zeros(len(nr))
    inv[nr > 0] = 1.0 / nr[nr > 0]
    rad["F"] = (sp.diags(inv) @ rad["counts"]).tocsr()
    rad["back_frac"] = np.where(nr > 0, rad["back"] / np.maximum(nr, 1), 0.0)
    return rad


def trace_facets(scene, budget=2_000_000, seed=0, min_rays=32):
    rng = np.random.default_rng(seed)
    emit = ~scene.hidden
    A = scene.areas
    nr = np.zeros(scene.nf, int)
    nr[emit] = np.maximum(min_rays, np.round(budget * A[emit] / A[emit].sum())).astype(int)
    H, back = _trace(scene, nr, rng)
    return _finish(dict(counts=H, nrays=nr, back=back, rng=rng, total=int(nr.sum())))


def top_up(scene, rad, extra):
    """Trace extra[f] additional rays from facet f and merge the counts."""
    extra = np.asarray(extra, int)
    if extra.sum() == 0:
        return rad
    H, back = _trace(scene, extra, rad["rng"])
    rad["counts"] = (rad["counts"] + H).tocsr()
    rad["nrays"] = rad["nrays"] + extra
    rad["back"] = rad["back"] + back
    rad["total"] += int(extra.sum())
    return _finish(rad)


def dominant_sigma(scene, part, rad):
    """Per node: worst relative 1-sigma Monte Carlo error over the view factors
    that carry more than 5% of the node's (black-body) exchange."""
    F, Famb, sF, sFamb, A = node_view_factors(scene, part, rad)
    Fx = np.column_stack([F, Famb])
    Sx = np.column_stack([sF, sFamb])
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = np.where(Fx > 0.05, Sx / Fx, 0.0)
    return rel.max(1)


def node_view_factors(scene, part, rad):
    """Aggregate facet view factors to nodes."""
    n = part.n
    nf = scene.nf
    A = scene.areas * (~scene.hidden)
    fn = part.face_node
    Anode = np.bincount(fn, weights=A, minlength=n)
    # column aggregation: facets -> nodes, last column ambient
    cols = np.concatenate([fn, [n]])
    Pc = sp.csr_matrix((np.ones(nf + 1), (np.arange(nf + 1), cols)), shape=(nf + 1, n + 1))
    Ffn = rad["F"] @ Pc                                   # facet -> node fractions
    w = np.zeros(nf)
    nz = Anode[fn] > 0
    w[nz] = A[nz] / Anode[fn][nz]
    Pr = sp.csr_matrix((w, (fn, np.arange(nf))), shape=(n, nf))
    Fn = (Pr @ Ffn).toarray()
    # Monte Carlo standard error of F_ij: var = sum_f w_f^2 p(1-p)/N_f
    nr = np.maximum(rad["nrays"], 1)
    Pr2 = sp.csr_matrix((w ** 2 / nr, (fn, np.arange(nf))), shape=(n, nf))
    F2 = Ffn.multiply(1.0)  # p
    var = (Pr2 @ (F2 - F2.multiply(F2))).toarray()
    sig = np.sqrt(np.maximum(var, 0))
    return Fn[:, :n], Fn[:, n], sig[:, :n], sig[:, n], Anode


def gebhart(F, Famb, eps, A):
    n = len(eps)
    rho = 1.0 - eps
    Fx = np.column_stack([F, Famb])
    rhs = Fx * np.concatenate([eps, [1.0]])[None, :]
    M = np.eye(n) - F * rho[None, :]
    B = np.linalg.solve(M, rhs)
    R = SIGMA * (eps * A)[:, None] * B
    return R[:, :n], R[:, n], B


def radiation_network(scene, part, rad, log, check=True, limits=None):
    from .case import Limits
    lim = limits or Limits()
    F, Famb, sF, sFamb, A = node_view_factors(scene, part, rad)
    if hasattr(scene, "eps_face"):
        w = scene.areas * (~scene.hidden)
        num = np.bincount(part.face_node, weights=w * scene.eps_face, minlength=part.n)
        den = np.bincount(part.face_node, weights=w, minlength=part.n)
        eps = np.where(den > 0, num / np.maximum(den, 1e-300),
                       np.array([scene.bodies[b].emissivity for b in part.node_body()]))
    else:
        eps = np.array([scene.bodies[b].emissivity for b in part.node_body()])
    Rm, Ramb, B = gebhart(F, Famb, eps, A)
    np.fill_diagonal(Rm, 0.0)
    if check:
        log.clear_category("radiation")
        # closure: every emitted ray ends somewhere
        clos = np.abs(F.sum(1) + Famb - 1.0)[A > 0]
        log.add("radiation", "view factor closure (sum_j F_ij + F_amb = 1)", "all nodes",
                "PASS" if clos.max(initial=0) < 1e-9 else "FAIL", clos.max(initial=0), "< 1e-9")
        # reciprocity A_i F_ij = A_j F_ji (statistical, before symmetrising)
        AF = A[:, None] * F
        Rt = Rm.sum(1) + Ramb
        with np.errstate(invalid="ignore", divide="ignore"):
            fr = Rm / Rt[:, None]
        big = (fr > 0.05) & (fr.T > 0.05) & (AF > 0)
        if big.any():
            rec = np.abs(AF - AF.T)[big] / np.maximum(AF, AF.T)[big]
            r95 = float(np.quantile(rec, 0.95))
            log.add("radiation", "reciprocity A_i F_ij = A_j F_ji (95th pct. rel. error)",
                    "node pairs carrying >5% of both nodes' radiation", "PASS" if r95 < lim.reciprocity else "WARN", r95, f"< {lim.reciprocity:g}",
                    "statistical noise of the Monte Carlo view factors; conductors are "
                    "symmetrised afterwards" + ("" if r95 < lim.reciprocity else ". Increase radiation.rays."))
        # Monte Carlo error on the couplings that matter
        worst = float(dominant_sigma(scene, part, rad).max(initial=0))
        log.add("radiation", "Monte Carlo 1-sigma error on dominant view factors (F > 0.05)",
                "all nodes", "PASS" if worst < lim.mc_sigma else "WARN", worst, f"< {lim.mc_sigma:g}",
                f"{rad['total']:,} rays traced" + ("" if worst < lim.mc_sigma else "; increase radiation.rays"))
        back = rad["back_frac"]
        bad = float(np.average(back, weights=scene.areas)) if scene.nf else 0.0
        log.add("radiation", "rays hitting facet back sides (mesh leaks / overlapping bodies)",
                "scene", "PASS" if bad < lim.backside_rays else ("WARN" if bad < 4 * lim.backside_rays else "FAIL"),
                bad, f"< {lim.backside_rays:g}",
                "back-side hits mean rays started inside a body: overlapping parts or inverted "
                "normals" if bad >= lim.backside_rays else "")
        for b in scene.bodies:
            log.add("radiation", "emissivity (grey, diffuse)", f"body {b.name}",
                    "USER" if b.emissivity_user else "ASSUMED", b.emissivity, None,
                    "" if b.emissivity_user else "no emissivity given; 0.9 assumed (painted/"
                    "anodised). Bare metals are 0.03-0.2: specify 'emissivity'.")
        log.add("radiation", "grey diffuse surfaces, no participating medium, no solar", "scene",
                "USER", None, None, "modelling choice; specular or spectral surfaces are not modelled")
    R = 0.5 * (Rm + Rm.T)
    return dict(R=R, Ramb=Ramb, F=F, Famb=Famb, A=A, eps=eps)
