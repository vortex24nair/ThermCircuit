"""Boundary element method for steady conduction in a homogeneous solid.

Laplace's equation inside the body is solved with constant flat triangular
elements and collocation at element centroids (direct formulation):

    1/2 u_i + sum_j Hhat_ij u_j = sum_j G_ij q_j,     q = du/dn (outward)

    G_ij    = 1/(4 pi) int_j 1/r dS
    Hhat_ij = -1/(4 pi) int_j (r . n_j) / r^3 dS,     r = y - x_i

which gives the Dirichlet-to-Neumann (surface conductance) operator

    heat into the solid through facet i:  Q_i = k A_i q_i = sum_j M_ij u_j,
    M = k diag(A) G^-1 (1/2 I + Hhat).

M is the exact steady "surface conductance matrix" of the solid at facet
resolution.  For nodes made of facet sets the isothermal-patch reduction is
K = P^T M P (P = facet-to-node indicator).
"""
from __future__ import annotations

import numpy as np

# Dunavant degree-5, 7-point rule (barycentric, weights sum to 1)
_a1, _b1 = 0.0597158717, 0.4701420641
_a2, _b2 = 0.7974269853, 0.1012865073
_L7 = np.array([[1 / 3, 1 / 3, 1 / 3],
                [_a1, _b1, _b1], [_b1, _a1, _b1], [_b1, _b1, _a1],
                [_a2, _b2, _b2], [_b2, _a2, _b2], [_b2, _b2, _a2]])
_W7 = np.array([0.225] + [0.1323941527] * 3 + [0.1259391805] * 3)


def _refined_rule(levels=2):
    tris = [np.eye(3)]  # rows: barycentric coords of the 3 corners
    for _ in range(levels):
        new = []
        for T in tris:
            a, b, c = T
            ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
            new += [np.array([a, ab, ca]), np.array([ab, b, bc]), np.array([ca, bc, c]),
                    np.array([ab, bc, ca])]
        tris = new
    L = np.vstack([_L7 @ T for T in tris])
    W = np.concatenate([_W7 / len(tris)] * len(tris))
    return L, W


_LR, _WR = _refined_rule(2)


def _self_single_layer(tri, x):
    """int_T 1/r dA for x inside the plane of T (analytic, split at x)."""
    total = 0.0
    for k in range(3):
        p, q = tri[k], tri[(k + 1) % 3]
        e = q - p
        le = np.linalg.norm(e)
        t = e / le
        foot = p + ((x - p) @ t) * t
        h = np.linalg.norm(x - foot)
        if h < 1e-14 * le:
            continue
        s1, s2 = (p - foot) @ t, (q - foot) @ t
        f = lambda s: np.log(s / h + np.sqrt(1 + (s / h) ** 2))  # asinh(s/h)
        total += h * (f(s2) - f(s1))
    return total


def assemble(tri, normals, areas, chunk=48):
    """Return G, Hhat (dense N x N)."""
    N = len(tri)
    x = tri.mean(axis=1)
    diam = np.max(np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2), axis=1)
    Y7 = np.einsum("qk,nkd->nqd", _L7, tri)                     # (N,7,3)
    G = np.zeros((N, N))
    Hh = np.zeros((N, N))
    c4 = 1.0 / (4 * np.pi)
    for s in range(0, N, chunk):
        xi = x[s:s + chunk]
        r = Y7[None, :, :, :] - xi[:, None, None, :]             # (c,N,7,3)
        rn = np.linalg.norm(r, axis=3)
        rn = np.where(rn < 1e-300, np.inf, rn)
        G[s:s + chunk] = c4 * np.einsum("cnq,q,n->cn", 1.0 / rn, _W7, areas)
        rdotn = np.einsum("cnqd,nd->cnq", r, normals)
        Hh[s:s + chunk] = -c4 * np.einsum("cnq,q,n->cn", rdotn / rn ** 3, _W7, areas)
    # near-field correction with the refined rule
    d = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=2)
    near = np.argwhere((d < 2.5 * diam[None, :]) & ~np.eye(N, dtype=bool))
    if len(near):
        I, J = near[:, 0], near[:, 1]
        for s in range(0, len(I), 4096):
            ii, jj = I[s:s + 4096], J[s:s + 4096]
            Y = np.einsum("qk,nkd->nqd", _LR, tri[jj])
            r = Y - x[ii][:, None, :]
            rn = np.linalg.norm(r, axis=2)
            G[ii, jj] = c4 * areas[jj] * ((1.0 / rn) @ _WR)
            rdn = np.einsum("nqd,nd->nq", r, normals[jj])
            Hh[ii, jj] = -c4 * areas[jj] * ((rdn / rn ** 3) @ _WR)
    for i in range(N):
        G[i, i] = c4 * _self_single_layer(tri[i], x[i])
        Hh[i, i] = 0.0
    return G, Hh


def surface_conductance(tri, normals, areas, k):
    """Facet-level DtN matrix M (W/K) plus quality diagnostics."""
    G, Hh = assemble(tri, normals, areas)
    H = Hh + 0.5 * np.eye(len(tri))
    solid_angle_err = float(np.abs(H.sum(1)).max())   # exact value 0 for a closed surface
    X = np.linalg.solve(G, H)
    M = k * areas[:, None] * X
    nrm = np.abs(M).sum() / len(M)
    asym = float(np.abs(M - M.T).sum() / len(M) / nrm)
    rowsum = float(np.abs(M.sum(1)).max() / np.abs(np.diag(M)).max())
    M = 0.5 * (M + M.T)
    M -= np.diag(M.sum(1))
    return M, dict(solid_angle_err=solid_angle_err, asymmetry=asym, rowsum=rowsum)


def reduce_avg(M, P):
    """Average-constrained reduction of a facet-level conductance matrix.

    Node temperature = area-average of its facets, t = P^T u.  Minimising the
    conduction energy u^T M u / 2 subject to P^T u = t gives
        [M  P][u ]   [0]
        [P' 0][mu] = [t],      Q_node = K_c t,  K_c = -mu(t = I).
    Unlike forcing every facet of a node to one temperature (too stiff), this
    reproduces the facet-level node averages exactly when heat enters each
    node uniformly per unit area."""
    n, nc = P.shape
    KKT = np.block([[M, P], [P.T, np.zeros((nc, nc))]])
    rhs = np.vstack([np.zeros((n, nc)), np.eye(nc)])
    sol = np.linalg.solve(KKT, rhs)
    Kc = -sol[n:]
    Kc = 0.5 * (Kc + Kc.T)
    Kc -= np.diag(Kc.sum(1))
    return Kc
