"""Throw-away tetrahedral mesh for conduction in bulky / mixed solids.

The solid is tetrahedralised with TetGen (surface preserved, quality bound),
linear-tetrahedron conduction stiffness is assembled, and the interior is
eliminated (static condensation) to give conductances between surface nodes:

    K_c = W^T (K_bb - K_bi K_ii^-1 K_ib) W

where W maps node (cluster) temperatures to surface-vertex temperatures
(area-weighted, rows sum to one).  The tet mesh is only used to compute
conductances and capacities, so no element-quality tuning is needed.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree


class TetBody:
    def __init__(self, scene, body, k, rho, cp):
        import tetgen
        m = body.mesh
        vol = scene.facet_size ** 3 / 6.0
        tg = tetgen.TetGen(m.vertices, m.faces)
        try:
            res = tg.tetrahedralize(switches=f"pq1.5Ya{vol:.6g}Q")
        except Exception:
            res = tg.tetrahedralize(switches=f"pq1.5a{vol:.6g}Q")
        nodes, elems = np.asarray(res[0], float), np.asarray(res[1], int)
        self.nodes, self.elems = nodes, elems
        X = nodes[elems]                                         # (E,4,3)
        D = np.stack([X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]], axis=2)
        det = np.linalg.det(D)
        V = np.abs(det) / 6.0
        Dinv = np.linalg.inv(D)                                  # rows: grad lambda_1..3
        g123 = Dinv                                               # (E,3,3)
        g0 = -g123.sum(1, keepdims=True)
        Gr = np.concatenate([g0, g123], axis=1)                  # (E,4,3)
        Ke = k * V[:, None, None] * np.einsum("eid,ejd->eij", Gr, Gr)
        rows = np.repeat(elems, 4, axis=1).ravel()
        cols = np.tile(elems, (1, 4)).ravel()
        n = len(nodes)
        self.K = sp.csr_matrix((Ke.ravel(), (rows, cols)), shape=(n, n))
        self.vol = V
        self.rhocp = rho * cp
        self.cap_node = np.zeros(n)
        np.add.at(self.cap_node, elems.ravel(), np.repeat(rho * cp * V / 4, 4))
        # boundary triangles
        faces = np.vstack([elems[:, [0, 1, 2]], elems[:, [0, 1, 3]], elems[:, [0, 2, 3]], elems[:, [1, 2, 3]]])
        srt = np.sort(faces, axis=1)
        _, idx, cnt = np.unique(srt, axis=0, return_index=True, return_counts=True)
        bt = faces[idx[cnt == 1]]
        self.btri = bt
        P = nodes[bt]
        self.btri_area = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
        tree = cKDTree(scene.centroids[body.faces])
        dist, j = tree.query(P.mean(1))
        self.btri_face = j + body.f0                              # scene facet index
        self.map_err = float(dist.max() / scene.facet_size)
        # input vertices are preserved by TetGen ('Y'): map them exactly
        vtree = cKDTree(nodes)
        vd, self.vmap = vtree.query(m.vertices)
        self.vmap_err = float(vd.max() / scene.facet_size)
        self.faces_local = m.faces
        self.areas_local = m.area_faces
        self.f0 = body.f0
        self.bnodes = np.unique(bt)
        mask = np.ones(n, bool)
        mask[self.bnodes] = False
        self.inodes = np.where(mask)[0]
        Kii = self.K[self.inodes][:, self.inodes].tocsc()
        self._lu = spla.splu(Kii) if len(self.inodes) else None
        cen = X.mean(1)
        _, jf = tree.query(cen)
        self.tet_face = jf + body.f0
        self.n_tets = len(elems)

    def face_weights(self, nf):
        """Sparse (nf x n_nodes): facet temperature = mean of its 3 vertices."""
        F = self.faces_local
        r = np.repeat(np.arange(len(F)) + self.f0, 3)
        c = self.vmap[F].ravel()
        return sp.csr_matrix((np.full(len(r), 1 / 3), (r, c)), shape=(nf, len(self.nodes)))

    def coarse(self, face_node, nodes_of_body, lumped=()):
        """Average-constrained reduction: conductance matrix between nodes whose
        temperature is the area-average of their facets (see bem.reduce_avg)."""
        loc = {g: i for i, g in enumerate(nodes_of_body)}
        nc = len(nodes_of_body)
        F = self.faces_local
        A = self.areas_local
        cl = np.array([loc[x] for x in face_node[np.arange(len(F)) + self.f0]])
        An = np.bincount(cl, weights=A, minlength=nc)
        w = A / An[cl] / 3.0
        P = sp.csr_matrix((np.repeat(w, 3), (self.vmap[F].ravel(), np.repeat(cl, 3))),
                          shape=(len(self.nodes), nc))
        n = len(self.nodes)
        K = self.K
        cap_node = self.cap_node
        if lumped:
            from .clustering import merge_matrix
            groups = [np.unique(self.vmap[F[cl == loc[g]]]) for g in lumped]
            Z = merge_matrix(n, groups)
            K = (Z.T @ K @ Z).tocsr()
            P = (Z.T @ P).tocsr()
            cap_node = Z.T @ cap_node
            n = K.shape[0]
        KKT = sp.bmat([[K, P], [P.T, None]], format="csc")
        rhs = np.vstack([np.zeros((n, nc)), np.eye(nc)])
        sol = spla.splu(KKT).solve(rhs)
        X, mu = sol[:n], sol[n:]
        Kc = -mu
        Kc = 0.5 * (Kc + Kc.T)
        Kc -= np.diag(Kc.sum(1))
        # capacity: vertex capacities shared by the reduction's interpolation
        # functions (columns of X form a partition of unity)
        Xc = np.clip(X, 0, None)
        Xc /= np.maximum(Xc.sum(1, keepdims=True), 1e-300)
        cap = cap_node @ Xc
        return Kc, cap
