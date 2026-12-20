"""Grouping facets into thermal nodes.

Nodes never straddle a body, a convection patch, or the boundary of a load /
fixed-temperature / h-override selection, so every node has one material,
one convection correlation and one boundary condition.  Nodes are refined by
recursive bisection along their principal axis, followed by a connectivity
split so that every node is a connected set of facets.
"""
from __future__ import annotations

import numpy as np


def connected_components(scene, faces):
    nbr = scene.neighbours()
    fs = set(faces.tolist())
    seen = set()
    comps = []
    for f in faces:
        if f in seen:
            continue
        stack, comp = [f], []
        seen.add(f)
        while stack:
            x = stack.pop()
            comp.append(x)
            for y in nbr[x]:
                if y in fs and y not in seen:
                    seen.add(y)
                    stack.append(y)
        comps.append(np.array(comp))
    return comps


def node_extent(scene, faces):
    P = scene.mesh.vertices[scene.mesh.faces[faces]].reshape(-1, 3)
    return float((P.max(0) - P.min(0)).max())


def bisect(scene, faces):
    """Split a facet set into two halves of equal area along its principal axis.
    Facets of one shell column (scene.unit) always stay together."""
    c = scene.centroids[faces]
    a = scene.areas[faces]
    mu = np.average(c, axis=0, weights=a)
    C = ((c - mu) * a[:, None]).T @ (c - mu)
    w, v = np.linalg.eigh(C)
    s = (c - mu) @ v[:, -1]
    if hasattr(scene, "unit"):
        uid, inv = np.unique(scene.unit[faces], return_inverse=True)
        inv = inv.ravel()
        us = np.bincount(inv, weights=a * s) / np.bincount(inv, weights=a)
        ua = np.bincount(inv, weights=a)
        o = np.argsort(us)
        cum = np.cumsum(ua[o])
        k = int(np.searchsorted(cum, cum[-1] / 2))
        k = min(max(k, 1), len(uid) - 1) if len(uid) > 1 else 0
        left = np.zeros(len(uid), bool)
        left[o[:k]] = True
        parts = [faces[left[inv]], faces[~left[inv]]]
        parts = [p for p in parts if len(p)]
    else:
        o = np.argsort(s)
        cum = np.cumsum(a[o])
        k = int(np.searchsorted(cum, cum[-1] / 2))
        k = min(max(k, 1), len(faces) - 1)
        parts = [faces[o[:k]], faces[o[k:]]]
    out = []
    for p in parts:
        out.extend(connected_components(scene, p))
    return merge_small(scene, out)


class Partition:
    """face -> node map plus per-node metadata."""

    def __init__(self, scene):
        self.scene = scene
        self.nodes: list[np.ndarray] = []
        self.face_node = np.full(scene.nf, -1, int)

    def set_nodes(self, groups):
        self.nodes = [np.asarray(g) for g in groups]
        self.face_node[:] = -1
        for i, g in enumerate(self.nodes):
            self.face_node[g] = i
        assert (self.face_node >= 0).all()

    @property
    def n(self):
        return len(self.nodes)

    def node_body(self):
        return np.array([self.scene.face_body[g[0]] for g in self.nodes])


def selection_labels(scene, case):
    """Integer label per facet encoding which selections contain it."""
    sels = ([r for r, _ in case.loads] + [r for r, _ in case.fixed] + [r for r, _ in case.h_overrides]
            + [r for r, _ in case.eps_overrides] + [r for r, _ in case.lumped])
    key = np.zeros(scene.nf, np.int64)
    for i, r in enumerate(sels):
        m = r.select(scene)
        key += m.astype(np.int64) << i
    return key


def seed_groups(scene, case, body_methods):
    """Connected groups of facets with equal (body, patch, selection label)."""
    lab = selection_labels(scene, case)
    groups = []
    for bi, b in enumerate(scene.bodies):
        faces = b.faces
        if body_methods[bi] == "lump":
            groups.append(faces)
            continue
        if body_methods[bi] == "shell" and hasattr(scene, "unit"):
            # key of a shell column = (set of patches it touches, OR of labels)
            u = scene.unit[faces]
            uid, uinv = np.unique(u, return_inverse=True)
            uinv = uinv.ravel()
            pk = {}
            ukey = np.zeros(len(uid), np.int64)
            ulab = np.zeros(len(uid), np.int64)
            np.bitwise_or.at(ulab, uinv, lab[faces])
            pats = [set() for _ in uid]
            for x, pid in zip(uinv, scene.face_patch[faces]):
                pats[x].add(int(pid))
            for x, ps in enumerate(pats):
                ukey[x] = pk.setdefault(frozenset(ps), len(pk))
            keys = np.column_stack([ukey[uinv], ulab[uinv]])
        else:
            keys = np.column_stack([scene.face_patch[faces], lab[faces]])
        _, inv = np.unique(keys, axis=0, return_inverse=True)
        for k in range(inv.max() + 1):
            groups.extend(connected_components(scene, faces[inv.ravel() == k]))
    return groups


def refine_to_size(scene, groups, size, min_faces=4, keep_bodies=()):
    """Bisect groups until no node is larger than `size` (bodies in
    keep_bodies, i.e. lumped ones, are left whole)."""
    out = []
    stack = list(groups)
    keep = set(int(b) for b in keep_bodies)
    while stack:
        g = stack.pop()
        if int(scene.face_body[g[0]]) in keep:
            out.append(g)
            continue
        if len(g) >= 2 * min_faces and node_extent(scene, g) > size:
            stack.extend(bisect(scene, g))
        else:
            out.append(g)
    return out


def split_along(scene, faces, direction, m):
    """Cut a node into m slabs of equal area perpendicular to `direction`
    (normally the local temperature gradient); shell columns stay together."""
    if m < 2:
        return [faces]
    c = scene.centroids[faces]
    a = scene.areas[faces]
    d = direction / np.linalg.norm(direction)
    s = c @ d
    if hasattr(scene, "unit"):
        uid, inv = np.unique(scene.unit[faces], return_inverse=True)
        inv = inv.ravel()
        us = np.bincount(inv, weights=a * s) / np.bincount(inv, weights=a)
        ua = np.bincount(inv, weights=a)
    else:
        inv = np.arange(len(faces))
        us, ua = s, a
    o = np.argsort(us)
    cum = np.cumsum(ua[o]) / ua.sum()
    slab = np.minimum((cum * m - 1e-9).astype(int), m - 1)
    lab = np.empty(len(us), int)
    lab[o] = slab
    out = []
    for k in range(m):
        p = faces[lab[inv] == k]
        if len(p):
            out.extend(connected_components(scene, p))
    return merge_small(scene, out)


def merge_matrix(n, groups):
    """Sparse n x n' matrix Z that merges each group of unknowns into one
    (x = Z y).  Unknowns not in a group map to themselves."""
    import scipy.sparse as sp
    col = np.full(n, -1)
    for k, g in enumerate(groups):
        g = np.asarray(g)
        g = g[col[g] < 0]
        col[g] = -2 - k
    free = col == -1
    newcol = np.empty(n, int)
    newcol[free] = np.arange(free.sum())
    base = int(free.sum())
    for k in range(len(groups)):
        newcol[col == -2 - k] = base + k
    return sp.csr_matrix((np.ones(n), (np.arange(n), newcol)), shape=(n, base + len(groups)))


def merge_small(scene, parts, min_area_frac=0.15):
    """Merge fragments smaller than min_area_frac of the largest part into the
    neighbouring part they share most adjacency with (cutting a mesh at a
    plane can leave isolated slivers of single triangles)."""
    parts = [np.asarray(p) for p in parts if len(p)]
    if len(parts) < 2:
        return parts
    nbr = scene.neighbours()
    while True:
        areas = np.array([scene.areas[p].sum() for p in parts])
        lab = {}
        for k, p in enumerate(parts):
            for f in p:
                lab[int(f)] = k
        small = [k for k in np.argsort(areas) if areas[k] < min_area_frac * areas.max()]
        if not small:
            return parts
        k = small[0]
        cnt = {}
        for f in parts[k]:
            for g in nbr[f]:
                j = lab.get(int(g))
                if j is not None and j != k:
                    cnt[j] = cnt.get(j, 0) + 1
        if not cnt:
            return parts   # isolated (separate component): keep
        j = max(cnt, key=cnt.get)
        parts[j] = np.concatenate([parts[j], parts[k]])
        parts.pop(k)


def reduce_avg_sparse(K, P, merge_groups=()):
    """Average-constrained reduction of a sparse fine conductance matrix K
    (n x n) to nodes whose temperatures are t = P^T u (P: n x nc, sparse).
    merge_groups: lists of fine unknowns forced to one temperature (user-lumped
    nodes).  Returns (K_c, X) with X the fine interpolation (n' x nc)."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    if merge_groups:
        Z = merge_matrix(K.shape[0], list(merge_groups))
        K = (Z.T @ K @ Z).tocsr()
        P = (Z.T @ P).tocsr()
    else:
        Z = None
    n, nc = P.shape
    KKT = sp.bmat([[K, P], [P.T, None]], format="csc")
    rhs = np.vstack([np.zeros((n, nc)), np.eye(nc)])
    sol = spla.splu(KKT).solve(rhs)
    Kc = -sol[n:]
    Kc = 0.5 * (Kc + Kc.T)
    Kc -= np.diag(Kc.sum(1))
    return Kc, sol[:n], Z
