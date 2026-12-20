"""Geometry preprocessing.

* load each body, convert to metres, repair, optionally extrude open
  surfaces (mid-surface convention) into closed thin solids
* refine facets to a maximum edge length
* local wall thickness per facet (shape-diameter function, inward ray cone)
* body classification: thin shell / bulky / mixed
* convection patches (smooth regions classified as plane / cylinder / freeform)
* contact detection between bodies
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import trimesh

from .properties import get_material


# --------------------------------------------------------------------------- utils
class UnionFind:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, a):
        p = self.p
        root = a
        while p[root] != root:
            root = p[root]
        while p[a] != root:
            p[a], a = root, p[a]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra

    def labels(self):
        return np.array([self.find(i) for i in range(len(self.p))])


def weighted_quantile(x, w, q):
    o = np.argsort(x)
    x, w = x[o], w[o]
    c = np.cumsum(w) - 0.5 * w
    c /= w.sum()
    return np.interp(q, c, x)


def orthonormal_frame(n):
    """Two tangent vectors for each normal in n (N,3)."""
    a = np.where(np.abs(n[:, [0]]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    t1 = np.cross(n, a)
    t1 /= np.linalg.norm(t1, axis=1)[:, None]
    t2 = np.cross(n, t1)
    return t1, t2


class Open3DIntersector:
    """Embree ray casting through Open3D (used where the `embreex` wheel is not
    available, e.g. Apple-silicon Macs).  Same interface as trimesh's."""

    def __init__(self, mesh):
        import open3d as o3d
        self.o3d = o3d
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices, np.float32)),
                                 o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)))

    def _cast(self, origins, dirs):
        r = np.hstack([origins, dirs]).astype(np.float32)
        ans = self.scene.cast_rays(self.o3d.core.Tensor(r))
        t = ans["t_hit"].numpy().astype(float)
        tri = ans["primitive_ids"].numpy().astype(np.int64)
        miss = ~np.isfinite(t)
        tri[miss] = -1
        return tri, t

    def intersects_first(self, origins, dirs):
        return self._cast(np.asarray(origins), np.asarray(dirs))[0]

    def intersects_id(self, origins, dirs, multiple_hits=False, return_locations=True):
        origins, dirs = np.asarray(origins, float), np.asarray(dirs, float)
        tri, t = self._cast(origins, dirs)
        ray = np.where(tri >= 0)[0]
        loc = origins[ray] + dirs[ray] * t[ray][:, None]
        return tri[ray], ray, loc


RAY_BACKEND = None


def make_intersector(mesh):
    """Fastest available ray caster: embreex (trimesh) -> Open3D -> pure Python."""
    global RAY_BACKEND
    try:
        from trimesh.ray.ray_pyembree import RayMeshIntersector
        RAY_BACKEND = "embree (embreex)"
        return RayMeshIntersector(mesh)
    except Exception:
        pass
    try:
        RAY_BACKEND = "embree (open3d)"
        return Open3DIntersector(mesh)
    except Exception:
        pass
    import warnings
    warnings.warn("Neither embreex nor open3d is installed: using trimesh's pure-Python ray caster, "
                  "which is 100-1000x slower. Install one of them (see README).")
    from trimesh.ray.ray_triangle import RayMeshIntersector
    RAY_BACKEND = "trimesh (slow)"
    return RayMeshIntersector(mesh)


def first_hits(intersector, origins, dirs):
    """Return (triangle index or -1, distance or inf) of the first hit."""
    tri, ray, loc = intersector.intersects_id(origins, dirs, multiple_hits=False,
                                              return_locations=True)
    idx = np.full(len(origins), -1, int)
    dist = np.full(len(origins), np.inf)
    idx[ray] = tri
    dist[ray] = np.linalg.norm(loc - origins[ray], axis=1)
    return idx, dist


# --------------------------------------------------------------------------- bodies
def extrude_open_surface(mesh: trimesh.Trimesh, t: float) -> trimesh.Trimesh:
    """Turn an open surface (taken as the mid-surface) into a closed solid of
    thickness t by offsetting +-t/2 along vertex normals and stitching the
    boundary with side quads."""
    v, f = mesh.vertices, mesh.faces
    nv = len(v)
    # mitred offset: displacement d of each vertex with n_f . d = t/2 for every
    # adjacent face f (exact at folds; least squares otherwise)
    fn = mesh.face_normals
    d = np.zeros((nv, 3))
    vf = [[] for _ in range(nv)]
    for fi, tri in enumerate(f):
        for vi in tri:
            vf[vi].append(fi)
    for vi in range(nv):
        N = fn[vf[vi]]
        # merge near-parallel normals so the system is well conditioned
        keep = [N[0]]
        for x in N[1:]:
            if all(abs(x @ k) < 0.999 for k in keep):
                keep.append(x)
        N = np.array(keep)
        sol, *_ = np.linalg.lstsq(N, np.full(len(N), t / 2), rcond=None)
        if np.linalg.norm(sol) > 3 * t / 2:
            sol = sol / np.linalg.norm(sol) * 3 * t / 2
        d[vi] = sol
    top = v + d
    bot = v - d
    verts = np.vstack([top, bot])
    faces = [f, f[:, ::-1] + nv]
    # boundary directed edges: those whose sorted version occurs once
    edges = mesh.edges
    srt = np.sort(edges, axis=1)
    _, inv, cnt = np.unique(srt, axis=0, return_inverse=True, return_counts=True)
    bnd = edges[cnt[inv.ravel()] == 1]
    a, b = bnd[:, 0], bnd[:, 1]
    faces.append(np.column_stack([a, a + nv, b + nv]))
    faces.append(np.column_stack([a, b + nv, b]))
    out = trimesh.Trimesh(verts, np.vstack(faces), process=True)
    trimesh.repair.fix_normals(out)
    return out


@dataclass
class BodyGeom:
    name: str
    spec: object
    material: object
    material_user: bool
    emissivity: float
    emissivity_user: bool
    mesh: trimesh.Trimesh
    extruded: bool
    f0: int = 0                   # first face index in the scene
    method: str = "auto"          # resolved method
    sdf: np.ndarray | None = None
    sdf_partner: np.ndarray | None = None
    sdf_miss_frac: float = 0.0
    t_med: float = 0.0
    is_rim: np.ndarray | None = None
    klass: str = ""
    klass_info: dict = field(default_factory=dict)

    @property
    def nf(self):
        return len(self.mesh.faces)

    @property
    def faces(self):
        return np.arange(self.f0, self.f0 + self.nf)


def load_body(spec, scale, base_dir, facet_size=None):
    if isinstance(spec.mesh, trimesh.Trimesh):
        mesh = spec.mesh.copy()
    else:
        path = spec.mesh if os.path.isabs(spec.mesh) else os.path.join(base_dir, spec.mesh)
        mesh = trimesh.load(path, force="mesh")
    mesh = trimesh.Trimesh(mesh.vertices * scale, mesh.faces, process=True)
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    extruded = False
    if not mesh.is_watertight:
        if spec.thickness is None:
            raise ValueError(
                f"Body '{spec.name}' is not a closed (watertight) mesh. Either export a "
                f"closed solid or give 'thickness' so it can be treated as a shell "
                f"(the surface is taken as the mid-surface).")
        mesh = extrude_open_surface(mesh, spec.thickness)
        extruded = True
    else:
        trimesh.repair.fix_normals(mesh)
    if facet_size:
        v, f = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, max_edge=facet_size,
                                                max_iter=20)
        mesh = trimesh.Trimesh(v, f, process=True)
    mat, mat_user = get_material(spec.material)
    eps = spec.emissivity
    return BodyGeom(spec.name, spec, mat, mat_user, 0.9 if eps is None else float(eps),
                    eps is not None, mesh, extruded)


def shape_diameter(body: BodyGeom, cone_deg=15.0, nring=6):
    """Local wall thickness per facet: median distance of a cone of inward rays
    to the opposite wall.  The central ray's hit facet is kept for pairing the
    two skins of thin walls."""
    m = body.mesh
    n = m.face_normals
    c = m.triangles_center
    scale = np.linalg.norm(m.extents)
    o = c - n * 1e-6 * scale
    inter = make_intersector(m)
    idx0, d0 = first_hits(inter, o, -n)
    t1, t2 = orthonormal_frame(n)
    ds = [d0]
    ca, sa = np.cos(np.radians(cone_deg)), np.sin(np.radians(cone_deg))
    for k in range(nring):
        ph = 2 * np.pi * k / nring
        d = -n * ca + sa * (np.cos(ph) * t1 + np.sin(ph) * t2)
        _, dk = first_hits(inter, o, d)
        ds.append(dk * ca)  # project to normal direction
    D = np.vstack(ds)
    miss = ~np.isfinite(D)
    sdf = np.nanmedian(np.where(miss, np.nan, D), axis=0)
    body.sdf_miss_frac = float(np.mean(miss[0]))
    bad = ~np.isfinite(sdf)
    if bad.any():
        sdf[bad] = np.nanmedian(sdf) if np.isfinite(sdf).any() else scale
    body.sdf = sdf
    body.sdf_center = d0
    # a valid "opposite skin" partner: central ray agrees with the cone median
    # and hits a facet facing the other way
    ok = (idx0 >= 0) & np.isfinite(d0) & (d0 < 1.5 * sdf)
    ok[ok] &= np.einsum("ij,ij->i", n[ok], n[idx0[ok]]) < -0.8
    body.sdf_partner = np.where(ok, idx0, -1)  # local face index or -1


def classify_body(body: BodyGeom):
    a = body.mesh.area_faces
    sdf = body.sdf
    t_med = weighted_quantile(sdf, a, 0.5)
    size = np.sqrt(a.sum() / 2.0)
    rim = (sdf > 3.0 * t_med) | (body.sdf_center > 3.0 * t_med)
    nr = ~rim
    p10 = weighted_quantile(sdf[nr], a[nr], 0.10)
    p90 = weighted_quantile(sdf[nr], a[nr], 0.90)
    rim_frac = a[rim].sum() / a.sum()
    thin = t_med < 0.1 * size
    consistent = (p90 / max(p10, 1e-30) < 2.5) and rim_frac < 0.25
    if thin and consistent:
        k = "shell"
    elif thin or (p90 / max(p10, 1e-30) > 4.0):
        k = "mixed"
    else:
        k = "bulky"
    body.t_med, body.is_rim, body.klass = float(t_med), rim, k
    body.klass_info = dict(t_median=float(t_med), size=float(size), p10=float(p10),
                           p90=float(p90), rim_area_fraction=float(rim_frac))


# --------------------------------------------------------------------------- scene
@dataclass
class Patch:
    pid: int
    body: int
    faces: np.ndarray
    kind: str                     # plane | cylinder | freeform
    area: float
    normal: np.ndarray            # area-weighted mean outward normal
    perimeter: float
    axis: np.ndarray | None = None
    radius: float | None = None
    length: float | None = None
    max_dev_deg: float = 0.0


class Scene:
    def __init__(self, case):
        self.case = case
        sc = case.scale
        # first pass to get scene size for the default facet size
        raw = [load_body(b, sc, case.base_dir) for b in case.bodies]
        allv = np.vstack([b.mesh.vertices for b in raw])
        self.size = float(np.linalg.norm(allv.max(0) - allv.min(0)))
        self.facet_size = case.facet_size or self.size / 40.0
        self.bodies = [load_body(b, sc, case.base_dir, self.facet_size) for b in case.bodies]
        f0 = 0
        for b in self.bodies:
            b.f0 = f0
            f0 += b.nf
        V, F, FB = [], [], []
        voff = 0
        for i, b in enumerate(self.bodies):
            V.append(b.mesh.vertices)
            F.append(b.mesh.faces + voff)
            FB.append(np.full(b.nf, i))
            voff += len(b.mesh.vertices)
        self.mesh = trimesh.Trimesh(np.vstack(V), np.vstack(F), process=False)
        self.face_body = np.concatenate(FB)
        self.nf = len(self.mesh.faces)
        self.areas = self.mesh.area_faces.copy()
        self.normals = self.mesh.face_normals.copy()
        self.centroids = self.mesh.triangles_center.copy()
        self.body_names = np.array([b.name for b in self.bodies])
        self.face_body_name = self.body_names[self.face_body]
        self.intersector = make_intersector(self.mesh)
        self._adjacency()
        for b in self.bodies:
            shape_diameter(b)
            classify_body(b)
        self.hidden = np.zeros(self.nf, bool)
        self.contact_pairs = np.zeros((0, 2), int)
        self.contact_area = np.zeros(0)
        self.contact_h = np.zeros(0)

    # ------------------------------------------------------------ adjacency
    def _adjacency(self):
        A, E, ANG = [], [], []
        voff = 0
        for b in self.bodies:
            m = b.mesh
            A.append(m.face_adjacency + b.f0)
            E.append(m.face_adjacency_edges + voff)
            ANG.append(m.face_adjacency_angles)
            voff += len(m.vertices)
        self.adj = np.vstack(A) if A else np.zeros((0, 2), int)
        edges = np.vstack(E)
        self.adj_angle = np.concatenate(ANG)
        V = self.mesh.vertices
        p, q = V[edges[:, 0]], V[edges[:, 1]]
        self.adj_len = np.linalg.norm(p - q, axis=1)
        self.adj_mid = 0.5 * (p + q)

    def neighbours(self):
        """Facet adjacency, plus links between the facets of one shell column."""
        if not hasattr(self, "_nbr"):
            nbr = [[] for _ in range(self.nf)]
            for a, b in self.adj:
                nbr[a].append(b)
                nbr[b].append(a)
            if hasattr(self, "unit"):
                order = np.argsort(self.unit, kind="stable")
                u = self.unit[order]
                starts = np.flatnonzero(np.r_[True, u[1:] != u[:-1]])
                for k, st in enumerate(starts):
                    en = starts[k + 1] if k + 1 < len(starts) else len(u)
                    if en - st > 1:
                        grp = order[st:en]
                        for f in grp[1:]:
                            nbr[grp[0]].append(f)
                            nbr[f].append(grp[0])
            self._nbr = nbr
        return self._nbr

    def set_units(self, unit):
        self.unit = np.asarray(unit)
        if hasattr(self, "_nbr"):
            del self._nbr

    # ------------------------------------------------------------ patches
    def build_patches(self, smooth_deg=20.0):
        uf = UnionFind(self.nf)
        ok = self.adj_angle < np.radians(smooth_deg)
        for a, b in self.adj[ok]:
            uf.union(a, b)
        lab = uf.labels()
        patches = []
        for root in np.unique(lab):
            faces = np.where(lab == root)[0]
            patches.extend(self._classify_region(faces))
        for i, p in enumerate(patches):
            p.pid = i
        self.patches = patches
        self.face_patch = np.empty(self.nf, int)
        for p in patches:
            self.face_patch[p.faces] = p.pid
        self._perimeters()
        return patches

    def _mean_normal(self, faces):
        n = (self.normals[faces] * self.areas[faces, None]).sum(0)
        nn = np.linalg.norm(n)
        return n / nn if nn > 1e-12 else self.normals[faces[0]]

    def _classify_region(self, faces):
        n = self.normals[faces]
        a = self.areas[faces]
        m = self._mean_normal(faces)
        dev = np.degrees(np.arccos(np.clip(n @ m, -1, 1))).max()
        body = int(self.face_body[faces[0]])
        if dev < 10.0:
            return [Patch(-1, body, faces, "plane", a.sum(), m, 0.0, max_dev_deg=dev)]
        # cylinder test
        C = (n * a[:, None]).T @ n
        w, vec = np.linalg.eigh(C)
        axis = vec[:, 0]
        if np.abs(n @ axis).max() < np.sin(np.radians(10)) and len(faces) >= 12:
            t1, t2 = orthonormal_frame(axis[None, :])
            P = self.centroids[faces]
            x, y = P @ t1[0], P @ t2[0]
            # algebraic (Kasa) circle fit
            Am = np.column_stack([x, y, np.ones_like(x)])
            sol, *_ = np.linalg.lstsq(Am, x ** 2 + y ** 2, rcond=None)
            cx, cy = sol[0] / 2, sol[1] / 2
            R = np.sqrt(max(sol[2] + cx ** 2 + cy ** 2, 1e-30))
            r = np.hypot(x - cx, y - cy)
            resid = np.sqrt(np.average((r - R) ** 2, weights=a)) / R
            ang = np.sort(np.arctan2(y - cy, x - cx))
            gaps = np.diff(np.concatenate([ang, ang[:1] + 2 * np.pi]))
            coverage = 360.0 - np.degrees(gaps.max())
            if resid < 0.05 and coverage > 270.0:
                s = self.mesh.vertices[self.mesh.faces[faces]].reshape(-1, 3) @ axis
                return [Patch(-1, body, faces, "cylinder", a.sum(), m, 0.0, axis=axis,
                              radius=float(R), length=float(s.max() - s.min()),
                              max_dev_deg=dev)]
        # freeform: greedy split into chunks within 30 deg of their seed normal
        return self._split_by_normal(faces, 30.0)

    def _split_by_normal(self, faces, max_deg):
        nbr = self.neighbours()
        inset = set(faces.tolist())
        unassigned = set(faces.tolist())
        order = faces[np.argsort(-self.areas[faces])]
        cos_lim = np.cos(np.radians(max_deg))
        out = []
        body = int(self.face_body[faces[0]])
        for seed in order:
            if seed not in unassigned:
                continue
            ns = self.normals[seed]
            stack, chunk = [seed], []
            unassigned.discard(seed)
            while stack:
                f = stack.pop()
                chunk.append(f)
                for g in nbr[f]:
                    if g in unassigned and g in inset and self.normals[g] @ ns > cos_lim:
                        unassigned.discard(g)
                        stack.append(g)
            ch = np.array(chunk)
            m = self._mean_normal(ch)
            dev = np.degrees(np.arccos(np.clip(self.normals[ch] @ m, -1, 1))).max()
            out.append(Patch(-1, body, ch, "plane" if dev < 10 else "freeform",
                             self.areas[ch].sum(), m, 0.0, max_dev_deg=dev))
        return out

    def _perimeters(self):
        fp = self.face_patch
        a, b = self.adj[:, 0], self.adj[:, 1]
        cross = fp[a] != fp[b]
        per = np.zeros(len(self.patches))
        np.add.at(per, fp[a[cross]], self.adj_len[cross])
        np.add.at(per, fp[b[cross]], self.adj_len[cross])
        for p in self.patches:
            p.perimeter = float(per[p.pid])

    def extent(self, faces, direction):
        d = np.asarray(direction, float)
        d = d / max(np.linalg.norm(d), 1e-30)
        s = self.mesh.vertices[self.mesh.faces[faces]].reshape(-1, 3) @ d
        return float(s.max() - s.min())

    # ------------------------------------------------------------ contacts
    def detect_contacts(self, log):
        tol = max(1e-6 * self.size, 0.02 * self.facet_size)
        pairs, areas = [], []
        names = self.body_names
        for i, bi in enumerate(self.bodies):
            for j, bj in enumerate(self.bodies):
                if i == j:
                    continue
                lo, hi = bj.mesh.bounds
                fa = bi.faces
                c = self.centroids[fa]
                inside = np.all((c >= lo - tol) & (c <= hi + tol), axis=1)
                fa = fa[inside]
                if len(fa) == 0:
                    continue
                cp, dist, tri = trimesh.proximity.closest_point(bj.mesh, self.centroids[fa])
                g = tri + bj.f0
                ok = (dist < tol) & (np.einsum("ij,ij->i", self.normals[fa], self.normals[g]) < -0.95)
                if ok.any():
                    pairs.append(np.column_stack([fa[ok], g[ok]]))
                    areas.append(self.areas[fa[ok]])
        if not pairs:
            return
        P = np.vstack(pairs)
        A = np.concatenate(areas)
        self.hidden[P[:, 0]] = True
        # conductance lookup
        user = {}
        for c in self.case.contacts:
            a, b = c["bodies"]
            user[(a, b)] = user[(b, a)] = float(c["conductance"])
        h = np.zeros(len(P))
        bp = np.sort(np.column_stack([self.face_body[P[:, 0]], self.face_body[P[:, 1]]]), axis=1)
        for (i, j) in {tuple(x) for x in bp}:
            sel = (bp[:, 0] == i) & (bp[:, 1] == j)
            key = (names[i], names[j])
            area = 0.5 * A[sel].sum()
            scope = f"contact {names[i]} <-> {names[j]}"
            if key in user:
                h[sel] = user[key]
                log.add("contact", "contact conductance", scope, "USER", user[key], None,
                        f"user value, contact area {area:.4g} m^2")
            elif self.case.default_contact_conductance is not None:
                h[sel] = float(self.case.default_contact_conductance)
                log.add("contact", "contact conductance", scope, "USER", h[sel][0], None,
                        f"default_contact_conductance from case, area {area:.4g} m^2")
            else:
                h[sel] = 1000.0
                log.add("contact", "contact conductance", scope, "ASSUMED", 1000.0, None,
                        f"contact detected (area {area:.4g} m^2) but no conductance given; "
                        f"1000 W/m^2K assumed. Typical range 100-10000 W/m^2K; see "
                        f"sensitivity study. Specify under 'contacts'.")
        self.contact_pairs = P
        self.contact_area = A
        self.contact_h = h
