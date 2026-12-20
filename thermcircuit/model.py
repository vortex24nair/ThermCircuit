"""Build, solve, verify and refine the lumped thermal network."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import bem
from .case import Case
from .checks import CheckLog
from .clustering import (Partition, bisect, merge_matrix, node_extent, refine_to_size, seed_groups,
                         split_along)
from .convection import ConvectionModel
from .geometry import Scene
from .radiation import dominant_sigma, gebhart, node_view_factors, radiation_network, top_up, trace_facets


@dataclass
class Network:
    n: int
    I: np.ndarray            # linear conductor end nodes (i < j)
    J: np.ndarray
    G: np.ndarray            # W/K
    kind: np.ndarray         # conductor type labels
    R: np.ndarray            # radiative conductors (n x n), W/K^4
    Ramb: np.ndarray         # to radiation environment
    C: np.ndarray            # capacities, J/K
    Q: np.ndarray            # loads, W
    fixed: np.ndarray        # bool
    Tfix: np.ndarray
    area: np.ndarray         # exposed area per node
    centroid: np.ndarray


class ThermalModel:
    def __init__(self, case: Case, verbose=True, progress=None):
        self.case = case
        self.log = CheckLog()
        self.verbose = verbose
        self.progress = progress
        self.say("loading geometry, measuring wall thickness, finding patches and contacts")
        self.timing = {}
        t0 = time.perf_counter()
        self.scene = Scene(case)
        self.scene.build_patches()
        self.scene.detect_contacts(self.log)
        self.timing["geometry"] = time.perf_counter() - t0
        self.say(f"{self.scene.nf} facets, {len(self.scene.patches)} patches; tracing {case.rays:,} rays")
        t0 = time.perf_counter()
        self.rad = trace_facets(self.scene, case.rays, case.seed)
        self.timing["ray tracing"] = time.perf_counter() - t0
        from . import geometry as _g
        self.log.add("radiation", "ray-tracing backend", "scene",
                     "WARN" if "slow" in str(_g.RAY_BACKEND) else "PASS", None, None, str(_g.RAY_BACKEND))
        self.T_air, self.T_rad = case.air_temperature, case.T_rad
        s = self.scene
        self.node_size = case.initial_node_size or s.size / 6.0
        self.min_node_size = case.min_node_size or 2.5 * s.facet_size
        self._resolve_methods()
        self._face_props()
        self._build_units()
        self.scene.rim_face = self.rim_face
        from .clustering import selection_labels
        self.bc_face = selection_labels(self.scene, case) != 0
        self.conv = ConvectionModel(self.scene, case, self.rad)
        self._lumped_regions()
        if case.limits.changed():
            self.log.add("checks", "assumption-check limits changed", "scene", "USER", None, None,
                         ", ".join(f"{k} = {v:g}" for k, v in case.limits.changed().items()))
        self._loads_and_fixed()
        self._bem_cache, self._tet_cache, self._red_cache = {}, {}, {}
        self.part = Partition(s)
        self._set_partition(refine_to_size(s, seed_groups(s, case, self.methods), self.node_size,
                                           keep_bodies=self._lumped()))
        self.h_scale = np.ones(len(s.patches))
        self.contact_scale = 1.0
        self.eps_override = None

    def _edge_nodes(self):
        return np.array([self.rim_face[g].all() for g in self.part.nodes], bool)

    def _user_lumped_nodes(self, part=None):
        part = part or self.part
        lf = getattr(self, "lumped_face", None)
        out = np.zeros(part.n, bool)
        if lf is None or not (lf >= 0).any():
            return out
        for i, g in enumerate(part.nodes):
            out[i] = (lf[g] >= 0).all()
        return out

    def _lumped(self):
        return [i for i, m in enumerate(self.methods) if m == "lump"]

    def _set_partition(self, groups):
        """Set nodes; rim faces of shells join the node of an adjacent skin facet."""
        s = self.scene
        fn = np.full(s.nf, -1)
        for i, g in enumerate(groups):
            fn[g] = i
        rim = self.orphan & ~self.bc_face   # edge faces with a BC/load stay boundary nodes
        if rim.any():
            fn[rim] = -1
            # spread from skin nodes only (never from an edge-face BC node)
            src = (fn >= 0) & ~(self.rim_face & self.bc_face)
            a, b = s.adj[:, 0], s.adj[:, 1]
            for _ in range(100):
                m1 = (fn[a] < 0) & src[b]
                m2 = (fn[b] < 0) & src[a]
                if not (m1.any() or m2.any()):
                    break
                fn[a[m1]] = fn[b[m1]]
                fn[b[m2]] = fn[a[m2]]
                src[a[m1]] = True
                src[b[m2]] = True
            left = fn < 0
            if left.any():  # rim-only body: keep as its own node
                fn[left] = fn.max() + 1
        _, fn = np.unique(fn, return_inverse=True)
        lf = getattr(self, "lumped_face", None)
        if lf is not None and (lf >= 0).any():
            nxt = fn.max() + 1
            for k in np.unique(lf[lf >= 0]):
                for b in np.unique(s.face_body[lf == k]):
                    fn[(lf == k) & (s.face_body == b)] = nxt
                    nxt += 1
            _, fn = np.unique(fn, return_inverse=True)
        self.part.set_nodes([np.where(fn == i)[0] for i in range(fn.max() + 1)])

    def say(self, *a):
        if self.progress is not None:
            self.progress(" ".join(str(x) for x in a))
        if self.verbose:
            print("[thermcircuit]", *a, flush=True)

    # ------------------------------------------------------------------ setup
    def _resolve_methods(self):
        s, log = self.scene, self.log
        self.methods = []
        for b in s.bodies:
            info = b.klass_info
            log.add("geometry", "closed (watertight) surface", f"body {b.name}", "PASS", None, None,
                    "open surface extruded to a closed shell of the given thickness" if b.extruded else "")
            log.add("geometry", "inward rays find the opposite wall (mesh closed, normals outward)",
                    f"body {b.name}", "PASS" if b.sdf_miss_frac < self.case.limits.inward_ray_miss else "FAIL", b.sdf_miss_frac,
                    f"< {self.case.limits.inward_ray_miss:g}")
            auto = {"shell": "shell", "bulky": "lump", "mixed": "tet"}[b.klass]
            m = b.spec.method
            desc = (f"median wall thickness {info['t_median']:.4g} m, size {info['size']:.4g} m, "
                    f"thickness p10/p90 {info['p10']:.3g}/{info['p90']:.3g} m -> {b.klass}")
            if m == "auto":
                b.method = auto
                log.add("conduction", "body classification", f"body {b.name}", "PASS", None, None,
                        desc + f"; method '{auto}'")
            else:
                b.method = m
                st = "USER"
                msg = desc + f"; user method '{m}'"
                if m == "shell" and b.klass != "shell":
                    st = "WARN"
                    msg += " -- body is not a uniform thin wall; shell conduction will be inaccurate"
                log.add("conduction", "body classification", f"body {b.name}", st, None, None, msg)
            if b.method == "tet":
                try:
                    import tetgen  # noqa: F401
                except Exception:
                    b.method = "bem"
                    log.add("conduction", "tetgen available", f"body {b.name}", "WARN", None, None,
                            "tetgen not installed; BEM used instead")
            self.methods.append(b.method)

    def _face_props(self):
        s = self.scene
        nf = s.nf
        self.k_face = np.zeros(nf)
        self.rhocp_face = np.zeros(nf)
        self.tc_face = np.zeros(nf)
        self.rim_face = np.zeros(nf, bool)
        for b in s.bodies:
            f = b.faces
            self.k_face[f] = b.material.k
            self.rhocp_face[f] = b.material.rho * b.material.cp
            if b.spec.thickness is not None:
                tc = np.full(b.nf, b.spec.thickness / 2)
                t = b.spec.thickness
            else:
                # local thickness: direct distance to the paired opposite facet
                # where one exists (exact for walls), cone median otherwise
                thick = np.where(b.sdf_partner >= 0, b.sdf_center, np.minimum(b.sdf, 1.5 * b.t_med))
                tc = thick / 2
                t = b.t_med
            # rim (edge) faces of a two-skin shell: their material is already in
            # the two skins, so they get a negligible conduction thickness
            if b.method == "shell":
                tc = tc.copy()
                tc[b.is_rim] = 0.01 * t
                self.rim_face[f] = b.is_rim
            self.tc_face[f] = tc
            self.log.add("conduction", "material", f"body {b.name}", "USER" if b.material_user else "USER",
                         b.material.k, None,
                         f"{b.material.name}: k={b.material.k} W/mK, rho={b.material.rho}, cp={b.material.cp}; "
                         f"isotropic, temperature-independent")
            if b.spec.thickness is not None:
                self.log.add("conduction", "wall thickness", f"body {b.name}", "USER", b.spec.thickness, None, "")

    def _build_units(self):
        """Shell columns: a facet and the facet(s) on the opposite skin form one
        unit, so every shell node contains both skins of its wall region."""
        from .geometry import UnionFind
        s = self.scene
        uf = UnionFind(s.nf)
        paired = np.zeros(s.nf, bool)
        for b in s.bodies:
            if b.method != "shell":
                continue
            loc = np.where((b.sdf_partner >= 0) & ~b.is_rim)[0]
            for f, g in zip(loc + b.f0, b.sdf_partner[loc] + b.f0):
                if not self.rim_face[g]:
                    uf.union(f, g)
                    paired[f] = paired[g] = True
        unit = uf.labels()
        # guard against chains percolating across the wall
        lim = 5 * s.facet_size
        for u in np.unique(unit[paired]):
            g = np.where(unit == u)[0]
            if len(g) > 2:
                P = s.centroids[g]
                if (P.max(0) - P.min(0)).max() > lim:
                    unit[g] = g
                    paired[g] = False
        self.orphan = np.zeros(s.nf, bool)
        for bi, b in enumerate(s.bodies):
            if b.method == "shell":
                f = b.faces
                self.orphan[f] = self.rim_face[f] | ~paired[f]
        s.set_units(unit)

    def _lumped_regions(self):
        """User-declared isothermal regions: each becomes one node per body, is
        never split, and its isothermal assumption is not checked."""
        s = self.scene
        self.lumped_face = np.full(s.nf, -1)
        self.lumped_names = []
        for k, (reg, name) in enumerate(self.case.lumped):
            m = reg.select(s)
            if not m.any():
                raise ValueError(f"Lumped region '{name}' selects no facets")
            if hasattr(s, "unit"):   # keep shell columns (both skins) together
                m = np.isin(s.unit, np.unique(s.unit[m]))
            # edge (rim) faces of shells bordering the region belong to it
            # (only those whose nearest skin facet is inside the region)
            rim = self.rim_face
            if (rim & ~m).any() and (m & ~rim).any():
                from scipy.spatial import cKDTree
                skin = np.where(~rim)[0]
                _, j = cKDTree(s.centroids[skin]).query(s.centroids[rim])
                owner_in = np.zeros(s.nf, bool)
                owner_in[np.where(rim)[0]] = m[skin[j]] & (s.face_body[skin[j]] == s.face_body[rim])
                m |= owner_in
            self.lumped_face[m] = k
            self.lumped_names.append(name)
            bodies = sorted(set(s.face_body_name[m]))
            self.log.add("lumped", "isothermal region assumed by the user (not checked)",
                         f"lumped region {name} ({', '.join(bodies)})", "USER", s.areas[m].sum(), None,
                         f"{int(m.sum())} facets, {s.areas[m].sum():.4g} m^2 form one node per body")

    def _loads_and_fixed(self):
        s, case = self.scene, self.case
        self.Q_face = np.zeros(s.nf)
        for reg, P in case.loads:
            m = reg.select(s)
            if not m.any():
                raise ValueError(f"Load selection {reg} selects no facets")
            if reg.box_min is None:  # whole-body load: volumetric for shells, by area otherwise
                w = s.areas * np.where(self.tc_face > 0, self.tc_face, 1.0)
            else:                    # region: surface heat flux
                w = s.areas.copy()
            w = w * m
            self.Q_face += P * w / w.sum()
        self.eps_face = np.array([b.emissivity for b in s.bodies])[s.face_body]
        for reg, e in case.eps_overrides:
            m = reg.select(s)
            if not m.any():
                raise ValueError(f"Emissivity selection {reg} selects no facets")
            self.eps_face[m] = e
            self.log.add("radiation", "emissivity override (grey, diffuse)",
                         f"{int(m.sum())} facets ({', '.join(sorted(set(s.face_body_name[m])))})",
                         "USER", e, None, "")
        s.eps_face = self.eps_face
        self.fix_face = np.full(s.nf, np.nan)
        for reg, T in case.fixed:
            m = reg.select(s)
            if not m.any():
                raise ValueError(f"Fixed-temperature selection {reg} selects no facets")
            self.fix_face[m] = T
        for reg, P in case.loads:
            self.log.add("loads", "heat load", f"{reg.body or ''} {reg.box_min if reg.box_min is not None else ''}",
                         "USER", P, None, "uniform over the selection")

    # ------------------------------------------------------------------ conduction operators
    def _shell_edges(self):
        """Facet-level data for shell bodies: shared edges with in-plane
        normals (for coarse conductors) and two-skin through-thickness pairs."""
        if hasattr(self, "_se"):
            return self._se
        s = self.scene
        a, b = s.adj[:, 0], s.adj[:, 1]
        shell = np.array([m == "shell" for m in self.methods])
        ok = shell[s.face_body[a]]
        a, b = a[ok], b[ok]
        L, mid = s.adj_len[ok], s.adj_mid[ok]
        V = s.mesh.vertices
        # edge direction from the shared vertices
        ea = s.mesh.faces[a]
        te = np.zeros((len(a), 3))
        if len(a):
            fa = s.mesh.faces[a]
            fb = s.mesh.faces[b]
            shared = np.array([np.intersect1d(x, y)[:2] for x, y in zip(fa, fb)])
            te = V[shared[:, 1]] - V[shared[:, 0]]
            te /= np.linalg.norm(te, axis=1)[:, None]
        na = np.cross(s.normals[a], te)
        na *= np.sign(np.einsum("ij,ij->i", na, mid - s.centroids[a]))[:, None]
        nb = np.cross(s.normals[b], te)
        nb *= np.sign(np.einsum("ij,ij->i", nb, s.centroids[b] - mid))[:, None]
        tc = np.maximum(self.tc_face[a], self.tc_face[b])
        ta, tb, tg = [], [], []
        for bi, body in enumerate(s.bodies):
            if self.methods[bi] != "shell":
                continue
            loc = np.where((body.sdf_partner >= 0) & ~body.is_rim)[0]
            f = loc + body.f0
            g = body.sdf_partner[loc] + body.f0
            ta.append(f)
            tb.append(g)
            tg.append(0.5 * self.k_face[f] * s.areas[f] / np.maximum(self.tc_face[f], 1e-30))
        ta = np.concatenate(ta) if ta else np.zeros(0, int)
        tb = np.concatenate(tb) if tb else np.zeros(0, int)
        tg = np.concatenate(tg) if tg else np.zeros(0)
        self._se = dict(a=a, b=b, L=L, mid=mid, tc=tc, na=na, nb=nb, ta=ta, tb=tb, tg=tg)
        return self._se

    def _shell_tt(self, bi):
        """Through-thickness coupling for the fine shell model: every skin vertex
        is linked to the point exactly opposite it (barycentric on the facet the
        inward ray hits), G = k A_v / d, so no in-plane shortcut is created."""
        from trimesh.triangles import points_to_barycentric
        from .geometry import first_hits, make_intersector
        s = self.scene
        b = s.bodies[bi]
        m = b.mesh
        F = m.faces
        skin = ~b.is_rim
        nv = len(m.vertices)
        vn = np.zeros((nv, 3))
        va = np.zeros(nv)
        for k in range(3):
            np.add.at(vn, F[skin, k], m.face_normals[skin] * m.area_faces[skin, None])
            np.add.at(va, F[skin, k], m.area_faces[skin] / 3)
        ok = va > 0
        vn[ok] /= np.linalg.norm(vn[ok], axis=1)[:, None]
        v = np.where(ok)[0]
        inter = make_intersector(m)
        o = m.vertices[v] - vn[v] * 1e-6 * s.size
        hit, d = first_hits(inter, o, -vn[v])
        good = (hit >= 0) & np.isfinite(d)
        good[good] &= ~b.is_rim[hit[good]]
        good[good] &= d[good] < 1.5 * 2 * self.tc_face[b.f0 + hit[good]] + 1e-12
        v, hit, d = v[good], hit[good], d[good]
        P = o[good] - vn[v] * d[:, None]
        lam = points_to_barycentric(m.triangles[hit], P)
        lam = np.clip(lam, 0, 1)
        lam /= lam.sum(1, keepdims=True)
        G = 0.5 * b.material.k * va[v] / np.maximum(d, 1e-30)
        nl = len(v)
        rows = np.concatenate([np.arange(nl), np.repeat(np.arange(nl), 3)])
        cols = np.concatenate([v, F[hit].ravel()])
        vals = np.concatenate([np.ones(nl), -lam.ravel()])
        B = sp.csr_matrix((vals, (rows, cols)), shape=(nl, nv))
        return (B.T @ sp.diags(G) @ B).tocsr()

    def _shell_weights(self, bi):
        """Facet -> vertex weights of a shell body (rim faces act on the edge)."""
        if not hasattr(self, "_sw"):
            self._sw = {}
        if bi not in self._sw:
            W = self._face_weights()
            off, nu = self._fine_off[bi]
            b = self.scene.bodies[bi]
            self._sw[bi] = W[b.faces][:, off:off + nu].tocsr()
        return self._sw[bi]

    def _shell_reduce(self, bi, fn, nodes, part):
        s = self.scene
        b = s.bodies[bi]
        K = (self._shell_fem(bi) + self._shell_tt(bi)).tocsr()
        Wb = self._shell_weights(bi)                     # body facets x body vertices
        cl = np.searchsorted(nodes, fn[b.faces])
        A = s.areas[b.faces]
        An = np.bincount(cl, weights=A, minlength=len(nodes))
        Pf = sp.csr_matrix((A / An[cl], (np.arange(b.nf), cl)), shape=(b.nf, len(nodes)))
        P = (Wb.T @ Pf).tocsr()                          # vertices x nodes
        ul = self._user_lumped_nodes(part)[nodes]
        groups = [np.unique(Wb[np.where(cl == k)[0]].tocoo().col) for k in np.where(ul)[0]]
        from .clustering import reduce_avg_sparse
        Kc, _, _ = reduce_avg_sparse(K, P, groups)
        return Kc

    def _shell_fem(self, bi):
        """P1 (linear triangle) conduction stiffness on the surface of a shell
        body, thickness tc per facet.  Unknowns: body vertices."""
        s = self.scene
        b = s.bodies[bi]
        m = b.mesh
        P = m.triangles
        n = m.face_normals
        A = m.area_faces
        e0, e1, e2 = P[:, 2] - P[:, 1], P[:, 0] - P[:, 2], P[:, 1] - P[:, 0]
        gr = np.stack([np.cross(n, e0), np.cross(n, e1), np.cross(n, e2)], axis=1) / (2 * A)[:, None, None]
        kt = self.k_face[b.faces] * self.tc_face[b.faces] * A
        Ke = kt[:, None, None] * np.einsum("eid,ejd->eij", gr, gr)
        F = m.faces
        rows = np.repeat(F, 3, axis=1).ravel()
        cols = np.tile(F, (1, 3)).ravel()
        nv = len(m.vertices)
        return sp.csr_matrix((Ke.ravel(), (rows, cols)), shape=(nv, nv))

    def _bem(self, bi):
        if bi not in self._bem_cache:
            s = self.scene
            b = s.bodies[bi]
            f = b.faces
            if len(f) > 4000:
                self.log.add("conduction", "BEM size", f"body {b.name}", "WARN", len(f), "<= 4000",
                             "large dense BEM system; consider method 'tet' or a coarser facet_size")
            t0 = time.perf_counter()
            M, q = bem.surface_conductance(s.mesh.triangles[f], s.normals[f], s.areas[f], b.material.k)
            self.say(f"BEM {b.name}: {len(f)} elements, {time.perf_counter() - t0:.1f} s")
            st = "PASS" if q["solid_angle_err"] < 0.01 and q["asymmetry"] < 0.1 else "WARN"
            self.log.add("conduction", "BEM quadrature (solid-angle identity, symmetry of DtN)", f"body {b.name}",
                         st, max(q["solid_angle_err"], q["asymmetry"]), "< 0.01 / < 0.1",
                         f"solid-angle error {q['solid_angle_err']:.2e}, asymmetry {q['asymmetry']:.3f} "
                         f"(symmetrised)" + ("" if st == "PASS" else "; refine facet_size"))
            self._bem_cache[bi] = M
        return self._bem_cache[bi]

    def _tet(self, bi):
        if bi not in self._tet_cache:
            from .tetfem import TetBody
            s = self.scene
            b = s.bodies[bi]
            t0 = time.perf_counter()
            tb = TetBody(s, b, b.material.k, b.material.rho, b.material.cp)
            self.say(f"tet mesh {b.name}: {tb.n_tets} tets, {len(tb.nodes)} vertices, "
                     f"{time.perf_counter() - t0:.1f} s")
            vol_err = abs(tb.vol.sum() - b.mesh.volume) / b.mesh.volume
            self.log.add("conduction", "tet mesh volume = surface mesh volume", f"body {b.name}",
                         "PASS" if vol_err < 1e-3 else "WARN", vol_err, "< 1e-3")
            self.log.add("conduction", "tet mesh keeps the surface vertices", f"body {b.name}",
                         "PASS" if tb.vmap_err < 1e-3 else "WARN", tb.vmap_err, "< 1e-3 facet sizes")
            self._tet_cache[bi] = tb
        return self._tet_cache[bi]

    # ------------------------------------------------------------------ coarse network
    def assemble(self, part=None, with_checks=False):
        s = self.scene
        part = part or self.part
        n = part.n
        fn = part.face_node
        A_all = s.areas
        exp = ~s.hidden
        nb = part.node_body()
        cen = np.zeros((n, 3))
        np.add.at(cen, fn, s.centroids * A_all[:, None])
        Anode_all = np.bincount(fn, weights=A_all, minlength=n)
        cen /= Anode_all[:, None]
        I, J, G, K = [], [], [], []

        def add(i, j, g, kind):
            # reduced solid matrices may hold small negative couplings between
            # non-adjacent nodes; they are part of the exact reduction
            m = (i != j) & ((g > 0) | ((g != 0) & (kind in ("BEM solid", "tet solid", "shell solid"))))
            I.append(i[m]); J.append(j[m]); G.append(g[m]); K.append(np.full(m.sum(), kind))

        # shells: average-constrained reduction of the shell finite-element model
        # (both skins, through-thickness coupling) -- exact for node averages,
        # valid for any node shape
        for bi, body in enumerate(s.bodies):
            if self.methods[bi] != "shell":
                continue
            nodes = np.unique(fn[body.faces])
            key = ("shell", bi, fn[body.faces].tobytes())
            if key not in self._red_cache:
                if len(self._red_cache) > 16:
                    self._red_cache.clear()
                self._red_cache[key] = self._shell_reduce(bi, fn, nodes, part)
            Kc = self._red_cache[key]
            iu, ju = np.triu_indices(len(nodes), 1)
            add(nodes[iu], nodes[ju], -Kc[iu, ju], "shell solid")
        # contacts
        if len(s.contact_pairs):
            f, g = s.contact_pairs[:, 0], s.contact_pairs[:, 1]
            i, j = fn[f], fn[g]
            add(np.minimum(i, j), np.maximum(i, j),
                0.5 * s.contact_h * s.contact_area * self.contact_scale, "contact")
        C = np.zeros(n)
        shell_f = np.isin(s.face_body, [i for i, m in enumerate(self.methods) if m == "shell"])
        np.add.at(C, fn[shell_f], (self.rhocp_face * A_all * self.tc_face)[shell_f])
        for bi, body in enumerate(s.bodies):
            m = self.methods[bi]
            nodes = np.unique(fn[body.faces])
            rc = body.material.rho * body.material.cp
            if m == "lump":
                C[nodes] += rc * body.mesh.volume
            elif m == "bem":
                M = self._bem(bi)
                cl = np.searchsorted(nodes, fn[body.faces])
                key = ("bem", bi, cl.tobytes())
                if key not in self._red_cache:
                    Af = A_all[body.faces]
                    P = np.zeros((body.nf, len(nodes)))
                    P[np.arange(body.nf), cl] = Af / np.bincount(cl, weights=Af)[cl]
                    if len(self._red_cache) > 16:
                        self._red_cache.clear()
                    self._red_cache[key] = bem.reduce_avg(M, P)
                Kc = self._red_cache[key]
                iu, ju = np.triu_indices(len(nodes), 1)
                add(nodes[iu], nodes[ju], -Kc[iu, ju], "BEM solid")
                C[nodes] += rc * body.mesh.volume * Anode_all[nodes] / A_all[body.faces].sum()
            elif m == "tet":
                tb = self._tet(bi)
                key = ("tet", bi, fn[body.faces].tobytes())
                if key not in self._red_cache:
                    if len(self._red_cache) > 16:
                        self._red_cache.clear()
                    ul = set(nodes[self._user_lumped_nodes(part)[nodes]].tolist())
                    self._red_cache[key] = tb.coarse(fn, nodes, lumped=ul)
                Kc, cap = self._red_cache[key]
                iu, ju = np.triu_indices(len(nodes), 1)
                add(nodes[iu], nodes[ju], -Kc[iu, ju], "tet solid")
                C[nodes] += cap
        I = np.concatenate(I) if I else np.zeros(0, int)
        J = np.concatenate(J) if J else np.zeros(0, int)
        G = np.concatenate(G) if G else np.zeros(0)
        K = np.concatenate(K) if K else np.zeros(0, str)
        # merge duplicates per kind
        if len(I):
            key = np.char.add(np.char.add(I.astype(str), "_"), np.char.add(J.astype(str), np.char.add("_", K)))
            uk, idx, inv = np.unique(key, return_index=True, return_inverse=True)
            G = np.bincount(inv, weights=G)
            I, J, K = I[idx], J[idx], K[idx]
        # radiation
        rn = radiation_network(s, part, self.rad, self.log, check=with_checks, limits=self.case.limits)
        if self.eps_override is not None:
            eps = rn["eps"].copy()
            for b, e in self.eps_override.items():
                eps[nb == int(b)] = e
            Rm, Ramb, _ = gebhart(rn["F"], rn["Famb"], eps, rn["A"])
            np.fill_diagonal(Rm, 0)
            rn["R"], rn["Ramb"] = 0.5 * (Rm + Rm.T), Ramb
        Q = np.bincount(fn, weights=self.Q_face, minlength=n)
        fixed = np.zeros(n, bool)
        Tfix = np.zeros(n)
        ff = ~np.isnan(self.fix_face)
        if ff.any():
            fixed[np.unique(fn[ff])] = True
            Tfix[fn[ff]] = self.fix_face[ff]
        Aexp = np.bincount(fn, weights=A_all * exp, minlength=n)
        self._rad_last = rn
        return Network(n, I, J, G, K, rn["R"], rn["Ramb"], C, Q, fixed, Tfix, Aexp, cen)

    # ------------------------------------------------------------------ convection
    def patch_T(self, T_node, part=None):
        part = part or self.part
        s = self.scene
        Tf = T_node[part.face_node]
        w = s.areas * (~s.hidden)
        num = np.bincount(s.face_patch, weights=w * Tf, minlength=len(s.patches))
        den = np.bincount(s.face_patch, weights=w, minlength=len(s.patches))
        return np.where(den > 0, num / np.maximum(den, 1e-300), self.T_air)

    def conv_G(self, T_node, part=None, record=False):
        part = part or self.part
        s = self.scene
        hf, hp, infos = self.conv.face_h(self.patch_T(T_node, part), self.log if record else None)
        hf = hf * self.h_scale[s.face_patch]
        Gc = np.bincount(part.face_node, weights=hf * s.areas, minlength=part.n)
        return Gc, hf

    # ------------------------------------------------------------------ solvers
    def _residual_jac(self, net, T, Gc):
        n = net.n
        Lap = sp.coo_matrix((np.concatenate([net.G, net.G]),
                             (np.concatenate([net.I, net.J]), np.concatenate([net.J, net.I]))),
                            shape=(n, n)).toarray()
        Lap -= np.diag(Lap.sum(1))          # Lap @ T = sum_j G_ij (T_j - T_i)
        T3, T4 = T ** 3, T ** 4
        Rs = net.R.sum(1)
        r = net.Q + Lap @ T + net.R @ T4 - Rs * T4 + net.Ramb * (self.T_rad ** 4 - T4) + Gc * (self.T_air - T)
        Jm = Lap + 4 * net.R * T3[None, :]
        Jm[np.diag_indices(n)] -= 4 * T3 * (Rs + net.Ramb) + Gc
        return r, Jm

    def solve_steady(self, net, T0=None, part=None, record=False, tol=1e-6, maxit=200):
        part = part or self.part
        n = net.n
        T = np.full(n, self.T_air + 1.0) if T0 is None else T0.copy()
        T[net.fixed] = net.Tfix[net.fixed]
        free = ~net.fixed
        Gc, _ = self.conv_G(T, part)

        def newton(T, Gc):
            if not free.any():
                return T
            for it in range(50):
                r, Jm = self._residual_jac(net, T, Gc)
                try:
                    dT = np.linalg.solve(Jm[np.ix_(free, free)], -r[free])
                except np.linalg.LinAlgError:
                    raise RuntimeError("Network is singular: some nodes have no path to the environment or "
                                       "a fixed temperature (no convection, zero emissivity, no contact).")
                step = np.clip(dT, -50, 50)
                T[free] += step
                T = np.maximum(T, 1.0)
                if np.abs(step).max() < tol:
                    break
            return T

        for outer in range(maxit):
            Told = T.copy()
            T = newton(T, Gc)
            Gc_new, _ = self.conv_G(T, part)
            dG = np.abs(Gc_new - Gc).max() / max(np.abs(Gc_new).max(), 1e-30)
            Gc = 0.5 * Gc + 0.5 * Gc_new
            if np.abs(T - Told).max() < 1e-4 and dG < 1e-4 and outer > 0:
                break
        # final pass with h evaluated at the converged temperatures
        Gc, hf = self.conv_G(T, part, record=record)
        T = newton(T, Gc)
        r, _ = self._residual_jac(net, T, Gc)
        # energy balance
        Qin = net.Q.sum()
        Qconv = (Gc * (T - self.T_air)).sum()
        Qrad = (net.Ramb * (T ** 4 - self.T_rad ** 4)).sum()
        Qfix = -r[net.fixed].sum()
        bal = Qin - Qconv - Qrad + Qfix
        scale = max(abs(Qin), abs(Qconv), abs(Qrad), abs(Qfix), 1e-12)
        self.last_balance = dict(load=Qin, convection=Qconv, radiation_to_env=Qrad, from_fixed=Qfix,
                                 residual=bal, rel=abs(bal) / scale, outer_iterations=outer + 1)
        return T, Gc, hf

    def solve_transient(self, net, t_end, dt, T0=None, Q_of_t=None, save_every=1):
        """Backward Euler with Newton; h re-evaluated every step."""
        n = net.n
        T = np.full(n, self.T_air) if T0 is None else np.asarray(T0, float).copy()
        if np.isscalar(T0):
            T = np.full(n, float(T0))
        T[net.fixed] = net.Tfix[net.fixed]
        free = ~net.fixed
        if not free.any():
            return np.array([0.0, t_end]), np.array([T, T])
        if (net.C[free] <= 0).any():
            raise RuntimeError("zero capacity node")
        times, hist = [0.0], [T.copy()]
        t = 0.0
        step = 0
        Q0 = net.Q.copy()
        while t < t_end - 1e-12:
            h = min(dt, t_end - t)
            Gc, _ = self.conv_G(T, self.part)
            if Q_of_t is not None:
                net.Q = Q_of_t(t + h, Q0)
            Tn = T.copy()
            for it in range(30):
                r, Jm = self._residual_jac(net, Tn, Gc)
                res = (net.C * (Tn - T) / h - r)[free]
                Jf = (np.diag(net.C / h) - Jm)[np.ix_(free, free)]
                d = np.linalg.solve(Jf, -res)
                Tn[free] += d
                if np.abs(d).max() < 1e-7:
                    break
            T = Tn
            t += h
            step += 1
            if step % save_every == 0 or t >= t_end - 1e-12:
                times.append(t)
                hist.append(T.copy())
        net.Q = Q0
        self._transient_check(net, T, dt, t_end)
        return np.array(times), np.array(hist)

    def _transient_check(self, net, T, dt, t_end):
        """A lumped node is only valid in a transient once heat has had time to
        spread across it: internal diffusion time L^2/alpha must be short
        compared with the time step (detail below it is not resolved) and very
        short compared with the simulated period."""
        s = self.scene
        self.log.clear_category("transient")
        td = np.zeros(net.n)
        for i, g in enumerate(self.part.nodes):
            bi = s.face_body[g[0]]
            b = s.bodies[bi]
            if self.methods[bi] == "lump":
                Lc = b.mesh.volume / b.mesh.area
            elif self.methods[bi] == "shell":
                Lc = node_extent(s, g) / 2
            else:
                Lc = node_extent(s, g) / 2
            td[i] = Lc ** 2 / b.material.alpha
        free = ~net.fixed
        worst = float(td[free].max(initial=0))
        st = "PASS" if worst <= dt else ("WARN" if worst <= 0.1 * t_end else "FAIL")
        self.log.add("transient", "node diffusion time L^2/alpha vs time step and period", "all non-fixed nodes",
                     st, worst, f"<= dt = {dt:g} s",
                     "" if st == "PASS" else f"{int((td[free] > dt).sum())} nodes need longer than one step to "
                     "equalise internally: results faster than ~{:.3g} s are not resolved".format(worst)
                     + ("; refine nodes for this transient" if st == "FAIL" else ""))

    # ------------------------------------------------------------------ fine verification model
    def _face_weights(self):
        """Facet temperature = Wf @ x (fine unknowns)."""
        s = self.scene
        rows, cols, vals = [], [], []
        off = 0
        self._fine_off = []
        for bi, b in enumerate(s.bodies):
            m = self.methods[bi]
            f = b.faces
            if m == "shell":
                F = b.mesh.faces
                rim = b.is_rim
                rr = np.repeat(f[~rim], 3)
                cc = F[~rim].ravel()
                vv = np.full(len(cc), 1 / 3)
                if rim.any():
                    # rim (edge) faces act on the shell edge: map them to the
                    # nearest vertices of the two skins
                    from scipy.spatial import cKDTree
                    skin_v = np.unique(F[~rim])
                    tree = cKDTree(b.mesh.vertices[skin_v])
                    _, j = tree.query(b.mesh.vertices[F[rim]].reshape(-1, 3))
                    rr = np.concatenate([rr, np.repeat(f[rim], 3)])
                    cc = np.concatenate([cc, skin_v[j]])
                    vv = np.concatenate([vv, np.full(len(j), 1 / 3)])
                rows.append(rr); cols.append(off + cc); vals.append(vv)
                nunk = len(b.mesh.vertices)
            elif m == "bem":
                rows.append(f); cols.append(off + np.arange(b.nf)); vals.append(np.ones(b.nf))
                nunk = b.nf
            elif m == "lump":
                rows.append(f); cols.append(np.full(b.nf, off)); vals.append(np.ones(b.nf))
                nunk = 1
            else:
                tb = self._tet(bi)
                W = tb.face_weights(s.nf).tocoo()
                rows.append(W.row); cols.append(W.col + off); vals.append(W.data)
                nunk = len(tb.nodes)
            self._fine_off.append((off, nunk))
            off += nunk
        self._nfine = off
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(s.nf, off))

    def fine_solve(self, net, T_node, hf):
        """Facet-resolution linear model with the coarse h and linearised radiation.
        Returns facet temperatures."""
        s = self.scene
        part = self.part
        fn = part.face_node
        nf, n = s.nf, part.n
        Wf = self._face_weights()
        N = self._nfine
        # facet-level conduction Laplacians (shell edges, through-thickness, contacts, BEM)
        ia, ib, g = [np.zeros(0, int)], [np.zeros(0, int)], [np.zeros(0)]
        if len(s.contact_pairs):
            ia.append(s.contact_pairs[:, 0]); ib.append(s.contact_pairs[:, 1])
            g.append(0.5 * s.contact_h * s.contact_area * self.contact_scale)
        ia, ib, g = np.concatenate(ia), np.concatenate(ib), np.concatenate(g)
        Lf = sp.coo_matrix((np.concatenate([-g, -g, g, g]),
                            (np.concatenate([ia, ib, ia, ib]), np.concatenate([ib, ia, ia, ib]))),
                           shape=(nf, nf)).tocsr()
        Kx = Wf.T @ Lf @ Wf
        for bi, b in enumerate(s.bodies):
            off, nu = self._fine_off[bi]
            if self.methods[bi] == "shell":
                K = (self._shell_fem(bi) + self._shell_tt(bi)).tocoo()
                Kx = Kx + sp.csr_matrix((K.data, (K.row + off, K.col + off)), shape=(N, N))
            elif self.methods[bi] == "bem":
                M = self._bem(bi)
                r, c = np.meshgrid(np.arange(nu) + off, np.arange(nu) + off, indexing="ij")
                Kx = Kx + sp.csr_matrix((M.ravel(), (r.ravel(), c.ravel())), shape=(N, N))
            elif self.methods[bi] == "tet":
                K = self._tet(bi).K.tocoo()
                Kx = Kx + sp.csr_matrix((K.data, (K.row + off, K.col + off)), shape=(N, N))
        # user-lumped regions are isothermal in the fine model too
        ul = self._user_lumped_nodes()
        if ul.any():
            groups = []
            Wc = Wf.tocsr()
            for i in np.where(ul)[0]:
                groups.append(np.unique(Wc[part.nodes[i]].tocoo().col))
            Z = merge_matrix(N, groups)
            Wf = (Wf @ Z).tocsr()
            Kx = (Z.T @ Kx @ Z).tocsr()
            N = Z.shape[1]
        # radiation linearised at the coarse solution
        T = T_node
        R, Ramb = net.R, net.Ramb
        g_ij = R * (T[:, None] ** 2 + T[None, :] ** 2) * (T[:, None] + T[None, :])
        g_amb = Ramb * (T ** 2 + self.T_rad ** 2) * (T + self.T_rad)
        g_tot = g_ij.sum(1) + g_amb
        exp = ~s.hidden
        Aexp = net.area
        a_f = np.where(exp & (Aexp[fn] > 0), s.areas / np.maximum(Aexp[fn], 1e-300), 0.0)
        hA = hf * s.areas
        diag_f = hA + a_f * g_tot[fn]
        # unknowns: x (N), Tbar (n), S (n)
        Ntot = N + 2 * n
        Wt = Wf.T.tocsr()
        A11 = Kx + Wt @ sp.diags(diag_f) @ Wf
        Pf_S = sp.csr_matrix((-a_f, (np.arange(nf), fn)), shape=(nf, n))   # facet -> S coupling
        A13 = Wt @ Pf_S
        rhs_f = hA * self.T_air + a_f * g_amb[fn] * self.T_rad + self.Q_face
        b1 = Wt @ rhs_f
        # Tbar_j - sum_f (A_f/A_j) T_f = 0
        w = np.where(exp, s.areas / np.maximum(Aexp[fn], 1e-300), 0.0)
        Pbar = sp.csr_matrix((w, (fn, np.arange(nf))), shape=(n, nf))
        A21 = -(Pbar @ Wf)
        A22 = sp.eye(n)
        # S_i - sum_j g_ij Tbar_j = 0
        A32 = -sp.csr_matrix(g_ij)
        A33 = sp.eye(n)
        Z = None
        Aall = sp.bmat([[A11, Z, A13], [A21, A22, Z], [Z, A32, A33]], format="csr")
        ball = np.concatenate([b1, np.zeros(2 * n)])
        # Dirichlet: unknowns touched by fixed facets
        ff = ~np.isnan(self.fix_face)
        if ff.any():
            Wc = Wf[ff].tocoo()
            fx = np.unique(Wc.col)
            Tv = np.zeros(N)
            cnt = np.zeros(N)
            np.add.at(Tv, Wc.col, self.fix_face[ff][Wc.row])
            np.add.at(cnt, Wc.col, 1)
            Tv = Tv[fx] / cnt[fx]
            mask = np.zeros(Ntot, bool)
            mask[fx] = True
            Aall = Aall.tolil()
            for k, v in zip(fx, Tv):
                Aall.rows[k] = [k]
                Aall.data[k] = [1.0]
                ball[k] = v
            Aall = Aall.tocsr()
        x = spla.spsolve(Aall.tocsc(), ball)
        return np.asarray(Wf @ x[:N]).ravel()

    # ------------------------------------------------------------------ refinement loop
    def run(self, max_iterations=None):
        case, s = self.case, self.scene
        maxit = case.max_iterations if max_iterations is None else max_iterations
        T = None
        prev_fn = None
        self.history = []
        for it in range(maxit + 1):
            t0 = time.perf_counter()
            net = self.assemble()
            t_asm = time.perf_counter() - t0
            t0 = time.perf_counter()
            T0 = None if T is None else self._map_T(prev_fn, T)
            T, Gc, hf = self.solve_steady(net, T0=T0)
            t_solve = time.perf_counter() - t0
            t0 = time.perf_counter()
            Tfine = self.fine_solve(net, T, hf)
            t_fine = time.perf_counter() - t0
            stats = self._node_stats(T, Tfine)
            rng = max(Tfine.max(), T.max()) - min(Tfine.min(), T.min(), self.T_air)
            tol = max(case.tolerance_K, case.tolerance_rel * rng)
            # lumping errors are spread over a region, so once any node exceeds the
            # tolerance every node above half of it is refined
            ul = self._user_lumped_nodes()
            stats["spread"][ul] = 0.0
            stats["mismatch"][ul] = 0.0
            stats["spread"][self._edge_nodes()] = 0.0   # shell-edge BC nodes are never split
            mm = stats["mismatch"]
            bad = (stats["spread"] > tol) | (mm > tol)
            if (mm > tol).any():
                bad |= mm > 0.5 * tol
            # lumped bodies: Biot check -> upgrade method
            upgraded = self._biot_upgrade(net, T, Gc)
            self.history.append(dict(iteration=it, nodes=net.n, Tmax=float(T.max()),
                                     max_spread=float(stats["spread"].max()),
                                     max_mismatch=float(stats["mismatch"].max()), tol=tol,
                                     n_bad=int(bad.sum()), t_assemble=t_asm, t_solve=t_solve,
                                     t_fine=t_fine))
            self.say(f"iter {it}: {net.n} nodes, Tmax {T.max():.2f} K, max node spread "
                     f"{stats['spread'].max():.2f} K, max coarse/fine mismatch {stats['mismatch'].max():.2f} K "
                     f"(tol {tol:.2f} K), solve {t_solve * 1e3:.0f} ms")
            if it == maxit:
                break
            new_groups, nsplit = [], 0
            for i, g in enumerate(self.part.nodes):
                b = s.face_body[g[0]]
                part_free = np.isnan(self.fix_face[g]).any() and not self.rim_face[g].all()
                if (bad[i] and self.methods[b] != "lump" and part_free and len(g) >= 8
                        and node_extent(s, g) > self.min_node_size and net.n + nsplit < case.max_nodes):
                    parts = self._split(g, Tfine, stats["spread"][i], tol)
                    new_groups.extend(parts)
                    nsplit += len(parts) - 1
                else:
                    new_groups.append(g)
            if upgraded:
                new_groups = [g for g in new_groups if s.face_body[g[0]] not in upgraded]
                ug = seed_groups(s, case, self.methods)
                ug = [g for g in ug if s.face_body[g[0]] in upgraded]
                new_groups += refine_to_size(s, ug, self.node_size, keep_bodies=self._lumped())
            if nsplit == 0 and not upgraded:
                break
            prev_fn = self.part.face_node.copy()
            self._set_partition(new_groups)
        # adaptive ray top-up for nodes whose dominant view factors are noisy
        t0 = time.perf_counter()
        for _ in range(3):
            rel = dominant_sigma(s, self.part, self.rad)
            ms = case.limits.mc_sigma
            need = rel > 0.8 * ms
            if not need.any() or self.rad["total"] > 4 * case.rays:
                break
            factor = np.clip((rel / (0.6 * ms)) ** 2, 1, 50)
            fac_face = np.where(need[self.part.face_node], factor[self.part.face_node], 1.0)
            extra = np.round(self.rad["nrays"] * (fac_face - 1)).astype(int)
            extra[s.hidden] = 0
            budget = 4 * case.rays - self.rad["total"]
            if extra.sum() > budget:
                extra = np.floor(extra * budget / extra.sum()).astype(int)
            self.say(f"ray top-up: {int(need.sum())} nodes, {int(extra.sum()):,} extra rays")
            top_up(s, self.rad, extra)
        self.timing["ray top-up"] = time.perf_counter() - t0
        # final results with full checks
        self.net = self.assemble(with_checks=True)
        self.T, self.Gc, self.hf = self.solve_steady(self.net, T0=T, record=True)
        self.Tfine = self.fine_solve(self.net, self.T, self.hf)
        self.stats = self._node_stats(self.T, self.Tfine)
        ul = self._user_lumped_nodes()
        self.stats["unchecked_spread"] = np.where(ul, self.stats["spread"], 0.0)
        self.stats["spread"][ul] = 0.0
        self.stats["mismatch"][ul] = 0.0
        self.stats["spread"][self._edge_nodes()] = 0.0
        self.stats["user_lumped"] = ul
        self._final_checks(tol)
        return self.T

    def _split(self, g, Tfine, spread, tol):
        """Split a node across its fitted temperature gradient into
        ceil(spread / tol) slabs (2..4); principal-axis bisection otherwise."""
        s = self.scene
        c = s.centroids[g]
        w = s.areas[g]
        mu = np.average(c, axis=0, weights=w)
        X = np.column_stack([np.ones(len(g)), c - mu]) * np.sqrt(w)[:, None]
        coef, *_ = np.linalg.lstsq(X, Tfine[g] * np.sqrt(w), rcond=None)
        grad = coef[1:]
        m = int(np.clip(np.ceil(spread / max(tol, 1e-12)), 2, 4))
        if np.linalg.norm(grad) * node_extent(s, g) > 0.5 * tol:
            parts = split_along(s, g, grad, m)
            if len(parts) > 1:
                return parts
        return bisect(s, g)

    def _map_T(self, fn_old, T_old):
        """Area-weighted transfer of node temperatures to the current partition."""
        Tf = T_old[fn_old]
        num = np.bincount(self.part.face_node, weights=Tf * self.scene.areas, minlength=self.part.n)
        den = np.bincount(self.part.face_node, weights=self.scene.areas, minlength=self.part.n)
        return num / den

    def _node_stats(self, T, Tfine):
        s = self.scene
        n = self.part.n
        spread = np.zeros(n)
        mean = np.zeros(n)
        for i, g in enumerate(self.part.nodes):
            t = Tfine[g]
            w = s.areas[g]
            mean[i] = np.average(t, weights=w)
            if len(g) > 2:
                o = np.argsort(t)
                c = np.cumsum(w[o]) / w.sum()
                spread[i] = np.interp(0.98, c, t[o]) - np.interp(0.02, c, t[o])
        return dict(spread=spread, mismatch=np.abs(T - mean), fine_mean=mean)

    def _biot_upgrade(self, net, T, Gc, record=False):
        s = self.scene
        upgraded = set()
        if record:
            self.log.clear_category("biot")
        for bi, b in enumerate(s.bodies):
            if self.methods[bi] != "lump":
                continue
            i = int(self.part.face_node[b.faces[0]])
            Gext = Gc[i] + 4 * T[i] ** 3 * (net.R[i].sum() + net.Ramb[i])
            Gext += net.G[(net.I == i) | (net.J == i)].sum()
            Aexp = max(net.area[i], 1e-30)
            Lc = b.mesh.volume / b.mesh.area
            Bi = Gext / b.mesh.area * Lc / b.material.k
            if record:
                lb = self.case.limits.biot_lumped
                if b.spec.assume_lumped:
                    self.log.add("biot", "lumped body: Biot number Bi = h_eff (V/A) / k", f"body {b.name}", "USER",
                                 Bi, f"< {lb:g}", "isothermal body assumed by the user; not checked "
                                 f"(would be {'PASS' if Bi < lb else 'FAIL'})")
                    continue
                st = "PASS" if Bi < lb else "FAIL"
                self.log.add("biot", "lumped body: Biot number Bi = h_eff (V/A) / k", f"body {b.name}", st,
                             Bi, f"< {lb:g}", "" if st == "PASS" else "internal gradients not negligible; use "
                             "method tet/bem (auto mode upgrades automatically)")
            elif Bi >= self.case.limits.biot_lumped and b.spec.method == "auto" and not b.spec.assume_lumped:
                self.methods[bi] = "tet"
                b.method = "tet"
                self.log.add("conduction", "lumped body failed Biot check -> upgraded", f"body {b.name}",
                             "PASS", Bi, f"< {self.case.limits.biot_lumped:g}", "switched to tet-mesh conduction")
                try:
                    import tetgen  # noqa: F401
                except Exception:
                    self.methods[bi] = b.method = "bem"
                upgraded.add(bi)
        return upgraded

    def _final_checks(self, tol):
        s, net, log = self.scene, self.net, self.log
        st = self.stats
        log.clear_category("discretisation", "solver")
        worst_sp = float(st["spread"].max())
        worst_mm = float(st["mismatch"].max())
        log.add("discretisation", "isothermal node (temperature spread inside node, fine model)", "all nodes",
                "PASS" if worst_sp <= tol else "WARN", worst_sp, f"<= {tol:.3g} K",
                "" if worst_sp <= tol else f"{int((st['spread'] > tol).sum())} nodes exceed tolerance "
                "(limited by max_nodes, min_node_size or max_iterations, or they are boundary-condition "
                "edge nodes that are not split)")
        log.add("discretisation", "coarse network vs facet-resolution model (node mean temperature)", "all nodes",
                "PASS" if worst_mm <= tol else "WARN", worst_mm, f"<= {tol:.3g} K",
                "checks conductor formulas and node lumping against a facet-level solve")
        b = self.last_balance
        log.add("solver", "energy balance (loads = convection + radiation - fixed nodes)", "scene",
                "PASS" if b["rel"] < self.case.limits.energy_balance else "FAIL", b["rel"],
                f"< {self.case.limits.energy_balance:g}",
                f"load {b['load']:.4g} W, convection {b['convection']:.4g} W, radiation to env "
                f"{b['radiation_to_env']:.4g} W, from fixed nodes {b['from_fixed']:.4g} W")
        # shells: through-thickness Biot
        log.clear_category("biot")
        self._biot_upgrade(net, self.T, self.Gc, record=True)
        for bi, body in enumerate(s.bodies):
            if self.methods[bi] != "shell":
                continue
            f = body.faces
            Tn = self.T[self.part.face_node[f]]
            hr = 4 * 5.67e-8 * self.eps_face[f] * Tn ** 3
            t = 2 * self.tc_face[f]
            Bi = float(((self.hf[f] + hr) * t / body.material.k).max())
            log.add("biot", "shell: through-thickness Biot (h + h_rad) t / k", f"body {body.name}",
                    "PASS" if Bi < self.case.limits.biot_shell else "WARN", Bi, f"< {self.case.limits.biot_shell:g}",
                    "" if Bi < self.case.limits.biot_shell else "temperature varies through the wall; the two-skin shell model "
                    "resolves this only coarsely")

    # ------------------------------------------------------------------ sensitivity
    def sensitivity(self):
        """Re-solve with every unverifiable / weakly-verified input perturbed."""
        s, log = self.scene, self.log
        base = self.T.copy()
        out = []

        def run(label, setup, teardown):
            setup()
            try:
                net = self.assemble()
                T, _, _ = self.solve_steady(net, T0=base)
                d = T - base
                k = int(np.argmax(np.abs(d)))
                out.append(dict(case=label, max_abs_dT=float(np.abs(d).max()), node=k,
                                dT_at_hottest=float(d[np.argmax(base)])))
            finally:
                teardown()
                self.last_balance = bal

        bal = self.last_balance
        st_patch = {}
        for c in log.items:
            if c.category == "convection" and c.scope.startswith("patch") and c.status in ("FAIL", "WARN"):
                pid = int(c.scope.split()[1])
                st_patch[pid] = "FAIL" if c.status == "FAIL" or st_patch.get(pid) == "FAIL" else "WARN"
        for status, lo, hi in (("FAIL", 0.5, 2.0), ("WARN", 0.75, 1.33)):
            pids = [p for p, v in st_patch.items() if v == status]
            if not pids:
                continue
            for f in (lo, hi):
                def su(f=f, pids=pids):
                    self.h_scale[:] = 1.0
                    self.h_scale[pids] = f
                run(f"h x{f} on {len(pids)} {status} patches", su, lambda: self.h_scale.__setitem__(slice(None), 1.0))
        if len(s.contact_pairs):
            for f in (0.1, 10.0):
                run(f"contact conductance x{f}", lambda f=f: setattr(self, "contact_scale", f),
                    lambda: setattr(self, "contact_scale", 1.0))
        assumed = [bi for bi, b in enumerate(s.bodies) if not b.emissivity_user]
        if assumed:
            for e in (0.1, 0.95):
                run(f"emissivity {e} on bodies without a user value",
                    lambda e=e: setattr(self, "eps_override", {bi: e for bi in assumed}),
                    lambda: setattr(self, "eps_override", None))
        for bi, b in enumerate(s.bodies):
            if b.emissivity_user:
                e0 = b.emissivity
                for de in (-0.05, 0.05):
                    e = float(np.clip(e0 + de, 0.01, 1.0))
                    run(f"emissivity {b.name} {e0:.2f} -> {e:.2f}",
                        lambda bi=bi, e=e: setattr(self, "eps_override", {bi: e}),
                        lambda: setattr(self, "eps_override", None))
        self.sens = out
        return out
