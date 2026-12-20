"""Convection: correlation selection per patch, plus geometric validity checks.

All correlations are average-Nusselt-number correlations from Incropera et
al. (7th ed.) unless noted.  Each patch is a smooth region of one body, so a
single correlation and characteristic length apply to it.

Checks performed per patch (see README for the maths):
  * correlation range (Ra, Re, Pr) and film temperature within property table
  * orientation class (vertical / inclined / horizontal up / down, cylinder)
  * boundary-layer interference: distance to the nearest facing surface along
    the normal, compared with 2x the estimated boundary-layer thickness
  * vertical parallel-plate channels: switch to Bar-Cohen & Rohsenow and check
    that the channel is open at top and bottom
  * enclosure: view factor to ambient (from the radiation rays)
  * forced flow: orientation to the flow, wake shadowing by upstream bodies,
    bluff-body leading edges, mixed convection (Gr/Re^2)
"""
from __future__ import annotations

import numpy as np

from .geometry import first_hits, weighted_quantile
from .properties import Fluid


# --------------------------------------------------------------------------- correlations
def nu_vertical_cc(Ra, Pr):
    """Churchill & Chu (1975), vertical plate, all Ra <= 1e12."""
    return (0.825 + 0.387 * Ra ** (1 / 6) / (1 + (0.492 / Pr) ** (9 / 16)) ** (8 / 27)) ** 2


def nu_horizontal_upper(Ra):
    """Hot surface facing up / cold facing down (Lloyd & Moran; Incropera 9.30-9.31)."""
    return 0.54 * Ra ** 0.25 if Ra < 1e7 else 0.15 * Ra ** (1 / 3)


def nu_horizontal_lower(Ra):
    """Hot surface facing down / cold facing up (Incropera 9.32)."""
    return 0.52 * Ra ** 0.2


def nu_hcyl_cc(Ra, Pr):
    """Churchill & Chu (1975), horizontal cylinder, Ra_D <= 1e12."""
    return (0.60 + 0.387 * Ra ** (1 / 6) / (1 + (0.559 / Pr) ** (9 / 16)) ** (8 / 27)) ** 2


def nu_flat_plate(Re, Pr):
    """Average Nu, parallel flow over a flat plate, transition at Re = 5e5."""
    if Re <= 5e5:
        return 0.664 * Re ** 0.5 * Pr ** (1 / 3)
    return (0.037 * Re ** 0.8 - 871.0) * Pr ** (1 / 3)


def nu_churchill_bernstein(Re, Pr):
    """Cylinder in cross flow, Re*Pr >= 0.2."""
    return 0.3 + 0.62 * Re ** 0.5 * Pr ** (1 / 3) / (1 + (0.4 / Pr) ** (2 / 3)) ** 0.25 * \
        (1 + (Re / 282000.0) ** (5 / 8)) ** 0.8


def nu_channel_bcr(RaS, S, L):
    """Bar-Cohen & Rohsenow (1984), vertical isothermal symmetric parallel plates."""
    x = max(RaS * S / L, 1e-12)
    return (576.0 / x ** 2 + 2.87 / x ** 0.5) ** -0.5


# --------------------------------------------------------------------------- geometry precompute
class ConvectionModel:
    def __init__(self, scene, case, rad):
        self.scene, self.case = scene, case
        self.lim = case.limits
        self.par = np.sin(np.radians(case.limits.parallel_flow_deg))
        self.fluid = Fluid(case.fluid)
        self.T_air = case.air_temperature
        g = np.asarray(case.gravity, float)
        self.g = float(np.linalg.norm(g))
        self.up = -g / self.g if self.g > 0 else np.array([0, 0, 1.0])
        U = np.asarray(case.flow_velocity, float)
        self.U = float(np.linalg.norm(U))
        self.uhat = U / self.U if self.U > 0 else None
        self.enabled = case.convection and (self.g > 0 or self.U > 0)
        nf = scene.nf
        self.F_amb_face = np.asarray(rad["F"][:, nf].todense()).ravel()
        self._precompute()
        # user overrides (facet level)
        self.override = np.full(nf, np.nan)
        for reg, h in case.h_overrides:
            self.override[reg.select(scene)] = h

    def _precompute(self):
        s = self.scene
        exp = ~s.hidden
        # gap along the normal for every exposed facet
        o = s.centroids + s.normals * 1e-6 * s.size
        hit, dist = first_hits(s.intersector, o, s.normals)
        hn = np.zeros_like(s.normals)
        hn[hit >= 0] = s.normals[hit[hit >= 0]]
        cosface = np.einsum("ij,ij->i", hn, s.normals)
        # upstream shadow rays
        if self.uhat is not None:
            ou = s.centroids + s.normals * 0.5 * s.facet_size
            sh, sd = first_hits(s.intersector, ou, np.tile(-self.uhat, (s.nf, 1)))
        # patch neighbours (for bluff leading edges)
        fp = s.face_patch
        a, b = s.adj[:, 0], s.adj[:, 1]
        cr = fp[a] != fp[b]
        nb = [set() for _ in s.patches]
        for x, y in zip(fp[a[cr]], fp[b[cr]]):
            nb[x].add(y)
            nb[y].add(x)
        self.geo = []
        for p in s.patches:
            f = p.faces[exp[p.faces]]
            g = {}
            if len(f) == 0:
                self.geo.append(None)
                continue
            w = s.areas[f]
            n = p.normal
            c = float(n @ self.up)
            g["c_up"] = c
            upi = self.up - c * n
            g["L_vert"] = s.extent(p.faces, upi) if np.linalg.norm(upi) > 1e-6 else np.sqrt(p.area)
            g["L_hor"] = p.area / max(p.perimeter, 1e-30)
            g["F_amb"] = float(np.average(self.F_amb_face[f], weights=w))
            d = dist[f]
            g["gap"] = float(weighted_quantile(np.where(np.isfinite(d), d, 1e30), w, 0.25))
            hits = np.isfinite(d)
            g["facing_cos"] = float(np.average(cosface[f][hits], weights=w[hits])) if hits.any() else 0.0
            g["size"] = float(np.sqrt(p.area))
            g["nbr"] = nb[p.pid]
            # channel openness along the in-plane up direction
            if np.isfinite(g["gap"]) and g["gap"] < 1e29 and np.linalg.norm(upi) > 1e-6:
                u = upi / np.linalg.norm(upi)
                cen = np.average(s.centroids[f], axis=0, weights=w) + n * g["gap"] * 0.5
                proj = s.mesh.vertices[s.mesh.faces[p.faces]].reshape(-1, 3) @ u
                to_top = proj.max() - cen @ u
                to_bot = cen @ u - proj.min()
                _, du = first_hits(s.intersector, cen[None], u[None])
                _, dd = first_hits(s.intersector, cen[None], -u[None])
                g["open_top"] = bool(du[0] > to_top + 0.25 * g["gap"])
                g["open_bottom"] = bool(dd[0] > to_bot + 0.25 * g["gap"])
            if self.uhat is not None:
                g["s_flow"] = float(n @ self.uhat)
                ui = self.uhat - g["s_flow"] * n
                g["L_flow"] = s.extent(p.faces, ui) if np.linalg.norm(ui) > 1e-6 else g["size"]
                hh = sh[f]
                other = (hh >= 0) & (s.face_body[np.maximum(hh, 0)] != p.body)
                near = other & (sd[f] < 20 * max(g["L_flow"], g["size"]))
                g["shadow_other"] = float(np.average(near, weights=w))
                rim = getattr(s, "rim_face", None)
                # an upstream-facing neighbour makes a bluff leading edge, unless it is
                # the thin edge of a sheet (a sharp leading edge)
                g["bluff_le"] = any(s.patches[q].normal @ self.uhat < -0.5 and s.patches[q].body == p.body
                                    and not (rim is not None and rim[s.patches[q].faces].all())
                                    for q in g["nbr"])
            self.geo.append(g)

    # ---------------------------------------------------------------- evaluation
    def natural(self, p, g, Ts, pr):
        dT = Ts - self.T_air
        adT = max(abs(dT), 0.05)
        hot = dT >= 0
        chk = []
        if p.kind == "cylinder":
            ca = abs(p.axis @ self.up)
            D = 2 * p.radius
            if ca < np.cos(np.radians(80)):
                Ra = self.g * pr.beta * adT * D ** 3 / (pr.nu * pr.alpha)
                Nu, L, corr = nu_hcyl_cc(Ra, pr.Pr), D, "Churchill-Chu horizontal cylinder"
                chk.append(("correlation range Ra_D <= 1e12", "PASS" if Ra <= 1e12 else "WARN", Ra, "<= 1e12", ""))
            elif ca > np.cos(np.radians(10)):
                L = p.length
                Ra = self.g * pr.beta * adT * L ** 3 / (pr.nu * pr.alpha)
                Gr = Ra / pr.Pr
                Nu, corr = nu_vertical_cc(Ra, pr.Pr), "Churchill-Chu vertical plate (vertical cylinder)"
                lim = 35.0 / Gr ** 0.25
                chk.append(("vertical cylinder treated as plate: D/L >= 35/Gr_L^0.25",
                            "PASS" if D / L >= lim else "WARN", D / L, f">= {lim:.3g}",
                            "" if D / L >= lim else "slender cylinder: curvature raises h; plate value is low"))
            else:
                ge = self.g * np.sqrt(1 - ca ** 2)
                Ra = ge * pr.beta * adT * D ** 3 / (pr.nu * pr.alpha)
                Nu, L, corr = nu_hcyl_cc(Ra, pr.Pr), D, "Churchill-Chu cylinder, inclined (g normal component)"
                chk.append(("inclined cylinder", "WARN", np.degrees(np.arccos(ca)), None,
                            "no validated correlation for inclined cylinders; horizontal-cylinder value used"))
            delta = 6 * L * (max(Ra / pr.Pr, 1e-30) / 4) ** -0.25
            return Nu * pr.k / L, corr, Ra, L, delta, chk
        c = g["c_up"]
        theta = np.degrees(np.arcsin(min(abs(c), 1.0)))  # angle from vertical
        if theta <= self.lim.inclined_max_deg:
            ge = self.g * np.sqrt(max(1 - c ** 2, 0))
            L = g["L_vert"]
            Ra = ge * pr.beta * adT * L ** 3 / (pr.nu * pr.alpha)
            Nu = nu_vertical_cc(Ra, pr.Pr)
            corr = "Churchill-Chu vertical plate" + (" (g cos theta)" if theta > 5 else "")
            chk.append(("correlation range Ra_L <= 1e12", "PASS" if Ra <= 1e12 else "WARN", Ra, "<= 1e12", ""))
            unstable = theta > 5 and ((hot and c > 0) or ((not hot) and c < 0))
            if theta > 5:
                chk.append(("inclined plate g*cos(theta) rule", "WARN" if unstable else "PASS", theta,
                            f"<= {self.lim.inclined_max_deg:g} deg",
                            "unstable side of an inclined plate (3-D plumes): g cos theta rule not validated"
                            if unstable else "stable side of inclined plate"))
            delta = 6 * L * (max(Ra / pr.Pr, 1e-30) / 4) ** -0.25
        else:
            L = g["L_hor"]
            Ra = self.g * pr.beta * adT * L ** 3 / (pr.nu * pr.alpha)
            if (hot and c > 0) or ((not hot) and c < 0):
                Nu, corr, lo, hi = nu_horizontal_upper(Ra), "horizontal plate, upper surface hot / lower cold", 1e4, 1e11
            else:
                Nu, corr, lo, hi = nu_horizontal_lower(Ra), "horizontal plate, lower surface hot / upper cold", 1e4, 1e9
            ok = lo <= Ra <= hi
            chk.append((f"correlation range {lo:.0e} <= Ra_L <= {hi:.0e}", "PASS" if ok else "WARN", Ra,
                        f"[{lo:.0e}, {hi:.0e}]", "" if ok else "extrapolated outside the correlation range"))
            delta = 6 * L * (max(Ra / pr.Pr, 1e-30) / 4) ** -0.25
        if p.kind == "freeform":
            chk.append(("plate correlation on curved patch", "WARN", p.max_dev_deg, "< 10 deg normal spread",
                        "curved freeform patch: plate correlation applied with the mean orientation"))
        return Nu * pr.k / L, corr, Ra, L, delta, chk

    def forced(self, p, g, pr):
        chk = []
        U = self.U
        if p.kind == "cylinder":
            ca = abs(p.axis @ self.uhat)
            D = 2 * p.radius
            if ca > 0.97:
                L = p.length
                Re = U * L / pr.nu
                Nu, corr = nu_flat_plate(Re, pr.Pr), "flat plate along cylinder axis"
                delta = 5 * L / np.sqrt(Re) if Re < 5e5 else 0.37 * L * Re ** -0.2
                chk.append(("axial flow over cylinder, curvature negligible (delta < 0.1 D)",
                            "PASS" if delta < 0.1 * D else "WARN", delta / D, "< 0.1", ""))
                return Nu * pr.k / L, corr, Re, L, delta, chk
            Up = U * np.sqrt(1 - ca ** 2)
            Re = Up * D / pr.nu
            Nu, corr = nu_churchill_bernstein(Re, pr.Pr), "Churchill-Bernstein cylinder in cross flow"
            chk.append(("correlation range Re*Pr >= 0.2", "PASS" if Re * pr.Pr >= 0.2 else "WARN", Re * pr.Pr, ">= 0.2", ""))
            if ca > self.par:
                chk.append(("yawed cylinder", "WARN", np.degrees(np.arcsin(ca)), "< 15 deg",
                            "normal velocity component used"))
            delta = 2.0 * D / np.sqrt(max(Re, 1e-30))
            return Nu * pr.k / D, corr, Re, D, delta, chk
        s = g["s_flow"]
        if abs(s) <= self.par:
            L = g["L_flow"]
            Re = U * L / pr.nu
            Nu = nu_flat_plate(Re, pr.Pr)
            corr = "flat plate, parallel flow" + (" (laminar)" if Re <= 5e5 else " (mixed lam./turb.)")
            ok = Re <= 1e8 and 0.6 <= pr.Pr <= 60
            chk.append(("correlation range Re <= 1e8, 0.6 <= Pr <= 60", "PASS" if ok else "WARN", Re, "<= 1e8", ""))
            if g.get("bluff_le"):
                chk.append(("leading edge", "WARN", None, None,
                            "an upstream face of the same body faces the flow: flow separates at the "
                            "leading corner and reattaches; flat-plate value is approximate"))
            else:
                chk.append(("leading edge", "PASS", None, None, "sharp/aligned leading edge assumed"))
            delta = 5 * L / np.sqrt(Re) if Re <= 5e5 else 0.37 * L * Re ** -0.2
        else:
            L = g["size"]
            Re = U * L / pr.nu
            Nu = nu_flat_plate(Re, pr.Pr)
            side = "windward (faces the flow)" if s < 0 else "leeward (wake/base region)"
            corr = f"ESTIMATE ONLY: flat-plate value on {side} face"
            chk.append(("surface orientation to flow", "FAIL", np.degrees(np.arcsin(min(abs(s), 1))),
                        f"< {self.lim.parallel_flow_deg:g} deg",
                        f"{side} surface: separated / stagnation flow, no validated correlation. "
                        f"Supply a convection_override (h) for this surface."))
            delta = 5 * L / np.sqrt(Re)
        ws = self.lim.wake_shadow
        if g.get("shadow_other", 0) > ws:
            chk.append(("upstream obstruction (wake)", "FAIL", g["shadow_other"], f"< {ws:g}",
                        "surface lies in the wake of another body: free-stream velocity is not known"))
        else:
            chk.append(("upstream obstruction (wake)", "PASS", g.get("shadow_other", 0), f"< {ws:g}", ""))
        return Nu * pr.k / L, corr, Re, L, delta, chk

    def evaluate(self, p, Ts):
        """Return (h, info) for patch p at mean surface temperature Ts."""
        g = self.geo[p.pid]
        if g is None or not self.enabled:
            return 0.0, None
        Tf = 0.5 * (Ts + self.T_air)
        pr = self.fluid.props(Tf)
        checks = []
        if self.U > 0:
            hF, corr, Re, L, delta, chk = self.forced(p, g, pr)
            checks += chk
            h = hF
            if self.g > 0:
                hN, corrN, Ra, LN, deltaN, chkN = self.natural(p, g, Ts, pr)
                Gr = self.g * pr.beta * max(abs(Ts - self.T_air), 0.05) * L ** 3 / pr.nu ** 2
                ratio = Gr / max(Re, 1e-30) ** 2
                lo, hi = self.lim.mixed_low, self.lim.mixed_high
                if ratio > hi:
                    h, corr, delta = hN, corrN + f" (natural dominates, Gr/Re^2 > {hi:g})", deltaN
                    checks += chkN
                    checks.append(("mixed convection Gr/Re^2", "PASS", ratio, f"> {hi:g}: natural", ""))
                elif ratio > lo:
                    h = (hF ** 3 + hN ** 3) ** (1 / 3)
                    corr += " + natural (mixed, n=3)"
                    checks.append(("mixed convection Gr/Re^2", "WARN", ratio, f"outside [{lo:g}, {hi:g}]",
                                   "mixed convection: assisting flow assumed (Nu^3 = NuF^3 + NuN^3); "
                                   "opposing flow gives lower h"))
                else:
                    checks.append(("mixed convection Gr/Re^2", "PASS", ratio, f"< {lo:g}: forced", ""))
        else:
            h, corr, Ra, L, delta, chk = self.natural(p, g, Ts, pr)
            checks += chk
        # ---- boundary-layer interference
        gap = g["gap"]
        channel = False
        kgap = self.lim.boundary_layer_gap
        if gap < kgap * delta:
            vertical = abs(g["c_up"]) < np.sin(np.radians(10))
            parallel = g["facing_cos"] < -0.9
            if self.U == 0 and p.kind != "cylinder" and vertical and parallel and "open_top" in g:
                S = gap
                Ls = g["L_vert"]
                RaS = self.g * pr.beta * max(abs(Ts - self.T_air), 0.05) * S ** 3 / (pr.nu * pr.alpha)
                h = nu_channel_bcr(RaS, S, Ls) * pr.k / S
                corr = "Bar-Cohen & Rohsenow vertical parallel-plate channel"
                channel = True
                opn = g["open_top"] and g["open_bottom"]
                checks.append(("boundary layers interact -> channel correlation", "PASS" if opn else "WARN",
                               gap / delta, f">= {kgap:g} (free) or channel",
                               "channel open at both ends; symmetric isothermal walls assumed" if opn else
                               f"channel {'closed at top' if not g['open_top'] else ''}"
                               f"{' and ' if not g['open_top'] and not g['open_bottom'] else ''}"
                               f"{'closed at bottom' if not g['open_bottom'] else ''}"
                               " (e.g. U-channel of a fin array): open-channel correlation is approximate"))
            else:
                checks.append(("boundary-layer interference (gap / delta)", "FAIL", gap / delta, f">= {kgap:g}",
                               f"nearest surface along the normal at {gap:.3g} m, boundary layer "
                               f"~{delta:.3g} m: isolated-surface correlation invalid and no channel "
                               f"correlation applies. Supply a convection_override."))
        else:
            checks.append(("boundary-layer interference (gap / delta)", "PASS",
                           min(gap / delta, 1e6), f">= {kgap:g}", ""))
        # ---- enclosure
        if not channel:
            fa = g["F_amb"]
            ap, aw = self.lim.ambient_view_pass, self.lim.ambient_view_warn
            st = "PASS" if fa >= ap else ("WARN" if fa >= aw else "FAIL")
            checks.append(("open to ambient (view factor to ambient)", st, fa, f">= {ap:g}",
                           "" if st == "PASS" else "surface is largely enclosed: ambient air temperature and "
                           "external-flow correlation are questionable"))
        if not pr.in_range and not self.fluid.user:
            checks.append(("film temperature inside air property table", "WARN", Tf, "250-700 K", "clamped"))
        return h, dict(corr=corr, L=L, delta=delta, checks=checks, Tf=Tf)

    def face_h(self, patch_T, record_log=None):
        """h for every facet.  patch_T: mean temperature per patch."""
        s = self.scene
        hp = np.zeros(len(s.patches))
        infos = []
        for p in s.patches:
            h, info = self.evaluate(p, patch_T[p.pid])
            hp[p.pid] = h
            infos.append(info)
        hf = hp[s.face_patch]
        ov = ~np.isnan(self.override)
        hf[ov] = self.override[ov]
        hf[s.hidden] = 0.0
        if record_log is not None:
            self._record(record_log, infos, hp, ov)
        return hf, hp, infos

    def _record(self, log, infos, hp, ov):
        s = self.scene
        log.clear_category("convection")
        if not self.enabled:
            log.add("convection", "convection disabled", "scene", "USER", None, None,
                    "vacuum / no convection (environment.convection = false or no gravity/flow)")
            return
        if self.fluid.user:
            log.add("convection", "fluid properties", "scene", "USER", None, None, "user-supplied constants")
        log.add("convection", "ambient air at uniform temperature, quiescent or uniform free stream", "scene",
                "USER", self.T_air, None, "")
        for p, info in zip(s.patches, infos):
            if info is None:
                continue
            fully_over = ov[p.faces].all()
            scope = f"patch {p.pid} ({s.body_names[p.body]}, {p.kind}, {p.area:.3g} m^2)"
            if fully_over:
                log.add("convection", "h override", scope, "USER", self.override[p.faces[0]], None,
                        "user-supplied h; correlation checks skipped")
                continue
            log.add("convection", "correlation", scope, "PASS", hp[p.pid], None,
                    f"{info['corr']}; L = {info['L']:.4g} m; h = {hp[p.pid]:.3g} W/m^2K")
            rim = getattr(s, "rim_face", None)
            is_edge = rim is not None and rim[p.faces].all()
            for name, st, val, lim, msg in info["checks"]:
                if is_edge and st == "FAIL":
                    st = "WARN"
                    msg = (msg + "; " if msg else "") + "edge face of a thin shell (negligible area): downgraded"
                if ov[p.faces].any() and st in ("FAIL", "WARN"):
                    msg = (msg + "; " if msg else "") + "part of this patch has a user h override"
                log.add("convection", name, scope, st, val, lim, msg)
