"""Temperature / heat-transfer vs position graphs and transient graphs.

A profile is a straight line from `start` to `end` (case units).  Every
exposed facet whose centroid lies within `width` of the segment (default one
facet size), optionally only on one `body`, is projected onto it (position s
from the start).  Plotted against s:

* temperature: facet temperature of the fine verification model, and the
  temperature of the network node each facet belongs to (step-like);
* heat transfer: local heat flux leaving the surface,
      q_conv = h_f (T_f - T_air),
      q_rad  = (net radiation of the facet's node) / (node's exposed area),
  and their sum (W/m^2).  Contact faces carry no surface flux.
Values are averaged in bins along the line; a CSV holds the raw facet data.
"""
from __future__ import annotations

import csv
import os

import numpy as np


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
    return plt


def node_radiative_flux(model):
    """Net radiative heat leaving each node per unit exposed area (W/m^2)."""
    net, T = model.net, model.T
    T4 = T ** 4
    Q = (net.R * (T4[:, None] - T4[None, :])).sum(1) + net.Ramb * (T4 - model.T_rad ** 4)
    return np.where(net.area > 0, Q / np.maximum(net.area, 1e-300), 0.0)


def profile_data(model, prof):
    s = model.scene
    p0, p1 = np.asarray(prof["start"], float), np.asarray(prof["end"], float)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    if L <= 0:
        raise ValueError(f"profile {prof['name']}: start and end are the same point")
    u = d / L
    width = prof.get("width") or 1.0 * s.facet_size
    c = s.centroids
    t = np.clip((c - p0) @ u, 0, L)
    dist = np.linalg.norm(c - (p0 + t[:, None] * u), axis=1)
    on = (dist <= width) & ((c - p0) @ u >= -width) & ((c - p0) @ u <= L + width) & ~s.hidden
    if prof.get("body"):
        on &= s.face_body_name == prof["body"]
    if prof.get("surfaces") is not None and len(prof["surfaces"]):
        from .case import Region
        r = Region(surfaces=np.asarray(prof["surfaces"], float).reshape(-1, 6))
        on &= r.select(s)
    if not on.any():
        raise ValueError(f"profile {prof['name']}: no surface within {width:.3g} m of the line")
    f = np.where(on)[0]
    fn = model.part.face_node[f]
    qr_node = node_radiative_flux(model)
    exposed = ~s.hidden[f]
    qc = np.where(exposed, model.hf[f] * (model.Tfine[f] - model.T_air), 0.0)
    qr = np.where(exposed, qr_node[fn], 0.0)
    order = np.argsort(t[f])
    f, fn, qc, qr, exposed = f[order], fn[order], qc[order], qr[order], exposed[order]
    return dict(L=L, width=width, s=t[f], facet=f, node=fn, T_fine=model.Tfine[f], T_node=model.T[fn],
                h=model.hf[f], q_conv=qc, q_rad=qr, exposed=exposed,
                body=s.face_body_name[f], start=p0, end=p1)


def plot_profile(model, prof, outdir):
    plt = _mpl()
    D = profile_data(model, prof)
    sc = model.case.scale
    unit = model.case.units
    s = D["s"] / sc
    nb = int(np.clip(D["L"] / model.scene.facet_size, 15, 200))
    edges = np.linspace(0, D["L"] / sc, nb + 1)
    mid = 0.5 * (edges[1:] + edges[:-1])
    idx = np.clip(np.digitize(s, edges) - 1, 0, nb - 1)

    def binned(v, mask=None):
        m = np.ones(len(v), bool) if mask is None else mask
        num = np.bincount(idx[m], weights=v[m], minlength=nb)
        den = np.bincount(idx[m], minlength=nb)
        out = np.full(nb, np.nan)
        out[den > 0] = num[den > 0] / den[den > 0]
        return out

    off = 273.15 if prof.get("celsius", True) else 0.0
    tu = "°C" if off else "K"
    fig, ax = plt.subplots(2, 1, figsize=(8.5, 6.6), sharex=True, constrained_layout=True)
    ax[0].plot(s, D["T_fine"] - off, ".", ms=2.5, color="#f0883e", alpha=0.35, label="facets (fine model)")
    ax[0].plot(mid, binned(D["T_fine"]) - off, "-", color="#d1462f", lw=2, label="fine model, binned mean")
    ax[0].plot(mid, binned(D["T_node"]) - off, "-", color="#1f6feb", lw=1.6, drawstyle="steps-mid",
               label="network nodes")
    ax[0].axhline(model.T_air - off, color="0.5", ls=":", lw=1, label="air")
    ax[0].set_ylabel(f"temperature ({tu})")
    ax[0].legend(loc="best", fontsize=8)
    ex = D["exposed"]
    qc, qr = binned(D["q_conv"], ex), binned(D["q_rad"], ex)
    ax[1].plot(mid, qc, "-", color="#2da44e", lw=1.8, label="convection")
    ax[1].plot(mid, qr, "-", color="#bf8700", lw=1.8, label="radiation (node average)")
    ax[1].plot(mid, qc + qr, "-", color="k", lw=2.2, label="total")
    ax[1].axhline(0, color="0.5", lw=0.8)
    ax[1].set_ylabel("heat flux leaving surface (W/m²)")
    ax[1].set_xlabel(f"position along the line ({unit})")
    ax[1].legend(loc="best", fontsize=8)
    p0, p1 = D["start"] / sc, D["end"] / sc
    fig.suptitle(f"{prof['name']}:  ({', '.join(f'{x:.4g}' for x in p0)}) → ({', '.join(f'{x:.4g}' for x in p1)}) "
                 f"{unit},  band ±{D['width'] / sc:.3g} {unit}, {len(s)} facets", fontsize=9)
    base = os.path.join(outdir, f"profile_{_safe(prof['name'])}")
    fig.savefig(base + ".png", dpi=130)
    plt.close(fig)
    with open(base + ".csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([f"s_{unit}", "facet", "body", "node", "T_fine_K", "T_node_K", "h_W_m2K",
                    "q_conv_W_m2", "q_rad_W_m2", "q_total_W_m2"])
        for k in range(len(s)):
            w.writerow([f"{s[k]:.6g}", D["facet"][k], D["body"][k], D["node"][k], f"{D['T_fine'][k]:.4f}",
                        f"{D['T_node'][k]:.4f}", f"{D['h'][k]:.4g}", f"{D['q_conv'][k]:.5g}",
                        f"{D['q_rad'][k]:.5g}", f"{D['q_conv'][k] + D['q_rad'][k]:.5g}"])
    return dict(type="profile", name=prof["name"], png=os.path.basename(base) + ".png",
                csv=os.path.basename(base) + ".csv")


def plot_transient(model, t, H, outdir):
    plt = _mpl()
    nb = model.part.node_body()
    fig, ax = plt.subplots(figsize=(8.5, 4.2), constrained_layout=True)
    ax.plot(t, H.max(1) - 273.15, color="k", lw=2, label="hottest node")
    for bi, b in enumerate(model.scene.bodies):
        m = nb == bi
        if m.any():
            w = np.maximum(model.net.C[m], 1e-30)
            ax.plot(t, (H[:, m] * w).sum(1) / w.sum() - 273.15, lw=1.5, label=f"{b.name} (capacity-weighted mean)")
    ax.axhline(model.T_air - 273.15, color="0.5", ls=":", label="air")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("temperature (°C)")
    ax.legend(fontsize=8)
    f = os.path.join(outdir, "transient.png")
    fig.savefig(f, dpi=130)
    plt.close(fig)
    return dict(type="transient", name="transient", png="transient.png", csv="transient.csv")


def _safe(name):
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(name))
