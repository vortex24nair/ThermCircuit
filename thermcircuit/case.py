"""Case definition (YAML or Python dict)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import yaml

UNITS = {"m": 1.0, "mm": 1e-3, "cm": 1e-2, "in": 0.0254, "inch": 0.0254, "ft": 0.3048}


@dataclass
class BodySpec:
    name: str
    mesh: object                 # path or trimesh.Trimesh
    material: object = "aluminium_6061"
    emissivity: float | None = None
    method: str = "auto"         # auto | shell | lump | bem | tet
    thickness: float | None = None   # m; required for open surfaces
    assume_lumped: bool = False      # treat as one isothermal node, Biot check skipped


@dataclass
class Region:
    """Facet selection: a body, a box, and/or picked surfaces.

    `surfaces` holds picked points [x, y, z, nx, ny, nz] (case units); each one
    selects the whole smooth patch it lies on (nearest facet whose normal
    agrees within ~45 deg).  Picks are geometric, so they stay valid when the
    facet size changes."""
    body: str | None = None
    box_min: np.ndarray | None = None
    box_max: np.ndarray | None = None
    surfaces: np.ndarray | None = None

    @classmethod
    def parse(cls, d):
        r = cls(body=d.get("body"))
        if "region" in d:
            r.box_min = np.asarray(d["region"]["min"], float)
            r.box_max = np.asarray(d["region"]["max"], float)
        if d.get("surfaces"):
            r.surfaces = np.asarray(d["surfaces"], float).reshape(-1, 6)
        if r.body is None and r.box_min is None and r.surfaces is None:
            raise ValueError(f"Selection needs 'body', 'region' and/or 'surfaces': {d}")
        return r

    def select(self, scene):
        c = scene.centroids
        mask = np.ones(len(c), bool)
        if self.body is not None:
            mask &= scene.face_body_name == self.body
        if self.box_min is not None:
            mask &= np.all((c >= self.box_min) & (c <= self.box_max), axis=1)
        if self.surfaces is not None:
            picked = np.zeros(len(c), bool)
            for s in self.surfaces:
                p, n = s[:3], s[3:] / max(np.linalg.norm(s[3:]), 1e-30)
                cand = mask & (scene.normals @ n > 0.7)
                if not cand.any():
                    cand = mask
                idx = np.where(cand)[0]
                f = idx[np.argmin(np.linalg.norm(c[idx] - p, axis=1))]
                picked |= scene.face_patch == scene.face_patch[f]
            mask &= picked
        return mask


@dataclass
class Limits:
    """Pass/warn limits of the automatic assumption checks (YAML section `checks`).
    Defaults are the values recommended in the README; loosen or tighten them
    to suit the accuracy you need."""
    biot_lumped: float = 0.1            # lumped body: Bi = h_eff (V/A)/k must be below
    biot_shell: float = 0.1             # shell: through-thickness (h + h_rad) t/k below
    boundary_layer_gap: float = 2.0     # gap to nearest facing surface >= this x delta
    ambient_view_pass: float = 0.1      # view factor to ambient for PASS ...
    ambient_view_warn: float = 0.02     # ... and for WARN (below = FAIL)
    parallel_flow_deg: float = 15.0     # forced flow: surface within this angle of the flow
    wake_shadow: float = 0.5            # max fraction of a patch shadowed by an upstream body
    mixed_low: float = 0.1              # Gr/Re^2 below: forced convection only
    mixed_high: float = 10.0            # Gr/Re^2 above: natural convection only
    inclined_max_deg: float = 60.0      # plate up to this angle from vertical uses g cos(theta)
    mc_sigma: float = 0.1               # max relative 1-sigma error of dominant view factors
    reciprocity: float = 0.1            # max 95th-pct reciprocity error
    backside_rays: float = 0.005        # max fraction of rays hitting facet back sides (WARN x4)
    inward_ray_miss: float = 0.01       # max fraction of thickness rays escaping a solid
    energy_balance: float = 1e-6        # max relative energy-balance error

    @classmethod
    def parse(cls, d):
        lim = cls()
        for k, v in (d or {}).items():
            if not hasattr(lim, k):
                raise ValueError(f"Unknown check limit '{k}'. Known: {sorted(cls.__dataclass_fields__)}")
            if v is not None:
                setattr(lim, k, float(v))
        return lim

    def changed(self):
        base = Limits()
        return {k: getattr(self, k) for k in self.__dataclass_fields__ if getattr(self, k) != getattr(base, k)}


@dataclass
class Case:
    bodies: list[BodySpec]
    units: str = "m"
    air_temperature: float = 293.15
    radiation_temperature: float | None = None
    gravity: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, -9.81]))
    flow_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    convection: bool = True
    fluid: object = "air"
    contacts: list[dict] = field(default_factory=list)
    default_contact_conductance: float | None = None
    loads: list[tuple[Region, float]] = field(default_factory=list)
    fixed: list[tuple[Region, float]] = field(default_factory=list)
    h_overrides: list[tuple[Region, float]] = field(default_factory=list)
    eps_overrides: list[tuple[Region, float]] = field(default_factory=list)
    lumped: list[tuple[Region, str]] = field(default_factory=list)
    profiles: list[dict] = field(default_factory=list)
    circuits: list[str] = field(default_factory=lambda: ["body"])
    circuit_capacitors: bool = False
    limits: Limits = field(default_factory=Limits)
    facet_size: float | None = None
    initial_node_size: float | None = None
    min_node_size: float | None = None
    max_nodes: int = 600
    max_iterations: int = 6
    tolerance_K: float = 1.0
    tolerance_rel: float = 0.05
    rays: int = 2_000_000
    seed: int = 0
    base_dir: str = "."

    @property
    def scale(self):
        return UNITS[self.units]

    @property
    def T_rad(self):
        return self.air_temperature if self.radiation_temperature is None else self.radiation_temperature

    @classmethod
    def from_dict(cls, d, base_dir="."):
        env = d.get("environment", {})
        disc = d.get("discretisation", d.get("discretization", {}))
        rad = d.get("radiation", {})
        bodies = [BodySpec(name=b["name"], mesh=b["mesh"],
                           material=b.get("material", "aluminium_6061"),
                           emissivity=b.get("emissivity"),
                           method=b.get("method", "auto"),
                           thickness=b.get("thickness"),
                           assume_lumped=bool(b.get("assume_lumped", False))) for b in d["bodies"]]
        names = [b.name for b in bodies]
        if len(set(names)) != len(names):
            raise ValueError("Body names must be unique")
        c = cls(bodies=bodies, units=d.get("units", "m"), base_dir=base_dir)
        c.air_temperature = float(env.get("air_temperature", c.air_temperature))
        c.radiation_temperature = env.get("radiation_temperature")
        c.gravity = np.asarray(env.get("gravity", c.gravity), float)
        c.flow_velocity = np.asarray(env.get("flow_velocity", [0, 0, 0]), float)
        c.convection = bool(env.get("convection", True))
        c.fluid = d.get("fluid", "air")
        c.contacts = d.get("contacts", [])
        c.default_contact_conductance = d.get("default_contact_conductance")
        c.loads = [(Region.parse(x), float(x["power"])) for x in d.get("loads", [])]
        c.fixed = [(Region.parse(x), float(x["temperature"])) for x in d.get("fixed_temperatures", [])]
        c.h_overrides = [(Region.parse(x), float(x["h"])) for x in d.get("convection_overrides", [])]
        c.eps_overrides = [(Region.parse(x), float(x["emissivity"])) for x in d.get("emissivity_overrides", [])]
        c.lumped = [(Region.parse(x), str(x.get("name", f"lumped_{i + 1}")))
                    for i, x in enumerate(d.get("lumped_regions", []))]
        c.limits = Limits.parse(d.get("checks"))
        out = d.get("outputs", {}) or {}
        c.profiles = [dict(p) for p in out.get("profiles", [])]
        for i, p in enumerate(c.profiles):
            p.setdefault("name", f"profile_{i + 1}")
            p["start"] = np.asarray(p["start"], float)
            p["end"] = np.asarray(p["end"], float)
        c.circuits = list(out.get("circuits", ["body"]))
        c.circuit_capacitors = bool(out.get("circuit_capacitors", False))
        for key in ("facet_size", "initial_node_size", "min_node_size"):
            if disc.get(key) is not None:
                setattr(c, key, float(disc[key]))
        for key in ("max_nodes", "max_iterations"):
            if key in disc:
                setattr(c, key, int(disc[key]))
        for key in ("tolerance_K", "tolerance_rel"):
            if key in disc:
                setattr(c, key, float(disc[key]))
        c.rays = int(rad.get("rays", c.rays))
        c.seed = int(rad.get("seed", c.seed))
        # every length in the case file is in `units`; convert to metres
        sc = c.scale
        for b in c.bodies:
            if b.thickness is not None:
                b.thickness = float(b.thickness) * sc
        for key in ("facet_size", "initial_node_size", "min_node_size"):
            if getattr(c, key) is not None:
                setattr(c, key, getattr(c, key) * sc)
        for p in c.profiles:
            p["start"] = p["start"] * sc
            p["end"] = p["end"] * sc
            if p.get("width") is not None:
                p["width"] = float(p["width"]) * sc
            if p.get("surfaces"):
                a = np.asarray(p["surfaces"], float).reshape(-1, 6).copy()
                a[:, :3] *= sc
                p["surfaces"] = a
        for lst in (c.loads, c.fixed, c.h_overrides, c.eps_overrides, c.lumped):
            for reg, _ in lst:
                if reg.box_min is not None:
                    reg.box_min = reg.box_min * sc
                    reg.box_max = reg.box_max * sc
                if reg.surfaces is not None:
                    reg.surfaces = reg.surfaces.copy()
                    reg.surfaces[:, :3] *= sc
        for b in c.bodies:
            if b.assume_lumped:
                b.method = "lump"
            if b.method not in ("auto", "shell", "lump", "bem", "tet"):
                raise ValueError(f"Body {b.name}: unknown method {b.method}")
        return c

    @classmethod
    def from_yaml(cls, path):
        with open(path) as f:
            d = yaml.safe_load(f)
        return cls.from_dict(d, base_dir=os.path.dirname(os.path.abspath(path)))
