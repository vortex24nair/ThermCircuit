"""Local web GUI for thermcircuit.

    thermcircuit gui [case.yaml | folder] [--port 8765] [--no-browser]

A small standard-library HTTP server.  All computation (geometry, rays,
network, verification) runs in this Python process; the browser only draws
the facet mesh (WebGL, BVH picking) and edits the case.
"""
from __future__ import annotations

import argparse
import base64
import copy
import json
import mimetypes
import os
import re
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import yaml

from ..case import UNITS, Case, Limits, Region
from ..checks import ORDER
from ..properties import MATERIALS

STATIC = os.path.join(os.path.dirname(__file__), "static")
STATUS_CODE = {"PASS": 0, "USER": 1, "WARN": 2, "ASSUMED": 3, "FAIL": 4}
SEL_KEYS = {"loads": "power", "fixed_temperatures": "temperature",
            "convection_overrides": "h", "emissivity_overrides": "emissivity", "lumped_regions": None}


def b64(a, dtype):
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode()


def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def clean_case(d, drop_empty=False):
    """Drop empty optional entries the GUI may send (and, for running/saving,
    selections that do not select anything yet)."""
    d = copy.deepcopy(d)
    if drop_empty:
        for k in SEL_KEYS:
            if k in d:
                d[k] = [x for x in d[k] if x.get("body") or x.get("region") or x.get("surfaces")]
    for k in list(SEL_KEYS) + ["contacts"]:
        if k in d and not d[k]:
            del d[k]
    for k in list(SEL_KEYS):
        for sel in d.get(k, []):
            for opt in ("body", "region", "surfaces"):
                if opt in sel and sel[opt] in (None, "", [], {}):
                    del sel[opt]
    for b in d.get("bodies", []):
        for opt in ("emissivity", "thickness"):
            if b.get(opt) in (None, ""):
                b.pop(opt, None)
        if not b.get("assume_lumped"):
            b.pop("assume_lumped", None)
    for sec in ("discretisation", "radiation", "environment", "checks"):
        if sec in d:
            d[sec] = {k: v for k, v in d[sec].items() if v not in (None, "")}
            if not d[sec] and sec == "checks":
                del d[sec]
    out = d.get("outputs")
    if out is not None:
        profs = []
        for p in out.get("profiles", []) or []:
            if p.get("start") is not None and p.get("end") is not None:
                profs.append({k: v for k, v in p.items() if v not in (None, "", [])})
        out["profiles"] = profs
        if not profs:
            out.pop("profiles")
    return d


class State:
    def __init__(self, path):
        self.lock = threading.Lock()
        if path and os.path.isdir(path):
            self.case_dir = os.path.abspath(path)
            self.case_path = os.path.join(self.case_dir, "case.yaml")
        elif path:
            self.case_path = os.path.abspath(path)
            self.case_dir = os.path.dirname(self.case_path)
        else:
            self.case_dir = os.getcwd()
            self.case_path = os.path.join(self.case_dir, "case.yaml")
        if os.path.exists(self.case_path):
            with open(self.case_path) as f:
                self.case = yaml.safe_load(f) or {}
        else:
            self.case = {"units": "mm", "environment": {"air_temperature": 293.15, "gravity": [0, 0, -9.81],
                                                        "flow_velocity": [0, 0, 0], "convection": True},
                         "bodies": []}
        self.case.setdefault("bodies", [])
        self.scene = None
        self.scene_key = None
        self.job = dict(state="idle", log=[], error=None, started=None, finished=None)
        self.model = None
        self.results = None
        self.transient = None

    # ------------------------------------------------------------- geometry
    def scene_key_of(self, d):
        bodies = [(b.get("name"), b.get("mesh"), b.get("thickness"),
                   os.path.getmtime(os.path.join(self.case_dir, b["mesh"]))
                   if b.get("mesh") and os.path.exists(os.path.join(self.case_dir, b["mesh"])) else 0)
                  for b in d.get("bodies", [])]
        disc = d.get("discretisation", {}) or {}
        return json.dumps([d.get("units", "m"), bodies, disc.get("facet_size")], default=str)

    def build_scene(self):
        from ..geometry import Scene
        d = clean_case(self.case)
        if not d.get("bodies"):
            raise ValueError("No bodies yet: add a mesh file.")
        key = self.scene_key_of(d)
        if self.scene is not None and key == self.scene_key:
            return self.scene
        geo = {k: v for k, v in d.items() if k in ("units", "bodies", "discretisation")}
        geo["bodies"] = [{k: v for k, v in b.items() if k in ("name", "mesh", "thickness", "material")}
                         for b in d["bodies"]]
        case = Case.from_dict(geo, base_dir=self.case_dir)
        s = Scene(case)
        s.build_patches()
        self.scene, self.scene_key = s, key
        return s


def geometry_payload(scene, scale):
    V = scene.mesh.vertices
    F = scene.mesh.faces
    fp = scene.face_patch
    a, b = scene.adj[:, 0], scene.adj[:, 1]
    cut = fp[a] != fp[b]
    edges = _adj_edges(scene)[cut]          # patch outlines (vertex pairs)
    return dict(
        nf=int(scene.nf), nv=int(len(V)),
        vertices=b64(V, np.float32), faces=b64(F, np.uint32),
        face_body=b64(scene.face_body, np.uint16), face_patch=b64(fp, np.uint32),
        normals=b64(scene.normals, np.float32),
        patch_edges=b64(edges.ravel(), np.uint32),
        bodies=[dict(name=bd.name, klass=bd.klass, t_median=bd.t_med, extruded=bd.extruded,
                     auto_method={"shell": "shell", "bulky": "lump", "mixed": "tet"}[bd.klass],
                     faces=int(bd.nf), area=float(bd.mesh.area), volume=float(bd.mesh.volume))
                for bd in scene.bodies],
        patches=[dict(pid=p.pid, body=int(p.body), kind=p.kind, area=float(p.area),
                      normal=p.normal.tolist(), radius=p.radius) for p in scene.patches],
        scale=scale, facet_size=scene.facet_size, size=scene.size,
    )


def _adj_edges(scene):
    """Vertex pairs of every facet-adjacency edge (scene vertex indices)."""
    if hasattr(scene, "_adj_edges"):
        return scene._adj_edges
    out = []
    voff = 0
    for b in scene.bodies:
        out.append(b.mesh.face_adjacency_edges + voff)
        voff += len(b.mesh.vertices)
    scene._adj_edges = np.vstack(out) if out else np.zeros((0, 2), int)
    return scene._adj_edges


def selection_payload(state):
    """Facets selected by every selection of the current case (on the preview scene)."""
    s = state.scene
    d = clean_case(state.case)
    sc = UNITS[d.get("units", "m")]
    out = {}
    for key in SEL_KEYS:
        lst = []
        for sel in d.get(key, []):
            item = dict(faces="", count=0, error=None, pick_patch=[])
            try:
                r = Region.parse(sel)
                if r.box_min is not None:
                    r.box_min, r.box_max = r.box_min * sc, r.box_max * sc
                if r.surfaces is not None:
                    r.surfaces = r.surfaces.copy()
                    r.surfaces[:, :3] *= sc
                    pp = []
                    for row in r.surfaces:
                        one = Region(body=r.body, surfaces=row[None])
                        m1 = one.select(s)
                        pp.append(int(s.face_patch[np.argmax(m1)]) if m1.any() else -1)
                    item["pick_patch"] = pp
                m = r.select(s)
                idx = np.where(m)[0]
                item.update(faces=b64(idx, np.uint32), count=int(len(idx)), area=float(s.areas[m].sum()))
            except Exception as e:  # report per selection, keep the rest working
                item["error"] = str(e)
            lst.append(item)
        out[key] = lst
    return out


def results_payload(model, results_dir):
    s, net, log = model.scene, model.net, model.log
    fn = model.part.face_node
    # worst status per patch / body / node
    patch_st = np.zeros(len(s.patches), int)
    body_st = np.zeros(len(s.bodies), int)
    glob = 0
    checks = []
    name_to_b = {b.name: i for i, b in enumerate(s.bodies)}
    for c in log.sorted():
        code = STATUS_CODE[c.status]
        pid = bid = None
        m = re.match(r"^patch (\d+)", c.scope)
        if m:
            pid = int(m.group(1))
            patch_st[pid] = max(patch_st[pid], code)
        elif c.scope.startswith("body "):
            bid = name_to_b.get(c.scope[5:])
            if bid is not None and c.status != "USER":
                body_st[bid] = max(body_st[bid], code)
        elif c.scope.startswith("contact "):
            names = c.scope[len("contact "):].split(" <-> ")
            for nm in names:
                if nm in name_to_b:
                    body_st[name_to_b[nm]] = max(body_st[name_to_b[nm]], code if c.status != "USER" else 0)
        elif c.status in ("FAIL",) and c.category in ("solver",):
            glob = max(glob, code)
        checks.append(dict(category=c.category, check=c.check, scope=c.scope, status=c.status,
                           value=c.value, limit=c.limit, message=c.message, patch=pid, body=bid))
    rng = max(model.Tfine.max(), model.T.max()) - min(model.Tfine.min(), model.T.min(), model.T_air)
    tol = max(model.case.tolerance_K, model.case.tolerance_rel * rng)
    node_st = np.where(model.stats["spread"] > tol, STATUS_CODE["WARN"], 0)
    face_st = np.maximum.reduce([patch_st[s.face_patch], body_st[s.face_body], node_st[fn],
                                 np.full(s.nf, glob)])
    nb = model.part.node_body()
    nodes = [dict(T=float(model.T[i]), fine=float(model.stats["fine_mean"][i]),
                  spread=float(model.stats["spread"][i]), area=float(net.area[i]), C=float(net.C[i]),
                  Q=float(net.Q[i]), fixed=bool(net.fixed[i]), Gc=float(model.Gc[i]),
                  body=s.bodies[nb[i]].name, method=model.methods[nb[i]], nfaces=int(len(model.part.nodes[i])))
             for i in range(net.n)]
    b = model.last_balance
    a, bb = s.adj[:, 0], s.adj[:, 1]
    cut = fn[a] != fn[bb]
    node_edges = _adj_edges(s)[cut]
    return dict(
        geometry=geometry_payload(s, model.case.scale),
        T_node=b64(model.T[fn], np.float32), T_fine=b64(model.Tfine, np.float32),
        h=b64(model.hf, np.float32), node=b64(fn, np.uint32), status=b64(face_st, np.uint8),
        hidden=b64(s.hidden, np.uint8), node_edges=b64(node_edges.ravel(), np.uint32),
        patch_status=patch_st.tolist(), body_status=body_st.tolist(),
        nodes=nodes, checks=checks, counts=log.counts(), worst=log.worst(),
        summary=dict(Tmax=float(model.T.max()), Tmin=float(model.T.min()), Tfine_max=float(model.Tfine.max()),
                     T_air=model.T_air, T_rad=model.T_rad, balance=jsonable(b), n_nodes=int(net.n),
                     n_facets=int(s.nf), rays=int(model.rad["total"]), tol=float(tol),
                     methods=[dict(body=bd.name, method=model.methods[i]) for i, bd in enumerate(s.bodies)]),
        timing=jsonable(model.timing), history=jsonable(model.history),
        sensitivity=jsonable(getattr(model, "sens", []) or []),
        results_dir=results_dir,
        figures=jsonable(getattr(model, "figures", [])), figure_errors=getattr(model, "figure_errors", []),
        stamp=time.time(),
    )


def run_job(state, opts):
    from ..model import ThermalModel
    from ..report import write_outputs
    job = state.job

    def say(msg):
        job["log"].append(f"{time.time() - job['started']:6.1f}s  {msg}")

    try:
        d = clean_case(state.case, drop_empty=True)
        case = Case.from_dict(d, base_dir=state.case_dir)
        t0 = time.perf_counter()
        m = ThermalModel(case, verbose=False, progress=say)
        m.run()
        if opts.get("sensitivity", True):
            say("sensitivity study")
            ts = time.perf_counter()
            m.sensitivity()
            m.timing["sensitivity study"] = time.perf_counter() - ts
        tr = None
        if opts.get("transient"):
            t_end, dt = float(opts["transient"][0]), float(opts["transient"][1])
            say(f"transient {t_end:g} s, dt {dt:g} s")
            ts = time.perf_counter()
            tr = m.solve_transient(m.net, t_end, dt, T0=case.air_temperature,
                                   save_every=max(1, int(round(t_end / dt / 200))))
            m.timing["transient"] = time.perf_counter() - ts
        m.timing["total"] = time.perf_counter() - t0
        out = os.path.splitext(state.case_path)[0] + "_results"
        say(f"writing results to {out}")
        write_outputs(m, out, tr)
        with state.lock:
            state.model = m
            state.transient = tr
            state.results = results_payload(m, out)
            if tr is not None:
                t, H = tr
                state.results["transient"] = dict(t=t.tolist(), Tmax=H.max(1).tolist(),
                                                  Tmin=H.min(1).tolist())
        c = m.log.counts()
        say(f"done: T max {m.T.max():.2f} K ({m.T.max() - 273.15:.2f} C), {m.net.n} nodes, "
            + ", ".join(f"{k} {v}" for k, v in c.items() if v))
        job["state"] = "done"
    except Exception as e:
        job["error"] = f"{type(e).__name__}: {e}"
        job["log"].append(traceback.format_exc())
        job["state"] = "error"
    job["finished"] = time.time()


class Handler(BaseHTTPRequestHandler):
    state: State = None

    def log_message(self, fmt, *args):  # quiet
        pass

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(jsonable(body)).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self):
        n = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        st = self.state
        u = urlparse(self.path)
        p = u.path
        try:
            if p in ("/", "/index.html"):
                return self._file(os.path.join(STATIC, "index.html"))
            if p.startswith("/static/"):
                f = os.path.normpath(os.path.join(STATIC, unquote(p[len("/static/"):])))
                if not f.startswith(STATIC):
                    return self._send(403, {"error": "forbidden"})
                return self._file(f)
            if p.startswith("/results/"):
                out = os.path.splitext(st.case_path)[0] + "_results"
                f = os.path.normpath(os.path.join(out, unquote(p[len("/results/"):])))
                if not f.startswith(out):
                    return self._send(403, {"error": "forbidden"})
                return self._file(f)
            if p == "/api/case":
                files = sorted(f for f in os.listdir(st.case_dir)
                               if os.path.splitext(f)[1].lower() in (".stl", ".obj", ".ply", ".off", ".glb", ".gltf"))
                lim = Limits()
                limits = [dict(key=k, default=getattr(lim, k)) for k in lim.__dataclass_fields__]
                return self._send(200, dict(case=st.case, path=st.case_path, dir=st.case_dir,
                                            materials=sorted(MATERIALS), mesh_files=files, units=sorted(UNITS),
                                            limits=limits))
            if p == "/api/status":
                since = int(parse_qs(u.query).get("since", ["0"])[0])
                j = st.job
                return self._send(200, dict(state=j["state"], log=j["log"][since:], n=len(j["log"]),
                                            error=j["error"]))
            if p == "/api/results":
                if st.results is None:
                    return self._send(200, {"none": True})
                return self._send(200, st.results)
            return self._send(404, {"error": "not found"})
        except Exception as e:
            return self._send(500, {"error": f"{type(e).__name__}: {e}"})

    def _file(self, f):
        if not os.path.isfile(f):
            return self._send(404, {"error": "not found"})
        ctype = mimetypes.guess_type(f)[0] or "application/octet-stream"
        if f.endswith(".js"):
            ctype = "text/javascript"
        with open(f, "rb") as fh:
            return self._send(200, fh.read(), ctype)

    def do_POST(self):
        st = self.state
        u = urlparse(self.path)
        p = u.path
        try:
            if p == "/api/case":
                st.case = self._json()["case"]
                return self._send(200, {"ok": True})
            if p == "/api/validate":
                Case.from_dict(clean_case(st.case), base_dir=st.case_dir)
                return self._send(200, {"ok": True})
            if p == "/api/geometry":
                if "case" in (body := self._json()):
                    st.case = body["case"]
                t0 = time.perf_counter()
                s = st.build_scene()
                g = geometry_payload(s, UNITS[st.case.get("units", "m")])
                g["seconds"] = time.perf_counter() - t0
                return self._send(200, g)
            if p == "/api/selections":
                if "case" in (body := self._json()):
                    st.case = body["case"]
                if st.scene is None:
                    st.build_scene()
                return self._send(200, selection_payload(st))
            if p == "/api/save":
                body = self._json()
                if "case" in body:
                    st.case = body["case"]
                path = body.get("path") or st.case_path
                if not os.path.isabs(path):
                    path = os.path.join(st.case_dir, path)
                with open(path, "w") as f:
                    f.write("# written by the thermcircuit GUI\n")
                    yaml.safe_dump(jsonable(clean_case(st.case, drop_empty=True)), f, sort_keys=False,
                                   default_flow_style=None)
                st.case_path = path
                return self._send(200, {"ok": True, "path": path})
            if p == "/api/upload":
                name = os.path.basename(parse_qs(u.query).get("name", ["mesh.stl"])[0])
                n = int(self.headers.get("Content-Length", 0))
                data = self.rfile.read(n)
                with open(os.path.join(st.case_dir, name), "wb") as f:
                    f.write(data)
                return self._send(200, {"ok": True, "name": name})
            if p == "/api/plots":
                body = self._json()
                if "case" in body:
                    st.case = body["case"]
                if st.model is None:
                    return self._send(409, {"error": "run the model first"})
                from ..report import make_figures
                c = Case.from_dict(clean_case(st.case, drop_empty=True), base_dir=st.case_dir)
                m = st.model
                m.case.profiles, m.case.circuits = c.profiles, c.circuits
                m.case.circuit_capacitors = c.circuit_capacitors
                out = os.path.splitext(st.case_path)[0] + "_results"
                os.makedirs(out, exist_ok=True)
                figs, errs = make_figures(m, out, getattr(st, "transient", None))
                st.results["figures"], st.results["figure_errors"] = jsonable(figs), errs
                st.results["stamp"] = time.time()
                return self._send(200, dict(figures=jsonable(figs), figure_errors=errs, stamp=st.results["stamp"]))
            if p == "/api/run":
                body = self._json()
                if "case" in body:
                    st.case = body["case"]
                if st.job["state"] == "running":
                    return self._send(409, {"error": "a run is already in progress"})
                Case.from_dict(clean_case(st.case, drop_empty=True), base_dir=st.case_dir)  # validate first
                st.job = dict(state="running", log=[], error=None, started=time.time(), finished=None)
                threading.Thread(target=run_job, args=(st, body.get("options", {})), daemon=True).start()
                return self._send(200, {"ok": True})
            return self._send(404, {"error": "not found"})
        except Exception as e:
            return self._send(400, {"error": f"{type(e).__name__}: {e}"})


def main(argv=None):
    ap = argparse.ArgumentParser(prog="thermcircuit gui", description="ThermCircuit 3D GUI (runs in your browser)")
    ap.add_argument("case", nargs="?", help="case YAML, or a folder (case.yaml is created there)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    Handler.state = State(a.case)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    url = f"http://{a.host}:{a.port}/"
    print(f"ThermCircuit GUI at {url}  (case: {Handler.state.case_path})  Ctrl+C to stop", flush=True)
    if not a.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
