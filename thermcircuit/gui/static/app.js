// ThermCircuit GUI.  All physics runs in the Python server; this file draws the
// facet mesh, picks surfaces and edits the case.
import * as THREE from "three";
import { OrbitControls } from "three/addons/OrbitControls.js";
import { computeBoundsTree, disposeBoundsTree, acceleratedRaycast } from "three-mesh-bvh";

THREE.BufferGeometry.prototype.computeBoundsTree = computeBoundsTree;
THREE.BufferGeometry.prototype.disposeBoundsTree = disposeBoundsTree;
THREE.Mesh.prototype.raycast = acceleratedRaycast;

// ------------------------------------------------------------------ state
const S = {
  case: null, meta: null, geo: null, sel: null, res: null,
  active: null,              // {key, index} selection being picked
  picked: -1,                // facet shown in the inspector
  focus: null,               // Uint8Array facet mask highlighted from a check
  dirtyGeo: true,
};
const SEL = {
  loads: { label: "Heat loads", unit: "W", field: "power", color: [0.95, 0.33, 0.25], def: 10 },
  fixed_temperatures: { label: "Fixed temperatures", unit: "K", field: "temperature", color: [0.25, 0.55, 1.0], def: 300 },
  convection_overrides: { label: "Convection h overrides", unit: "W/m²K", field: "h", color: [0.2, 0.8, 0.45], def: 10 },
  emissivity_overrides: { label: "Emissivity overrides", unit: "–", field: "emissivity", color: [0.7, 0.45, 0.95], def: 0.9 },
  lumped_regions: { label: "Lumped regions (isothermal, not checked)", unit: "", field: null, color: [0.95, 0.55, 0.85], def: null },
};
const STATUS = ["PASS", "USER", "WARN", "ASSUMED", "FAIL"];
const STATUS_RGB = [[0.25, 0.72, 0.31], [0.55, 0.6, 0.66], [0.89, 0.70, 0.25], [0.94, 0.53, 0.24], [0.97, 0.32, 0.29]];
const $ = (id) => document.getElementById(id);
const el = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "html") e.innerHTML = v;
    else e.setAttribute(k, v);
  }
  for (const c of kids) if (c != null) e.append(c);
  return e;
};

// ------------------------------------------------------------------ api
async function api(path, body) {
  const opt = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const r = await fetch(path, opt);
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}
function dec(b64, Type) {
  const bin = atob(b64);
  const u = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
  return new Type(u.buffer);
}
function log(msg) { const l = $("log"); l.textContent += msg + "\n"; l.scrollTop = l.scrollHeight; }
function busy(on, text = "working…") { $("busy").classList.toggle("hidden", !on); $("busyText").textContent = text; }
function setStatus(state, text) { const p = $("status"); p.className = "pill " + state; p.textContent = text || state; }

// ------------------------------------------------------------------ three.js
const canvas = $("c");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0f1115);
const camera = new THREE.PerspectiveCamera(40, 1, 1e-4, 1e4);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xffffff, 0x334455, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.4);
camera.add(sun); sun.position.set(0.4, 0.8, 1);
scene.add(camera);
let mesh = null, patchLines = null, nodeLines = null;
const material = new THREE.MeshLambertMaterial({ vertexColors: true, side: THREE.DoubleSide,
  polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 });
const lineMat = new THREE.LineBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.55 });
const nodeLineMat = new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.6 });

function resize() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / Math.max(h, 1);
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);
function animate() { controls.update(); renderer.render(scene, camera); requestAnimationFrame(animate); }

function buildMesh(g) {
  // decode once and keep typed arrays
  g.V = dec(g.vertices, Float32Array);
  g.F = dec(g.faces, Uint32Array);
  g.FB = dec(g.face_body, Uint16Array);
  g.FP = dec(g.face_patch, Uint32Array);
  g.N = dec(g.normals, Float32Array);
  const nf = g.nf;
  const pos = new Float32Array(nf * 9);
  for (let f = 0; f < nf; f++)
    for (let k = 0; k < 3; k++) {
      const v = g.F[3 * f + k];
      pos[9 * f + 3 * k] = g.V[3 * v]; pos[9 * f + 3 * k + 1] = g.V[3 * v + 1]; pos[9 * f + 3 * k + 2] = g.V[3 * v + 2];
    }
  g.centroid = (f) => [0, 1, 2].map((d) => (pos[9 * f + d] + pos[9 * f + 3 + d] + pos[9 * f + 6 + d]) / 3);
  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geom.setAttribute("color", new THREE.BufferAttribute(new Float32Array(nf * 9), 3));
  geom.computeVertexNormals();
  geom.computeBoundsTree();
  if (mesh) { scene.remove(mesh); mesh.geometry.disposeBoundsTree(); mesh.geometry.dispose(); }
  mesh = new THREE.Mesh(geom, material);
  scene.add(mesh);
  if (patchLines) { scene.remove(patchLines); patchLines.geometry.dispose(); patchLines = null; }
  patchLines = makeLines(g, dec(g.patch_edges, Uint32Array), lineMat);
  patchLines.visible = $("optPatchEdges").checked;
  scene.add(patchLines);
  if (nodeLines) { scene.remove(nodeLines); nodeLines.geometry.dispose(); nodeLines = null; }
  // camera "up" follows gravity
  const gv = (S.case.environment && S.case.environment.gravity) || [0, 0, -9.81];
  const n = Math.hypot(...gv);
  if (n > 0) camera.up.set(-gv[0] / n, -gv[1] / n, -gv[2] / n);
  S.geo = g;
}
function makeLines(g, E, mat) {
  const p = new Float32Array(E.length * 3);
  for (let i = 0; i < E.length; i++) { const v = E[i]; p[3 * i] = g.V[3 * v]; p[3 * i + 1] = g.V[3 * v + 1]; p[3 * i + 2] = g.V[3 * v + 2]; }
  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(p, 3));
  return new THREE.LineSegments(geom, mat);
}
function fit() {
  if (!mesh) return;
  mesh.geometry.computeBoundingSphere();
  const s = mesh.geometry.boundingSphere;
  const up = camera.up.clone();
  let side = new THREE.Vector3(1, -1.3, 0.6);
  side.addScaledVector(up, 0.9 - side.dot(up)).normalize();
  const d = s.radius / Math.sin(THREE.MathUtils.degToRad(camera.fov / 2)) * 1.05;
  camera.position.copy(s.center).addScaledVector(side, d);
  camera.near = d / 1000; camera.far = d * 100; camera.updateProjectionMatrix();
  controls.target.copy(s.center); controls.update();
}

// ------------------------------------------------------------------ colours
function hashColor(i) {
  const h = ((i * 0.618033988749895) % 1 + 1) % 1;
  return new THREE.Color().setHSL(h, 0.55, 0.55).toArray();
}
function turbo(t) { // Google Turbo, polynomial approximation
  t = Math.min(1, Math.max(0, t));
  const r = 0.13572138 + t * (4.6153926 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))));
  const g = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))));
  const b = 0.1066733 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))));
  return [r, g, b].map((x) => Math.min(1, Math.max(0, x)));
}
function recolor() {
  if (!mesh || !S.geo) return;
  const g = S.geo, nf = g.nf, mode = $("colorMode").value;
  const col = mesh.geometry.getAttribute("color").array;
  let fc = new Float32Array(nf * 3);
  const legend = $("legend");
  legend.classList.add("hidden");
  const set = (f, c) => { fc[3 * f] = c[0]; fc[3 * f + 1] = c[1]; fc[3 * f + 2] = c[2]; };
  const R = S.res;
  if (mode === "body") {
    for (let f = 0; f < nf; f++) set(f, hashColor(g.FB[f] + 3));
    showCats(g.bodies.map((b, i) => [b.name, hashColor(i + 3)]));
  } else if (mode === "patch") {
    for (let f = 0; f < nf; f++) set(f, hashColor(g.FP[f]));
  } else if (mode === "node" && R) {
    for (let f = 0; f < nf; f++) set(f, hashColor(R.node[f] + 11));
  } else if ((mode === "Tnode" || mode === "Tfine" || mode === "h") && R) {
    const a = mode === "Tnode" ? R.T_node : mode === "Tfine" ? R.T_fine : R.h;
    let lo = Infinity, hi = -Infinity;
    for (let f = 0; f < nf; f++) { if (mode === "h" && R.hidden[f]) continue; lo = Math.min(lo, a[f]); hi = Math.max(hi, a[f]); }
    if (mode !== "h") { lo = Math.min(R.Tnode_min, R.Tfine_min); hi = Math.max(R.Tnode_max, R.Tfine_max); }
    const span = Math.max(hi - lo, 1e-9);
    for (let f = 0; f < nf; f++) set(f, mode === "h" && R.hidden[f] ? [0.3, 0.3, 0.3] : turbo((a[f] - lo) / span));
    showBar(lo, hi, mode === "h" ? "h, W/m²K" : "temperature");
  } else if (mode === "valid" && R) {
    for (let f = 0; f < nf; f++) set(f, STATUS_RGB[R.status[f]]);
    showCats(STATUS.map((s, i) => [s + (s === "USER" ? " (your input)" : ""), STATUS_RGB[i]]));
  } else { // bc
    for (let f = 0; f < nf; f++) set(f, [0.62, 0.65, 0.7]);
    const cats = [];
    if (S.sel) for (const [key, lst] of Object.entries(S.sel)) {
      lst.forEach((item, i) => {
        if (!item.idx) return;
        const isActive = S.active && S.active.key === key && S.active.index === i;
        const c = isActive ? [1.0, 0.83, 0.24] : SEL[key].color;
        for (const f of item.idx) set(f, c);
      });
      if (lst.length) cats.push([SEL[key].label, SEL[key].color]);
    }
    if (S.active) cats.push(["selection being picked", [1.0, 0.83, 0.24]]);
    showCats(cats);
  }
  if (S.focus) for (let f = 0; f < nf; f++) {
    if (S.focus[f]) set(f, [1, 0.2, 0.9]);
    else { const gr = 0.22 * (fc[3 * f] + fc[3 * f + 1] + fc[3 * f + 2]) / 3 + 0.08; fc[3 * f] = fc[3 * f + 1] = fc[3 * f + 2] = gr; }
  }
  if (S.picked >= 0 && !S.active) set(S.picked, [1, 1, 1]);
  for (let f = 0; f < nf; f++) for (let k = 0; k < 3; k++) {
    col[9 * f + 3 * k] = fc[3 * f]; col[9 * f + 3 * k + 1] = fc[3 * f + 1]; col[9 * f + 3 * k + 2] = fc[3 * f + 2];
  }
  mesh.geometry.getAttribute("color").needsUpdate = true;
}
function fmtT(K) { return $("optCelsius").checked ? (K - 273.15).toFixed(2) + " °C" : K.toFixed(2) + " K"; }
function showBar(lo, hi, what) {
  const L = $("legend");
  L.classList.remove("hidden");
  const stops = Array.from({ length: 11 }, (_, i) => { const c = turbo(i / 10); return `rgb(${c.map((x) => Math.round(255 * x))}) ${i * 10}%`; });
  const f = what === "temperature" ? fmtT : (x) => x.toFixed(1);
  L.innerHTML = `<div>${what}</div><div class="bar" style="background:linear-gradient(90deg,${stops})"></div>
    <div class="ends"><span>${f(lo)}</span><span>${f((lo + hi) / 2)}</span><span>${f(hi)}</span></div>`;
}
function showCats(cats) {
  if (!cats.length) return;
  const L = $("legend");
  L.classList.remove("hidden");
  L.innerHTML = cats.map(([n, c]) => `<div class="cat"><span class="swatch" style="background:rgb(${c.map((x) => Math.round(255 * x))})"></span>${n}</div>`).join("");
}

// ------------------------------------------------------------------ picking
const ray = new THREE.Raycaster();
ray.firstHitOnly = true;
let downXY = null;
canvas.addEventListener("pointerdown", (e) => { downXY = [e.clientX, e.clientY]; });
canvas.addEventListener("pointerup", (e) => {
  if (!downXY || Math.hypot(e.clientX - downXY[0], e.clientY - downXY[1]) > 4) return;
  const hit = pickHit(e);
  if (!hit) return;
  const f = Math.floor(hit.face.a / 3);   // non-indexed: vertices 3f..3f+2 belong to facet f
  if (S.active && S.active.kind === "profile") pickProfilePoint(hit.point);
  else if (S.active) togglePick(f);
  else { S.picked = f; inspect(f); recolor(); }
});
function pickHit(e) {
  if (!mesh) return null;
  const r = canvas.getBoundingClientRect();
  const p = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  ray.setFromCamera(p, camera);
  return ray.intersectObject(mesh)[0] || null;
}
function pickFacet(e) { const h = pickHit(e); return h ? Math.floor(h.face.a / 3) : -1; }
window.__pickAt = (x, y) => pickFacet({ clientX: x, clientY: y }); // for automated tests

async function togglePick(f) {
  const { key, index } = S.active;
  const sel = S.case[key][index];
  const g = S.geo, pid = g.FP[f], item = S.sel && S.sel[key] && S.sel[key][index];
  sel.surfaces = sel.surfaces || [];
  const pp = (item && item.pick_patch) || [];
  const hits = pp.map((p, i) => (p === pid ? i : -1)).filter((i) => i >= 0);
  if (hits.length) sel.surfaces = sel.surfaces.filter((_, i) => !hits.includes(i));
  else {
    if (sel.body && g.bodies[g.FB[f]].name !== sel.body) { log(`that surface is on '${g.bodies[g.FB[f]].name}', but this selection is limited to body '${sel.body}'`); return; }
    const c = g.centroid(f), n = [g.N[3 * f], g.N[3 * f + 1], g.N[3 * f + 2]];
    sel.surfaces.push([...c.map((x) => +(x / g.scale).toPrecision(7)), ...n.map((x) => +x.toFixed(5))]);
  }
  await refreshSelections();
  inspect(f);
}

// ------------------------------------------------------------------ inspector
function inspect(f) {
  const g = S.geo, R = S.res, box = $("inspector");
  if (f < 0 || !g) { box.textContent = "Click a surface."; return; }
  const b = g.bodies[g.FB[f]], p = g.patches[g.FP[f]];
  const rows = [["body", b.name], ["patch", `#${p.pid} ${p.kind}`], ["patch area", `${(p.area * 1e4).toFixed(2)} cm²`],
    ["patch normal", p.normal.map((x) => x.toFixed(2)).join(", ")]];
  if (p.radius) rows.push(["radius", `${(p.radius / g.scale).toPrecision(4)} ${S.case.units}`]);
  rows.push(["facet", f]);
  const inSel = [];
  if (S.sel) for (const [key, lst] of Object.entries(S.sel)) lst.forEach((it, i) => { if (it.set && it.set.has(f)) inSel.push(SEL[key].field ? `${SEL[key].label.replace(/s$/, "")} #${i + 1}: ${S.case[key][i][SEL[key].field]} ${SEL[key].unit}` : `lumped region '${S.case[key][i].name || "#" + (i + 1)}'`); });
  if (inSel.length) rows.push(["in selection", inSel.join("<br>")]);
  let html = `<div class="kv">${rows.map(([k, v]) => `<div>${k}</div><div>${v}</div>`).join("")}</div>`;
  if (R && R.geometry.nf === g.nf) {
    const n = R.node[f], nd = R.nodes[n];
    html += `<h4>Result</h4><div class="kv">
      <div>node</div><div>#${n} (${nd.method}, ${nd.nfaces} facets)</div>
      <div>node temperature</div><div><b>${fmtT(nd.T)}</b></div>
      <div>this facet (fine)</div><div>${fmtT(R.T_fine[f])}</div>
      <div>spread in node</div><div>${nd.spread.toFixed(2)} K</div>
      <div>convection h</div><div>${R.hidden[f] ? "– (contact face)" : R.h[f].toFixed(2) + " W/m²K"}</div>
      <div>node load</div><div>${nd.Q.toFixed(3)} W${nd.fixed ? " (fixed T)" : ""}</div>
      <div>status here</div><div><span class="status st-${STATUS[R.status[f]]}">${STATUS[R.status[f]]}</span></div></div>`;
    const bi = g.FB[f];
    const mine = R.checks.filter((c) => c.patch === p.pid || c.body === bi);
    html += `<h4>Checks for this patch and body</h4>` + checkList(mine.filter((c) => c.status !== "PASS").concat(mine.filter((c) => c.status === "PASS")), false);
  }
  box.innerHTML = html;
}
function checkList(list, clickable) {
  if (!list.length) return `<p class="muted">none</p>`;
  return list.map((c, i) => `<div class="check" ${clickable ? `data-ci="${c._i}"` : ""}>
    <span class="status st-${c.status}">${c.status}</span> <b>${c.check}</b>
    <div class="msg">${c.scope}${c.value != null ? ` · value ${(+c.value).toPrecision(4)}` : ""}${c.limit ? ` (limit ${c.limit})` : ""}${c.message ? "<br>" + c.message : ""}</div></div>`).join("");
}

// ------------------------------------------------------------------ panels
function num(v) { return v === "" || v == null ? null : Number(v); }
function field(label, value, onchange, attrs = {}) {
  const inp = el("input", { type: attrs.type || "number", step: "any", ...attrs });
  inp.value = value ?? "";
  inp.addEventListener("change", () => onchange(attrs.type === "text" ? inp.value : num(inp.value)));
  return el("div", { class: "row" }, el("label", {}, label), inp);
}
function vec(label, arr, onchange) {
  const r = el("div", { class: "row vec" }, el("label", {}, label));
  arr = arr || [0, 0, 0];
  for (let k = 0; k < 3; k++) {
    const inp = el("input", { type: "number", step: "any" });
    inp.value = arr[k];
    inp.addEventListener("change", () => { arr[k] = Number(inp.value); onchange(arr); });
    r.append(inp);
  }
  return r;
}
function selectRow(label, options, value, onchange, cls = "wide") {
  const s = el("select", { class: cls });
  for (const o of options) { const op = el("option", { value: o[0] }, o[1]); if (String(o[0]) === String(value)) op.selected = true; s.append(op); }
  s.addEventListener("change", () => onchange(s.value));
  return el("div", { class: "row" }, el("label", {}, label), s);
}
function geoChanged() { S.dirtyGeo = true; $("btnGeom").classList.add("primary"); }

function renderSetup() {
  const c = S.case, t = $("tab-setup");
  c.environment = c.environment || {};
  const env = c.environment;
  t.innerHTML = "";
  const fs1 = el("fieldset", {}, el("legend", {}, "Units & environment"));
  fs1.append(selectRow("length units", S.meta.units.map((u) => [u, u]), c.units || "m", (v) => { c.units = v; geoChanged(); }, ""));
  fs1.append(field("air T (K)", env.air_temperature ?? 293.15, (v) => (env.air_temperature = v)));
  fs1.append(field("radiation env T (K)", env.radiation_temperature, (v) => (env.radiation_temperature = v), { placeholder: "= air" }));
  fs1.append(vec("gravity (m/s²)", env.gravity || (env.gravity = [0, 0, -9.81]), (a) => (env.gravity = a)));
  fs1.append(vec("free stream (m/s)", env.flow_velocity || (env.flow_velocity = [0, 0, 0]), (a) => (env.flow_velocity = a)));
  const cv = el("input", { type: "checkbox" }); cv.checked = env.convection !== false;
  cv.addEventListener("change", () => (env.convection = cv.checked));
  fs1.append(el("div", { class: "row" }, el("label", {}, "convection"), cv, el("span", { class: "muted" }, "off = vacuum")));
  t.append(fs1);

  const fs2 = el("fieldset", {}, el("legend", {}, "Bodies"));
  c.bodies.forEach((b, i) => {
    const gb = S.geo && S.geo.bodies[i] && S.geo.bodies[i].name === b.name ? S.geo.bodies[i] : null;
    const card = el("div", { class: "card" });
    card.append(el("div", { class: "head" }, el("span", { class: "swatch", style: `background:rgb(${hashColor(i + 3).map((x) => Math.round(255 * x))})` }),
      el("span", { class: "title" }, b.name),
      gb ? el("span", { class: "muted" }, `${gb.klass} → ${gb.auto_method}`) : null,
      el("button", { class: "small", onclick: () => { c.bodies.splice(i, 1); geoChanged(); renderAll(); } }, "×")));
    card.append(field("name", b.name, (v) => { b.name = v; geoChanged(); renderAll(); }, { type: "text" }));
    card.append(selectRow("mesh file", S.meta.mesh_files.map((m) => [m, m]), b.mesh, (v) => { b.mesh = v; geoChanged(); }));
    const isCustom = typeof b.material === "object";
    card.append(selectRow("material", [...S.meta.materials.map((m) => [m, m]), ["__custom", "custom…"]], isCustom ? "__custom" : b.material || "aluminium_6061",
      (v) => { b.material = v === "__custom" ? { k: 100, rho: 2700, cp: 900 } : v; renderSetup(); }));
    if (isCustom) for (const [k, lab] of [["k", "k (W/mK)"], ["rho", "ρ (kg/m³)"], ["cp", "cp (J/kgK)"]]) card.append(field(lab, b.material[k], (v) => (b.material[k] = v)));
    card.append(field("emissivity", b.emissivity, (v) => (b.emissivity = v), { placeholder: "0.9 assumed" }));
    card.append(selectRow("method", [["auto", "auto"], ["shell", "shell"], ["lump", "lump"], ["bem", "BEM"], ["tet", "tet mesh"]], b.method || "auto", (v) => (b.method = v)));
    card.append(field(`thickness (${c.units || "m"})`, b.thickness, (v) => { b.thickness = v; geoChanged(); }, { placeholder: "open surfaces" }));
    const al = el("input", { type: "checkbox" }); al.checked = !!b.assume_lumped;
    al.addEventListener("change", () => { b.assume_lumped = al.checked; if (al.checked) b.method = "lump"; renderSetup(); });
    card.append(el("div", { class: "row" }, el("label", {}, "assume lumped"), al, el("span", { class: "muted" }, "one node, Biot check skipped")));
    fs2.append(card);
  });
  const fsel = el("select", {}, el("option", { value: "" }, "add body from file…"), ...S.meta.mesh_files.map((m) => el("option", { value: m }, m)));
  fsel.addEventListener("change", () => { if (!fsel.value) return; addBody(fsel.value); });
  const up = el("input", { type: "file", accept: ".stl,.obj,.ply,.off,.glb,.gltf", class: "hidden" });
  up.addEventListener("change", async () => {
    const file = up.files[0]; if (!file) return;
    busy(true, "uploading " + file.name);
    await fetch("/api/upload?name=" + encodeURIComponent(file.name), { method: "POST", body: await file.arrayBuffer() });
    S.meta = await api("/api/case"); S.meta.case = undefined;
    busy(false); addBody(file.name);
  });
  fs2.append(el("div", { class: "row" }, fsel, el("button", { onclick: () => up.click() }, "upload mesh…"), up));
  t.append(fs2);

  const fs3 = el("fieldset", {}, el("legend", {}, "Contacts between bodies"));
  c.contacts = c.contacts || [];
  const names = c.bodies.map((b) => [b.name, b.name]);
  c.contacts.forEach((ct, i) => {
    const card = el("div", { class: "card" });
    card.append(el("div", { class: "head" }, el("span", { class: "title" }, `contact #${i + 1}`), el("button", { class: "small", onclick: () => { c.contacts.splice(i, 1); renderSetup(); } }, "×")));
    card.append(selectRow("body A", names, ct.bodies[0], (v) => (ct.bodies[0] = v)));
    card.append(selectRow("body B", names, ct.bodies[1], (v) => (ct.bodies[1] = v)));
    card.append(field("conductance (W/m²K)", ct.conductance, (v) => (ct.conductance = v)));
    fs3.append(card);
  });
  fs3.append(el("div", { class: "row" }, el("button", { onclick: () => { if (c.bodies.length >= 2) { c.contacts.push({ bodies: [c.bodies[0].name, c.bodies[1].name], conductance: 1000 }); renderSetup(); } } }, "+ contact"),
    el("span", { class: "muted" }, "contacts are detected automatically; set their conductance here")));
  fs3.append(field("default (W/m²K)", c.default_contact_conductance, (v) => (c.default_contact_conductance = v), { placeholder: "1000 assumed" }));
  t.append(fs3);

  const d = (c.discretisation = c.discretisation || {});
  const fs4 = el("fieldset", {}, el("legend", {}, "Discretisation & accuracy"));
  const u = c.units || "m";
  fs4.append(field(`facet size (${u})`, d.facet_size, (v) => { d.facet_size = v; geoChanged(); }, { placeholder: "auto" }));
  fs4.append(field(`initial node (${u})`, d.initial_node_size, (v) => (d.initial_node_size = v), { placeholder: "auto" }));
  fs4.append(field(`min node (${u})`, d.min_node_size, (v) => (d.min_node_size = v), { placeholder: "auto" }));
  fs4.append(field("max nodes", d.max_nodes, (v) => (d.max_nodes = v), { placeholder: "600" }));
  fs4.append(field("max refinements", d.max_iterations, (v) => (d.max_iterations = v), { placeholder: "6" }));
  fs4.append(field("tolerance (K)", d.tolerance_K, (v) => (d.tolerance_K = v), { placeholder: "1.0" }));
  fs4.append(field("tolerance (rel.)", d.tolerance_rel, (v) => (d.tolerance_rel = v), { placeholder: "0.05" }));
  c.radiation = c.radiation || {};
  fs4.append(field("rays", c.radiation.rays, (v) => (c.radiation.rays = v), { placeholder: "2000000" }));
  t.append(fs4);
  c.checks = c.checks || {};
  const fs5 = el("fieldset", {}, el("legend", {}, "Assumption check limits"));
  fs5.append(el("p", { class: "muted" }, "Leave empty for the recommended defaults (shown). Changed limits are listed in the report."));
  for (const L of S.meta.limits || []) fs5.append(field(L.key.replace(/_/g, " "), c.checks[L.key], (v) => { if (v == null) delete c.checks[L.key]; else c.checks[L.key] = v; }, { placeholder: String(L.default) }));
  t.append(fs5);
}
function addBody(file) {
  const base = file.replace(/\.[^.]+$/, "");
  let name = base, k = 2;
  while (S.case.bodies.some((b) => b.name === name)) name = base + "_" + k++;
  S.case.bodies.push({ name, mesh: file, material: "aluminium_6061", method: "auto" });
  geoChanged(); renderAll();
}

function renderBCs() {
  const t = $("tab-bcs"), c = S.case;
  t.innerHTML = "";
  t.append(el("p", { class: "muted" }, "Press ", el("b", {}, "Pick"), " on a selection, then click surfaces in the 3D view to add or remove them (a click selects the whole smooth patch). Press Pick again or Esc to stop. A selection can also be a whole body or a box."));
  for (const [key, m] of Object.entries(SEL)) {
    c[key] = c[key] || [];
    const fs = el("fieldset", {}, el("legend", {}, m.unit ? `${m.label} (${m.unit})` : m.label));
    if (!m.field) fs.append(el("p", { class: "muted" }, "Each region becomes one isothermal node per body. It is never refined and its isothermal assumption is not checked (reported as USER)."));
    c[key].forEach((sel, i) => {
      const active = S.active && S.active.key === key && S.active.index === i;
      const info = S.sel && S.sel[key] && S.sel[key][i];
      const card = el("div", { class: "card" + (active ? " active" : "") });
      card.append(el("div", { class: "head" }, el("span", { class: "swatch", style: `background:rgb(${m.color.map((x) => Math.round(255 * x))})` }),
        el("span", { class: "title" }, `#${i + 1}`),
        el("button", { class: "small" + (active ? " active-pick" : ""), onclick: () => setActive(active ? null : { key, index: i }) }, active ? "Done" : "Pick"),
        el("button", { class: "small", onclick: () => { c[key].splice(i, 1); if (active) S.active = null; refreshSelections(); } }, "×")));
      if (m.field) card.append(field(`${m.field} (${m.unit})`, sel[m.field], (v) => { sel[m.field] = v; }));
      else card.append(field("name", sel.name || `lumped_${i + 1}`, (v) => { sel.name = v; }, { type: "text" }));
      card.append(selectRow("limit to body", [["", "any body"], ...c.bodies.map((b) => [b.name, b.name])], sel.body || "", (v) => { if (v) sel.body = v; else delete sel.body; refreshSelections(); }));
      const nS = (sel.surfaces || []).length;
      const boxOn = !!sel.region;
      const cb = el("input", { type: "checkbox" }); cb.checked = boxOn;
      cb.addEventListener("change", () => { if (cb.checked) sel.region = { min: [-1e9, -1e9, -1e9], max: [1e9, 1e9, 1e9] }; else delete sel.region; refreshSelections(); });
      card.append(el("div", { class: "row" }, el("label", {}, "box filter"), cb));
      if (boxOn) {
        card.append(vec(`min (${c.units})`, sel.region.min, () => refreshSelections()));
        card.append(vec(`max (${c.units})`, sel.region.max, () => refreshSelections()));
      }
      let txt = `${nS} picked surface${nS === 1 ? "" : "s"}`;
      if (info && !info.error) txt += ` · ${info.count} facets · ${(info.area * 1e4).toFixed(2)} cm²`;
      if (!nS && !sel.body && !boxOn) txt = "empty: pick surfaces, choose a body, or set a box";
      card.append(el("div", { class: "sel-info" + (info && info.error ? " err" : "") }, info && info.error ? info.error : txt));
      fs.append(card);
    });
    const addLabel = m.field ? `+ ${m.label.toLowerCase().replace(/s$/, "").replace(/ies$/, "y")}` : "+ lumped region";
    fs.append(el("button", { onclick: () => { c[key].push(m.field ? { [m.field]: m.def, surfaces: [] } : { name: `lumped_${c[key].length + 1}`, surfaces: [] }); setActive({ key, index: c[key].length - 1 }); } }, addLabel));
    t.append(fs);
  }
}
function setActive(a) {
  S.active = a;
  $("pickHint").classList.toggle("hidden", !a);
  if (a && a.kind === "profile") {
    $("pickHint").textContent = `Profile '${S.case.outputs.profiles[a.index].name}': click the ${a.end} point on the model · Esc to cancel`;
    renderOutputs(); return;
  }
  if (a) {
    $("pickHint").textContent = `Picking ${SEL[a.key].label.toLowerCase()} #${a.index + 1}: click surfaces to add / remove · Esc to finish`;
    $("colorMode").value = "bc";
    switchTab("bcs");
  }
  renderBCs(); recolor();
}
window.addEventListener("keydown", (e) => { if (e.key === "Escape") { if (S.active) setActive(null); else if (S.focus) { S.focus = null; recolor(); } } });

async function refreshSelections() {
  if (!S.geo) { renderBCs(); return; }
  try {
    const sel = await api("/api/selections", { case: S.case });
    for (const lst of Object.values(sel)) for (const it of lst) { it.idx = it.faces ? dec(it.faces, Uint32Array) : new Uint32Array(0); it.set = new Set(it.idx); }
    S.sel = sel;
  } catch (e) { log("selection error: " + e.message); }
  renderBCs(); recolor();
}

// ------------------------------------------------------------------ outputs (profiles, circuits)
let profileGroup = new THREE.Group();
scene.add(profileGroup);
function updateProfileLines() {
  for (const ch of [...profileGroup.children]) { profileGroup.remove(ch); ch.geometry && ch.geometry.dispose(); }
  const g = S.geo, o = S.case.outputs;
  if (!g || !o || !o.profiles) return;
  const R = g.size || 1;
  for (const p of o.profiles) {
    const pts = [p.start, p.end].filter(Boolean).map((v) => new THREE.Vector3(...v.map((x) => x * g.scale)));
    for (const v of pts) {
      const s = new THREE.Mesh(new THREE.SphereGeometry(R * 0.008, 12, 8), new THREE.MeshBasicMaterial({ color: 0xff2bd6, depthTest: false }));
      s.position.copy(v); s.renderOrder = 10; profileGroup.add(s);
    }
    if (pts.length === 2) {
      const l = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: 0xff2bd6, depthTest: false }));
      l.renderOrder = 10; profileGroup.add(l);
    }
  }
}
function pickProfilePoint(pt) {
  const { index, end } = S.active, g = S.geo;
  const p = S.case.outputs.profiles[index];
  p[end] = [pt.x, pt.y, pt.z].map((x) => +(x / g.scale).toPrecision(7));
  updateProfileLines();
  if (end === "start" && !p.end) setActive({ kind: "profile", index, end: "end" });
  else setActive(null);
  renderOutputs();
}
function renderOutputs() {
  const t = $("tab-outputs"), c = S.case;
  c.outputs = c.outputs || {};
  const o = c.outputs;
  o.profiles = o.profiles || [];
  if (!o.circuits) o.circuits = ["body"];
  t.innerHTML = "";
  const fs = el("fieldset", {}, el("legend", {}, "Temperature & heat-flux profiles"));
  fs.append(el("p", { class: "muted" }, "A profile plots temperature and the heat flux leaving the surface against position along a straight line. Pick its two ends on the model. Facets within the band width (default one facet size) are used."));
  o.profiles.forEach((p, i) => {
    const card = el("div", { class: "card" + (S.active && S.active.kind === "profile" && S.active.index === i ? " active" : "") });
    card.append(el("div", { class: "head" }, el("span", { class: "swatch", style: "background:#ff2bd6" }), el("span", { class: "title" }, `profile #${i + 1}`),
      el("button", { class: "small", onclick: () => { o.profiles.splice(i, 1); updateProfileLines(); renderOutputs(); } }, "×")));
    card.append(field("name", p.name, (v) => (p.name = v), { type: "text" }));
    for (const end of ["start", "end"]) {
      const row = vec(`${end} (${c.units})`, p[end] || (p[end] = null) || [0, 0, 0], (a) => { p[end] = a; updateProfileLines(); });
      row.append(el("button", { class: "small" + (S.active && S.active.kind === "profile" && S.active.index === i && S.active.end === end ? " active-pick" : ""), onclick: () => setActive({ kind: "profile", index: i, end }) }, "Pick"));
      card.append(row);
    }
    card.append(field(`band width (${c.units})`, p.width, (v) => (p.width = v), { placeholder: "1 facet" }));
    card.append(selectRow("limit to body", [["", "any body"], ...c.bodies.map((b) => [b.name, b.name])], p.body || "", (v) => { if (v) p.body = v; else delete p.body; }));
    fs.append(card);
  });
  fs.append(el("button", { onclick: () => { o.profiles.push({ name: `profile_${o.profiles.length + 1}`, start: null, end: null }); setActive({ kind: "profile", index: o.profiles.length - 1, end: "start" }); } }, "+ profile (pick 2 points)"));
  t.append(fs);
  const fc = el("fieldset", {}, el("legend", {}, "Thermal circuit diagrams"));
  fc.append(el("p", { class: "muted" }, "Equivalent resistor circuits of the solved network (schemdraw), plus SPICE-style netlists. Body level is the most readable; node level is limited to 60 nodes."));
  for (const lv of ["body", "patch", "node"]) {
    const cb = el("input", { type: "checkbox" }); cb.checked = o.circuits.includes(lv);
    cb.addEventListener("change", () => { o.circuits = ["body", "patch", "node"].filter((x) => (x === lv ? cb.checked : o.circuits.includes(x))); });
    fc.append(el("div", { class: "row" }, el("label", {}, `${lv} level`), cb));
  }
  const cap = el("input", { type: "checkbox" }); cap.checked = !!o.circuit_capacitors;
  cap.addEventListener("change", () => (o.circuit_capacitors = cap.checked));
  fc.append(el("div", { class: "row" }, el("label", {}, "heat capacities"), cap, el("span", { class: "muted" }, "draw C to ground")));
  t.append(fc);
  const btn = el("button", { class: "primary", onclick: updateFigures }, "Update figures");
  if (!S.res) btn.disabled = true;
  t.append(el("div", { class: "row" }, btn, el("span", { class: "muted" }, S.res ? "re-draws from the last run, no re-solve" : "run the model first (figures are also made by Run)")));
}
async function updateFigures() {
  busy(true, "drawing figures…");
  try {
    const r = await api("/api/plots", { case: S.case });
    S.res.figures = r.figures; S.res.figure_errors = r.figure_errors; S.res.stamp = r.stamp;
    r.figure_errors.forEach((e) => log("figure: " + e));
    renderResults(); switchTab("results");
    const first = document.getElementById("figures"); if (first) first.scrollIntoView();
  } catch (e) { log("figures: " + e.message); }
  busy(false);
}
function figuresHTML(R) {
  if (!R.figures || (!R.figures.length && !(R.figure_errors || []).length)) return "";
  const title = (f) => f.type === "profile" ? `Profile '${f.name}'` : f.type === "transient" ? "Transient" : `Thermal circuit (${f.name} level)`;
  let h = `<h4 id="figures">Figures</h4>`;
  for (const f of R.figures) {
    const files = [f.png, f.csv, f.svg, f.cir].filter(Boolean).map((x) => `<a href="/results/${x}" target="_blank">${x.split(".").pop()}</a>`).join(" · ");
    h += `<div class="card"><b>${title(f)}</b><br><a href="/results/${f.png}?t=${R.stamp}" target="_blank"><img src="/results/${f.png}?t=${R.stamp}" style="width:100%;background:#fff;border-radius:4px;margin-top:6px"></a><div class="sel-info">${files}</div></div>`;
  }
  for (const e of R.figure_errors || []) h += `<div class="sel-info err">${e}</div>`;
  return h;
}

function renderResults() {
  const t = $("tab-results"), R = S.res;
  if (!R) return;
  const sm = R.summary, b = sm.balance;
  const cnt = Object.entries(R.counts).filter(([, v]) => v).map(([k, v]) => `<span class="status st-${k}">${k} ${v}</span>`).join(" ");
  let h = `<div class="big">${fmtT(sm.Tmax)}</div><div class="muted">maximum node temperature · facet max ${fmtT(sm.Tfine_max)}</div>
    <div class="counts">worst check: <span class="status st-${R.worst}">${R.worst}</span> &nbsp;·&nbsp; ${cnt}</div>
    <h4>Energy budget</h4><table>
    <tr><td>heat load</td><td class="num">${b.load.toFixed(3)} W</td></tr>
    <tr><td>to air (convection)</td><td class="num">${b.convection.toFixed(3)} W</td></tr>
    <tr><td>to environment (radiation)</td><td class="num">${b.radiation_to_env.toFixed(3)} W</td></tr>
    <tr><td>into fixed-T nodes</td><td class="num">${(-b.from_fixed).toFixed(3)} W</td></tr>
    <tr><td>balance error</td><td class="num">${b.rel.toExponential(1)}</td></tr></table>
    <h4>Model</h4><div class="kv"><div>nodes</div><div>${sm.n_nodes}</div><div>facets</div><div>${sm.n_facets}</div>
    <div>rays</div><div>${sm.rays.toLocaleString()}</div><div>node tolerance</div><div>${sm.tol.toFixed(2)} K</div>
    ${sm.methods.map((m) => `<div>${m.body}</div><div>${m.method}</div>`).join("")}
    <div>run time</div><div>${(R.timing.total || 0).toFixed(1)} s</div></div>`;
  const need = R.checks.map((c, i) => ({ ...c, _i: i })).filter((c) => c.status !== "PASS" && c.status !== "USER");
  h += `<h4>Checks needing attention (${need.length})</h4><p class="muted">Click one to highlight where it applies (Esc clears).</p>` + checkList(need, true);
  if (R.sensitivity.length) h += `<h4>Sensitivity to unverified inputs</h4><table><tr><th>change</th><th>max |ΔT|</th><th>ΔT hottest</th></tr>` +
    R.sensitivity.map((s) => `<tr><td>${s.case}</td><td class="num">${s.max_abs_dT.toFixed(2)} K</td><td class="num">${s.dT_at_hottest >= 0 ? "+" : ""}${s.dT_at_hottest.toFixed(2)} K</td></tr>`).join("") + `</table>`;
  if (R.transient) h += `<h4>Transient</h4><canvas id="trChart" class="chart"></canvas>`;
  h += figuresHTML(R);
  h += `<h4>Refinement</h4><table><tr><th>iter</th><th>nodes</th><th>T max</th><th>spread</th><th>mismatch</th></tr>` +
    R.history.map((x) => `<tr><td>${x.iteration}</td><td class="num">${x.nodes}</td><td class="num">${x.Tmax.toFixed(2)}</td><td class="num">${x.max_spread.toFixed(2)}</td><td class="num">${x.max_mismatch.toFixed(2)}</td></tr>`).join("") + `</table>`;
  h += `<h4>Files</h4><p><a href="/results/report.md" target="_blank">report.md</a> · <a href="/results/nodes.csv" target="_blank">nodes.csv</a> ·
    <a href="/results/conductors.csv" target="_blank">conductors.csv</a> · <a href="/results/checks.json" target="_blank">checks.json</a><br><span class="muted">${R.results_dir}</span></p>`;
  t.innerHTML = h;
  t.querySelectorAll(".check[data-ci]").forEach((d) => d.addEventListener("click", () => focusCheck(R.checks[+d.dataset.ci])));
  if (R.transient) drawChart($("trChart"), R.transient);
}
function focusCheck(c) {
  const g = S.geo, R = S.res, m = new Uint8Array(g.nf);
  let any = false;
  for (let f = 0; f < g.nf; f++) {
    const hit = (c.patch != null && g.FP[f] === c.patch) || (c.body != null && g.FB[f] === c.body) ||
      (c.patch == null && c.body == null && c.category === "discretisation" && R.nodes[R.node[f]].spread > R.summary.tol);
    if (hit) { m[f] = 1; any = true; }
  }
  if (!any) { log("this check applies to the whole model"); S.focus = null; recolor(); return; }
  S.focus = m;
  if ($("colorMode").value !== "valid") $("colorMode").value = "valid";
  recolor();
  frameFaces(m);
}
function frameFaces(m) {
  // turn the camera to face the highlighted surfaces
  const g = S.geo, pos = mesh.geometry.getAttribute("position").array;
  const c = new THREE.Vector3(), n = new THREE.Vector3(), box = new THREE.Box3();
  let A = 0;
  const a = new THREE.Vector3(), b = new THREE.Vector3(), d = new THREE.Vector3();
  for (let f = 0; f < g.nf; f++) if (m[f]) {
    a.fromArray(pos, 9 * f); b.fromArray(pos, 9 * f + 3); d.fromArray(pos, 9 * f + 6);
    box.expandByPoint(a); box.expandByPoint(b); box.expandByPoint(d);
    const area = b.clone().sub(a).cross(d.clone().sub(a)).length() / 2;
    c.addScaledVector(a.add(b).add(d).multiplyScalar(1 / 3), area);
    n.addScaledVector(new THREE.Vector3(g.N[3 * f], g.N[3 * f + 1], g.N[3 * f + 2]), area);
    A += area;
  }
  c.multiplyScalar(1 / A);
  mesh.geometry.computeBoundingSphere();
  const R = mesh.geometry.boundingSphere.radius;
  let dir = n.length() > 0.3 * A ? n.normalize() : camera.position.clone().sub(controls.target).normalize();
  // look slightly from above/side so the context stays readable
  dir = dir.clone().addScaledVector(camera.up, 0.35).normalize();
  const dist = Math.max(box.getBoundingSphere(new THREE.Sphere()).radius * 3.2, R * 1.2);
  controls.target.copy(c);
  camera.position.copy(c).addScaledVector(dir, dist);
  controls.update();
}
function drawChart(cv, tr) {
  const w = (cv.width = cv.clientWidth * 2), h = (cv.height = cv.clientHeight * 2), x = cv.getContext("2d");
  const t = tr.t, a = tr.Tmax, lo = Math.min(...tr.Tmin), hi = Math.max(...a);
  const X = (v) => 60 + (w - 80) * v / t[t.length - 1], Y = (v) => h - 30 - (h - 50) * (v - lo) / Math.max(hi - lo, 1e-9);
  x.strokeStyle = "#343b47"; x.fillStyle = "#8d96a5"; x.font = "20px system-ui";
  x.beginPath(); x.moveTo(60, 20); x.lineTo(60, h - 30); x.lineTo(w - 20, h - 30); x.stroke();
  x.fillText(fmtT(hi), 4, 30); x.fillText(fmtT(lo), 4, h - 34); x.fillText(t[t.length - 1].toFixed(0) + " s", w - 90, h - 6);
  for (const [arr, col] of [[tr.Tmax, "#f85149"], [tr.Tmin, "#4ea1ff"]]) {
    x.strokeStyle = col; x.lineWidth = 3; x.beginPath();
    arr.forEach((v, i) => (i ? x.lineTo(X(t[i]), Y(v)) : x.moveTo(X(t[i]), Y(v)))); x.stroke();
  }
}
function switchTab(name) {
  document.querySelectorAll(".tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".tab").forEach((s) => s.classList.toggle("active", s.id === "tab-" + name));
}
document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
function renderAll() { renderSetup(); renderBCs(); renderOutputs(); renderResults(); updateProfileLines(); }

// ------------------------------------------------------------------ actions
async function loadGeometry() {
  if (!S.case.bodies.length) { log("add a body first (Setup → Bodies)"); return; }
  busy(true, "building facets, thickness and patches…");
  try {
    const g = await api("/api/geometry", { case: S.case });
    buildMesh(g);
    S.dirtyGeo = false; $("btnGeom").classList.remove("primary");
    log(`geometry: ${g.nf.toLocaleString()} facets, ${g.patches.length} patches, ${g.bodies.map((b) => `${b.name} = ${b.klass}`).join(", ")} (${g.seconds.toFixed(1)} s)`);
    if (S.res && S.res.geometry.nf !== g.nf) { S.res = null; disableResultModes(true); }
    fit();
    await refreshSelections();
    renderSetup(); updateProfileLines();
  } catch (e) { log("geometry error: " + e.message); }
  busy(false);
}
function disableResultModes(off) {
  for (const o of $("colorMode").options) if (["Tnode", "Tfine", "h", "node", "valid"].includes(o.value)) o.disabled = off;
}
async function run() {
  if (S.active) setActive(null);
  const opts = { sensitivity: $("optSens").checked };
  if ($("optTr").checked) opts.transient = [Number($("trEnd").value), Number($("trDt").value)];
  try { await api("/api/run", { case: S.case, options: opts }); }
  catch (e) { log("cannot run: " + e.message); setStatus("error", "invalid case"); return; }
  setStatus("running", "running…"); $("btnRun").disabled = true;
  let n = 0;
  const poll = async () => {
    const st = await api("/api/status?since=" + n);
    st.log.forEach(log); n = st.n;
    if (st.state === "running") return setTimeout(poll, 400);
    $("btnRun").disabled = false;
    if (st.state === "error") { setStatus("error"); log("ERROR " + st.error); return; }
    setStatus("done");
    await loadResults();
  };
  poll();
}
async function loadResults() {
  const R = await api("/api/results");
  if (R.none) return false;
  buildMesh(R.geometry);
  for (const k of ["T_node", "T_fine", "h"]) R[k] = dec(R[k], Float32Array);
  R.node = dec(R.node, Uint32Array); R.status = dec(R.status, Uint8Array); R.hidden = dec(R.hidden, Uint8Array);
  const mm = (a) => { let lo = Infinity, hi = -Infinity; for (const v of a) { if (v < lo) lo = v; if (v > hi) hi = v; } return [lo, hi]; };
  [R.Tnode_min, R.Tnode_max] = mm(R.T_node); [R.Tfine_min, R.Tfine_max] = mm(R.T_fine);
  if (nodeLines) scene.remove(nodeLines);
  nodeLines = makeLines(S.geo, dec(R.node_edges, Uint32Array), nodeLineMat);
  nodeLines.visible = $("optNodeEdges").checked; scene.add(nodeLines);
  S.res = R; S.dirtyGeo = false; S.focus = null;
  disableResultModes(false);
  $("colorMode").value = "Tnode";
  await refreshSelections();
  renderAll(); recolor(); switchTab("results");
  if (S.picked >= 0) inspect(S.picked);
  return true;
}
async function save() {
  try { const r = await api("/api/save", { case: S.case }); log("saved " + r.path); } catch (e) { log("save error: " + e.message); }
}

$("btnGeom").addEventListener("click", loadGeometry);
$("btnRun").addEventListener("click", run);
$("btnSave").addEventListener("click", save);
$("btnFit").addEventListener("click", fit);
$("colorMode").addEventListener("change", () => { S.focus = null; recolor(); });
$("optPatchEdges").addEventListener("change", (e) => { if (patchLines) patchLines.visible = e.target.checked; });
$("optNodeEdges").addEventListener("change", (e) => { if (nodeLines) nodeLines.visible = e.target.checked; });
$("optCelsius").addEventListener("change", () => { recolor(); renderResults(); if (S.picked >= 0) inspect(S.picked); });
$("optTr").addEventListener("change", (e) => $("trBox").classList.toggle("hidden", !e.target.checked));

// ------------------------------------------------------------------ boot
(async function boot() {
  resize(); animate();
  const meta = await api("/api/case");
  S.meta = meta; S.case = meta.case;
  $("casePath").textContent = meta.path;
  renderAll();
  if (S.case.bodies.length) await loadGeometry();
  if (await loadResults()) log("loaded results of the last run");
  window.__ready = true;
})();
window.__S = S;
