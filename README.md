# ThermCircuit

**Turn 3D surface meshes into a verified thermal circuit: conduction, radiation and convection, solved in seconds, with every assumption checked.**

ThermCircuit reads one surface mesh per body (STL, OBJ, PLY, …) and a short YAML case file, or lets you set the case up by clicking on the model in a 3D GUI. It then:

1. turns the geometry into thermal **nodes** (thin walls, lumped blocks, solids, or regions you declare isothermal),
2. computes **conductive** couplings (thin-shell finite elements, contacts, solid conduction by BEM or a throw-away tetrahedral mesh),
3. computes **radiative** couplings (Monte Carlo ray-traced view factors, multiple grey-diffuse reflections),
4. picks a **convection correlation** for every surface and estimates h,
5. solves the network (steady state and transient) in milliseconds,
6. **checks every assumption it made** against the geometry and the solution, refines the network where one fails, and reports PASS / WARN / FAIL. You can adjust every check limit.
7. runs a **sensitivity study** on everything it could not check (contact conductances, emissivities, flagged convection surfaces),
8. draws **temperature and heat-flux vs position graphs**, a **transient graph**, and **thermal circuit diagrams** (schemdraw) with SPICE-style netlists,
9. optionally **compares** with CFD or test surface temperatures, separately for verified and flagged regions.

It is built for quick approximations, design trade studies, and independent checks of CFD results. It is not a replacement for CFD where the flow itself matters.

![ThermCircuit GUI](docs/gui_temperature.png)

---

## Contents

1. [Installation](#1-installation)
2. [Quick start: run the examples](#2-quick-start-run-the-examples)
3. [Using your own geometry](#3-using-your-own-geometry)
4. [Step by step: the 3D GUI](#4-step-by-step-the-3d-gui)
5. [Step by step: case file and command line](#5-step-by-step-case-file-and-command-line)
6. [How it works](#6-how-it-works)
7. [Mathematics and methods](#7-mathematics-and-methods)
8. [Assumptions and how each is checked](#8-assumptions-and-how-each-is-checked)
9. [Outputs: graphs, thermal circuits, files](#9-outputs-graphs-thermal-circuits-files)
10. [Reading the validity report](#10-reading-the-validity-report)
11. [Why it is faster than CFD](#11-why-it-is-faster-than-cfd)
12. [When to use ThermCircuit and when to use CFD](#12-when-to-use-thermcircuit-and-when-to-use-cfd)
13. [Applications and scenarios](#13-applications-and-scenarios)
14. [Validation](#14-validation)
15. [Case file reference](#15-case-file-reference)
16. [Python API](#16-python-api)
17. [Limitations](#17-limitations)
18. [References](#18-references)

---

## 1. Installation

You need **Python 3.10 or newer** (tested on 3.12 and 3.13) and **git**. Check with `python3 --version` and `git --version`.

**1. Download the code**

```bash
git clone https://github.com/vortex24nair/ThermCircuit.git
cd ThermCircuit
```

**2. Create a virtual environment** (keeps ThermCircuit's packages separate from the rest of your system)

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell):

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

Your prompt now starts with `(.venv)`. Activate it again in every new terminal before using ThermCircuit.

**3. Install**

```bash
python -m pip install -e ".[dev]"
```

This installs ThermCircuit and the `thermcircuit` command, plus everything it needs: numpy, scipy, trimesh, rtree, tetgen, pyyaml, matplotlib, schemdraw and a fast ray tracer. The `[dev]` part also adds pytest (to run the tests) and manifold3d (to regenerate the example geometry). The first install takes a few minutes; on Apple-silicon Macs it downloads Open3D (about 55 MB).

**4. Check it works**

```bash
thermcircuit --help
python -m pytest -q tests/
```

The tests (22 of them) take about 30 s and should all pass. `python tests/benchmarks.py` prints the validation table of section 14.

**Ray tracer by platform** (installed automatically):

| platform | ray tracer used | notes |
|---|---|---|
| Windows, Linux, Intel Mac | Intel Embree via `embreex` | about 6 million rays/s on 2 cores |
| Apple-silicon Mac (M1–M4) | Intel Embree via `open3d` | `embreex` has no wheel for arm64, so `open3d` is used instead |
| anything else | trimesh's pure-Python ray caster | works, but 100–1000× slower; a WARN appears in the report |

The backend in use is listed in every report ("ray-tracing backend"). The GUI needs nothing extra: three.js and three-mesh-bvh are bundled, so it works offline.

**Program only, without the examples and tests:** `python -m pip install git+https://github.com/vortex24nair/ThermCircuit.git`

**Troubleshooting**

| problem | fix |
|---|---|
| `command not found: thermcircuit` | activate the virtual environment (`source .venv/bin/activate`) or reinstall with step 3 |
| `unrecognized arguments` or `command not found: #` | paste one command per line, without any text after it; replace placeholders such as `path/to/...` with real paths |
| `can't open file ... case.yaml` | run the command from the folder that contains the case, or give the full path to it |
| the GUI does not open a browser | open http://127.0.0.1:8765/ yourself; use `--port 8766` if that port is busy |
| `pip` warns that a new release is available | harmless; ignore it or run `python -m pip install --upgrade pip` |

---

## 2. Quick start: run the examples

Two ready-to-run examples are included, with their meshes:

- `examples/heatsink`: an aluminium heat sink (vertical fins, 15 W) in still air;
- `examples/tray`: a sheet-metal tray with an 8 W module bolted on, in 2 m/s air.

From the `ThermCircuit` folder, with the virtual environment active:

**Open the 3D GUI**

```bash
thermcircuit gui examples/heatsink/case.yaml
```

Your browser opens with the heat sink loaded. Press **Run ▶**, then explore the results (section 4 walks through every tab). Press Ctrl+C in the terminal to stop the GUI.

**Or run from the command line**

```bash
cd examples/heatsink
thermcircuit case.yaml --transient 3600 30
```

```
[thermcircuit] iter 0: 434 nodes, Tmax 337.07 K, max node spread 1.92 K, max coarse/fine mismatch 0.00 K (tol 1.98 K), solve 234 ms
T max 337.07 K (63.92 C) | 434 nodes | 11.7 s | checks: WARN 2, USER 5, PASS 119
results in case_results/ (report.md)
```

The results are in `examples/heatsink/case_results/`: open `report.md` first. The folder also holds the figures, CSV tables, the network, and `result.vtk` for ParaView. `--transient 3600 30` adds a one-hour warm-up with 30 s steps; leave it out for steady state only.

The example meshes are already in the repository. `python make_geometry.py` in an example folder only regenerates them.

---

## 3. Using your own geometry

1. **Export one mesh per body** (STL, OBJ, PLY, …). Solids must be closed (watertight). Sheet-metal parts can be single open surfaces, given a thickness. Bodies may touch (touching faces become contacts) but must not overlap. Use one length unit for all files.
2. **Start a new case in the GUI** by pointing it at a folder; a `case.yaml` is created there:

   ```bash
   thermcircuit gui ~/Desktop/my_part
   ```

   In the **Setup** tab, add your meshes (*add body from file…* or *upload mesh…*). Set units, materials and environment, then click surfaces to apply loads and boundary conditions (section 4). **Save case** writes the YAML file.
3. **Or write the case file by hand** (section 5 has a complete example, section 15 every option) and run it:

   ```bash
   thermcircuit my_case.yaml
   ```

A case saved from the GUI runs unchanged on the command line, and the reverse.

---

## 4. Step by step: the 3D GUI

```bash
thermcircuit gui examples/heatsink/case.yaml
```

Give it the path to an existing case file, as above, or to a folder for a new case (`case.yaml` is created there), for example `thermcircuit gui ~/Desktop/my_part`. Options: `--port 8765`, `--no-browser`, `--host 127.0.0.1`.

A local server starts (Python standard library, bound to your machine only) and the GUI opens in your browser. **All computation runs in Python on your machine**, the same code as the command line. The browser only draws the facet mesh (WebGL) and edits the case.

### Step 1: Setup tab: geometry, materials, environment

![setup](docs/gui_setup.png)

1. **Units & environment.** Set the length unit of your meshes, the air temperature, the radiation environment temperature (defaults to the air temperature), gravity (its direction defines "up"), and the free-stream velocity (0 for natural convection). Untick *convection* for vacuum.
2. **Bodies.** Choose *add body from file…* (mesh files in the case folder) or *upload mesh…*. For each body set:
   - *material*: from the library, or *custom…* with k, ρ, c_p;
   - *emissivity*: if empty, 0.9 is assumed and flagged ASSUMED;
   - *method*: `auto` (recommended), `shell`, `lump`, `bem` or `tet` (section 7.4);
   - *thickness*: required for open surfaces (sheet metal modelled as a single surface);
   - *assume lumped*: the whole body becomes one isothermal node and its Biot check is skipped (reported as USER).
3. **Contacts.** Contacts are found automatically. Give the conductance of each body pair (W/m²K), or a default for all of them.
4. **Discretisation & accuracy.** Facet size, initial and minimum node size, maximum nodes and refinements, the node temperature tolerance, and the number of rays.
5. **Assumption check limits.** Every automatic check has a limit (section 8). Leave a box empty to use the recommended default shown in grey. Changed limits are listed in the report as USER.
6. Press **Load geometry**. Each body shows how it was classified (e.g. `mixed → tet`).

### Step 2: Boundary conditions tab: click surfaces

![picking](docs/gui_bcs.png)

1. Add a **heat load** (W), **fixed temperature** (K), **convection h override** (W/m²K), **emissivity override**, or **lumped region**.
2. Press **Pick**, then click surfaces in 3D. A click adds or removes the whole smooth patch under the cursor (a flat face, a cylinder, a fin side). The selection being picked shows in yellow; press **Done** or Esc to finish.
3. Optionally limit a selection to one body, or filter it with a box. Each card shows the facet count and area it covers.
4. **Lumped regions** are surfaces you want treated as one isothermal node, for example a copper spreader, a heat pipe region, or a component you only care about as a whole. The region becomes one node per body. It is never refined, its isothermal assumption is not checked (USER), and it is isothermal right up to its boundary in both the network and the verification model.

Picks are stored geometrically (a point plus a normal) in the YAML under `surfaces:`, so they stay valid when you change the facet size.

### Step 3: Outputs tab: graphs and circuits

![outputs](docs/gui_outputs.png)

1. **Profiles.** Press *+ profile*, then click the start and the end point on the model. A magenta line shows the path. Optionally set the band width and limit the profile to one body.
2. **Thermal circuits.** Tick the levels to draw: *body* (most readable), *patch* (readable up to about a dozen patches), *node* (up to 60 nodes). Tick *heat capacities* to draw C to ground.
3. After a run, **Update figures** redraws all figures from the last solution without solving again.

### Step 4: Run

Tick *sensitivity* and/or *transient* (end time and step) and press **Run ▶**. Progress streams into the log. The same files as on the command line are written to `<case>_results/`. **Save case** writes ordinary YAML that the command line runs unchanged.

### Step 5: Results

| validity colouring | clicking a FAIL check |
|---|---|
| ![validity](docs/gui_validity.png) | ![check focus](docs/gui_check_focus.png) |

- **Colour** the part by node temperature, fine facet temperature, convection h, network nodes, boundary conditions, or **validity** (PASS / USER / WARN / ASSUMED / FAIL). Tick *node outlines* to see the network; tick *°C* for Celsius.
- **Click any surface**: the inspector shows its patch, node, node and facet temperatures, h, load, and every check for that patch and body, with value, limit and advice.
- **Results tab**: maximum temperature, energy budget, model size, the checks needing attention, the sensitivity table, the transient curve, the figures, the refinement history, and links to all files. **Click a check** to highlight where it applies; the camera turns to face it.

![figures and fine temperatures](docs/gui_figures.png)

### GUI performance

Measured in headless Chrome with *software* rendering on 2 CPU cores; a real GPU is faster.

| mesh | facets | ready (geometry + transfer + BVH) | click-pick | recolour whole mesh |
|---|---|---|---|---|
| heat sink, 3 mm facets | 40 896 | 1.9 s | 0.1 ms | 15 ms |
| heat sink, 1 mm facets | 460 432 | 8.2 s (server geometry 4.5 s, cached afterwards) | 0.1 ms | 46 ms |

Graphics cost scales with **facets**, not network nodes, and WebGL handles a few million triangles. Picking uses a bounding-volume hierarchy (three-mesh-bvh). The solver sets the practical model size instead (section 17).

---

## 5. Step by step: case file and command line

This walks through the tray example (`examples/tray`). It has a sheet-metal U-tray, given as an open mid-surface, with an 8 W module screwed onto it, in 2 m/s air.

**1. Prepare meshes.** Export one mesh per body. Solids must be closed (watertight). Thin sheets can be single open surfaces; give them a `thickness`. Bodies must not overlap, but may touch, and touching faces become contacts. Keep the lengths of all files in one unit.

**2. Write the case** (`case.yaml`; all lengths in `units`):

```yaml
units: mm
environment:
  air_temperature: 300.0              # K
  gravity: [0, 0, -9.81]
  flow_velocity: [2.0, 0, 0]          # m/s
bodies:
  - name: tray
    mesh: tray_midsurface.stl         # open surface = mid-surface of the sheet
    thickness: 1.5
    material: aluminium_6061
    emissivity: 0.1
  - name: module
    mesh: module.stl
    material: aluminium_6061
    emissivity: 0.9
contacts:
  - bodies: [module, tray]
    conductance: 2000                 # W/m^2K
loads:
  - body: module
    power: 8.0
outputs:
  profiles:
    - name: along_floor
      start: [-100, 0, -0.75]
      end: [100, 0, -0.75]
      body: tray
  circuits: [body, patch]
```

**3. Run**

From `examples/tray`:

```bash
thermcircuit case.yaml
```

That runs the steady state and the sensitivity study. Add options as needed:

- `--transient 1800 10`: also a transient from air temperature (end time and step, in s);
- `--compare cfd.csv`: also compare with CFD surface temperatures (section 7.12);
- `--no-sensitivity`, `--quiet`, `-o OUTPUT_FOLDER`.

**4. Read the results** in `case_results/report.md`:

1. the overall status and energy budget;
2. **checks needing attention**: each FAIL / WARN / ASSUMED with what to do (section 10);
3. **sensitivity**: how much each unverifiable input moves the answer. In the tray example, a 10× lower contact conductance adds 12 K, while the two FAIL faces (the windward and leeward faces of the module) change it by under 0.6 K;
4. the figures and tables (section 9).

**5. Fix what matters and re-run.** For example, supply an h for flagged surfaces (`convection_overrides`), a measured contact conductance, or a real emissivity. You can declare a region isothermal (`lumped_regions`) or relax a check limit (`checks`) where you accept the approximation; both are reported as USER.

---

## 6. How it works

```
 meshes + case
      │
 GEOMETRY  units → repair → extrude open surfaces (mitred) → refine facets → wall thickness (ray cone)
      │    → classify bodies (shell / bulky / mixed) → smooth patches (plane / cylinder / freeform)
      │    → contacts
 RAYS      Monte Carlo rays from every facet, traced ONCE (facet-to-facet view factors)
      │    + rays along normals (boundary-layer gaps), upstream (wakes), along channels (openness)
 NODES     clusters of facets that never straddle a body, a patch or a boundary condition;
      │    user lumped regions are single nodes
      │   ┌──────────────────────────── refinement loop ────────────────────────────┐
 COARSE NETWORK  conduction (exact average-constrained reductions), contacts,       │
      │          Gebhart radiation, correlation h per patch                          │
 SOLVE           Newton, h updated with surface temperature                          │
 FINE CHECK      facet-resolution model with the same physics                        │
      │          → temperature spread inside each node, coarse vs fine node means     │
      │          → failing nodes are cut across their temperature gradient ──────────┘
 FINAL CHECKS, ray top-up, sensitivity study, figures, circuits, report (+ CFD comparison)
```

---

## 7. Mathematics and methods

Notation: T temperature (K), k conductivity, ρ density, c_p specific heat, α = k/(ρc_p), A area, h heat transfer coefficient, ε emissivity, σ Stefan–Boltzmann constant, n outward unit normal.

### 7.1 Network equations and solvers

Each node i has temperature T_i, capacity C_i and load Q_i:

```
C_i dT_i/dt = Q_i + Σ_j G_ij (T_j − T_i)              linear conductors (conduction, contact)
                  + Σ_j R_ij (T_j⁴ − T_i⁴)             radiation between nodes
                  + R_i,env (T_env⁴ − T_i⁴)            radiation to the environment
                  + G_i,conv (T_air − T_i)             convection, G_i,conv = Σ_{f∈i} h_f A_f
```

- **Steady state.** Newton's method on r(T) = 0 with the exact Jacobian,
  ∂r_i/∂T_j = G_ij + 4R_ij T_j³ and ∂r_i/∂T_i = −Σ_j G_ij − 4T_i³(Σ_j R_ij + R_i,env) − G_i,conv.
  Steps are limited to 50 K. h depends on temperature, so an outer loop re-evaluates every correlation, under-relaxing G_conv by 0.5, until T changes by less than 1e-4 K and G_conv by less than 0.01%. A final pass re-solves with h at the converged temperatures.
- **Energy balance.** Load = convection + radiation to the environment − heat from fixed nodes, checked to `energy_balance` (default 1e-6; typically 1e-12).
- **Transient.** Backward Euler, C(Tⁿ⁺¹ − Tⁿ)/Δt = r(Tⁿ⁺¹), with Newton and h updated every step. It is unconditionally stable, so the step is chosen for accuracy only.

### 7.2 Geometry processing

- **Loading.** Meshes are scaled to metres, vertices merged, degenerate faces removed, normals oriented outward.
- **Open surfaces** are taken as the mid-surface of a sheet and extruded with a **mitred offset**: each vertex moves by d_v with n_f · d_v = t/2 for every adjacent face f (least squares). This is exact at folds; averaged vertex normals would thin the wall by cos(fold/2) at every fold.
- **Facet refinement** to `facet_size` (default: scene diagonal / 40). Facets are the resolution of the ray tracing and of the verification model, not the network nodes.
- **Wall thickness (shape-diameter function).** Seven inward rays per facet (one along −n, six in a 15° cone); the thickness is the median hit distance projected on the normal. The central hit is the facet's partner on the opposite skin, if the distances agree (d₀ < 1.5t) and the normals oppose (n·n′ < −0.8). Faces thicker than 3× the body median are **rims**, the thin edge faces of a wall. If inward rays escape a solid, the mesh is not closed or its normals are inverted.
- **Body classification** (t_med: area-weighted median thickness; size = √(A/2); p10/p90: thickness percentiles of non-rim faces):

| class | rule | default method |
|---|---|---|
| shell | t_med < 0.1·size, p90/p10 < 2.5, rim area < 25% | `shell` |
| mixed | thin but irregular, or p90/p10 > 4 (e.g. thick base + thin fins) | `tet` |
| bulky | otherwise | `lump`, upgraded to `tet` if its Biot check fails |

- **Patches.** Facets joined by edges with dihedral angle < 20° form smooth regions. A region is a **plane** if all normals are within 10° of the mean. It is a **cylinder** if its normals are perpendicular to one axis within 10°, a circle fit has RMS error < 5% of R, and angular coverage > 270°. Otherwise it is split into chunks within 30° of their seed normal. Each patch has one convection correlation and one characteristic length.

### 7.3 Nodes

- Nodes are connected sets of facets that never straddle a body, a patch, or the boundary of a selection (loads, fixed temperatures, h and emissivity overrides, lumped regions). Each node therefore has one material, one correlation and one boundary condition.
- Initial nodes come from recursive principal-axis bisection down to `initial_node_size` (default: scene diagonal / 6). They are then refined adaptively (7.10).
- **Shell columns.** In a thin wall, each facet is joined with its opposite-skin partner, and nodes consist of whole columns. A shell node therefore spans both skins of its wall region and has one temperature through the thickness. This is checked by the through-thickness Biot number.
- **Rims** (edge faces) carry no material of their own; it is counted in the two skins. They join the neighbouring skin node, except where a load or fixed temperature sits on them, which makes them **edge nodes** on the shell edge.
- **Lumped regions** (user): the selected facets, extended to whole shell columns and to the rim faces whose nearest skin facet lies inside the region, form one node per body.
- **Assume lumped** (user, per body): the whole body is one node with C = ρc_pV.

### 7.4 Conduction

All distributed conduction (shells, BEM solids, tet solids) is reduced to node-to-node conductances in one consistent way: **the average-constrained reduction** (7.4.4). It is exact for node-average temperatures whenever heat enters each node uniformly per area. It works for any node shape, and it is consistent with the verification model by construction.

#### 7.4.1 Thin shells: finite elements on both skins

Linear (P1) triangles on each skin, with conduction thickness t/2 per skin:

```
K_e,ab = k (t/2) A_e ∇φ_a · ∇φ_b ,     ∇φ_a = n × e_a / (2A_e)      (e_a: edge opposite vertex a)
```

Each skin vertex v is coupled through the thickness to the point exactly opposite it: an inward ray, with barycentric weights λ on the facet it hits. The conductance is G_v = k A_v / d_v, acting on T_v − Σλ_k T_k. Coupling whole facets instead would short-circuit in-plane conduction wherever the two skins' triangulations do not line up. Rim faces act on the shell edge (they map to the nearest skin vertices). Capacity: C = Σ ρc_p A_f t_f.

#### 7.4.2 Lumped bodies

One node with C = ρc_pV, valid if the **Biot number** Bi = (G_ext/A)(V/A)/k < `biot_lumped` (default 0.1). Here G_ext = G_conv + 4T³(ΣR + R_env) + Σ conductors to other bodies. In `auto` mode a failing body is upgraded to `tet`. With `assume_lumped: true` the check is skipped and reported as USER, together with the value it would have had.

#### 7.4.3 Solids: boundary elements (`bem`) or a throw-away tet mesh (`tet`)

**BEM.** Laplace's equation inside a homogeneous solid, with constant flat triangles and collocation at centroids:

```
½ u_i + Σ_j Ĥ_ij u_j = Σ_j G_ij q_j ,   G_ij = (1/4π)∫_j dS/r ,   Ĥ_ij = −(1/4π)∫_j (r·n_j)/r³ dS
M = k diag(A) G⁻¹ (½I + Ĥ)                (facet-level surface conductance matrix)
```

Integrals use a 7-point Dunavant rule, a 112-point rule for near pairs (closer than 2.5 element diameters), and the analytic self-term ∫dA/r = Σ_edges h[asinh(s₂/h) − asinh(s₁/h)]. It is checked with the solid-angle identity Σ_j(½δ_ij + Ĥ_ij) = 0 and the symmetry of M. BEM is dense, so it suits a few thousand facets per body.

**Tet.** TetGen meshes the body (`pq1.5Y`, keeping every surface vertex; maximum volume facet_size³/6). Linear tetrahedra give K_e = k V_e ∇λ∇λᵀ. It is checked that the tet volume equals the surface-mesh volume and that the surface vertices are preserved. This method handles any solid, including mixed thick/thin parts.

#### 7.4.4 Average-constrained reduction

A lumped node's temperature is the area-average of its surface. Given a fine conductance matrix K (shell FEM, BEM M, or tet stiffness) and P with P_fi = A_f/A_i mapping fine unknowns to node averages:

```
min ½ uᵀKu  subject to  Pᵀu = t
[ K   P ] [ u ]   [ 0 ]
[ Pᵀ  0 ] [ μ ] = [ t ]      →   node heat flows Q = K_c t,   K_c = −μ(t = I)
```

K_c is symmetric with zero row sums. It may contain **small negative couplings between non-adjacent nodes**; these belong to the exact reduction and are exported as-is. The columns of u form a partition of unity and distribute the tetrahedral capacities among nodes. Forcing every facet of a node to one temperature (K = PᵀKP) is too stiff: a 1-D cube came out 16% too conductive even with 250 nodes. For **user-lumped nodes**, all fine unknowns of the region are merged into one before reducing, so the region really is isothermal up to its boundary.

### 7.5 Contacts

Facets of one body within max(1e-6·scene, 0.02·facet_size) of another body's surface, with opposite normals (n·n′ < −0.95), are in contact. Both directions are found and the area averaged. Contact faces are hidden from radiation and convection. G = h_c A_contact, where h_c comes from `contacts` (USER) or `default_contact_conductance` (USER). If neither is given, h_c = 1000 W/m²K is ASSUMED and the sensitivity study varies it ×0.1 and ×10.

### 7.6 Radiation

- **Model:** grey, diffuse surfaces; no participating medium; a black environment at T_env (USER).
- **Ray tracing, once, at facet level.** Facet f emits N_f ∝ A_f rays (at least 32; `rays` in total, default 2 M). Origins are uniform on the triangle; directions are cosine-distributed (sinθ = √u₂, φ = 2πu₁). The first facet hit is recorded, and a ray that escapes counts toward the environment: F_fg = hits/N_f.
- **Aggregation to any partition, without re-tracing:**
  F_ij = Σ_{f∈i}(A_f/A_i)Σ_{g∈j}F_fg, with standard error σ²(F_ij) = Σ_f (A_f/A_i)² F_fj(1−F_fj)/N_f.
- **Multiple reflections (Gebhart).**
  B = (I − F diag(1−ε))⁻¹ [F | F_env] diag([ε | 1]), and R_ij = σ ε_i A_i B_ij, so Q_ij = R_ij(T_i⁴ − T_j⁴). R is symmetrised after the reciprocity check.
- **Adaptive top-up.** Nodes whose dominant view factors (F > 0.05) have σ_rel > 0.8·`mc_sigma` get (σ_rel/(0.6·mc_sigma))² times more rays from their facets, up to 3 rounds and 4× the ray budget.

### 7.7 Convection

Average-Nusselt correlations with properties at the film temperature (T_s + T_air)/2. Air properties come from a table (250–700 K); β = 1/T_f; a user fluid can be given as constants. h = Nu·k/L, Ra = gβ|ΔT|L³/(να), Gr = Ra/Pr, Re = UL/ν. θ is the patch angle from vertical.

**Natural convection**

| surface | correlation | L |
|---|---|---|
| vertical / inclined (θ ≤ `inclined_max_deg`) | Churchill–Chu: Nu = {0.825 + 0.387Ra^{1/6}/[1+(0.492/Pr)^{9/16}]^{8/27}}², g → g cosθ | extent along the in-plane upward direction |
| horizontal, hot up / cold down | Nu = 0.54Ra^{1/4} (1e4–1e7), 0.15Ra^{1/3} (1e7–1e11) | A/perimeter |
| horizontal, hot down / cold up | Nu = 0.52Ra^{1/5} (1e4–1e9) | A/perimeter |
| horizontal cylinder | Churchill–Chu: Nu = {0.60 + 0.387Ra_D^{1/6}/[1+(0.559/Pr)^{9/16}]^{8/27}}² | D |
| vertical cylinder | vertical plate on its length, valid if D/L ≥ 35/Gr_L^{1/4} | length |
| open vertical parallel-plate channel (gap S < k·δ) | Bar-Cohen & Rohsenow: Nu_S = [576/(Ra_S S/L)² + 2.87/(Ra_S S/L)^{1/2}]^{−1/2} | S |

**Forced convection** (uniform free stream U along û)

| surface | correlation |
|---|---|
| within `parallel_flow_deg` of the flow | laminar Nu = 0.664Re^{1/2}Pr^{1/3} (Re ≤ 5e5); mixed Nu = (0.037Re^{4/5} − 871)Pr^{1/3} (≤ 1e8); L along the flow |
| cylinder in cross flow | Churchill–Bernstein: Nu = 0.3 + 0.62Re^{1/2}Pr^{1/3}/[1+(0.4/Pr)^{2/3}]^{1/4}·[1+(Re/282000)^{5/8}]^{4/5} |
| windward / leeward faces | no validated correlation: a flat-plate value is used, marked ESTIMATE ONLY, **FAIL** |

**Mixed convection.** Gr/Re² < `mixed_low` uses forced only; > `mixed_high` uses natural only. In between, Nu³ = Nu_F³ + Nu_N³ (assisting flow), with a WARN.

**Boundary-layer thickness** for the interference check: natural δ ≈ 6L(Gr_L/4)^{−1/4}; forced laminar δ ≈ 5L/√Re_L; forced turbulent δ ≈ 0.37L Re_L^{−1/5}.

**Overrides.** `convection_overrides` sets h directly (USER); correlation checks are then skipped for those facets.

### 7.8 Emissivity per surface

`emissivity_overrides` set ε on selected facets. A node's ε is the area-average over its exposed facets; selections are node boundaries, so each node has one value.

### 7.9 Profiles (temperature and heat flux vs position)

For a line from p₀ to p₁ with length L and direction u, every exposed facet f with centroid c_f within `width` of the segment (default one facet size), optionally on one `body`, gets the position s_f = clip((c_f − p₀)·u, 0, L). Plotted against s, averaged in bins of about one facet:

```
T_fine(f), T_node(f)                                  temperature
q_conv(f) = h_f (T_f − T_air)                         convective flux leaving the surface, W/m²
q_rad(f)  = [Σ_j R_ij(T_i⁴−T_j⁴) + R_i,env(T_i⁴−T_env⁴)] / A_i,exposed     (node i of facet f)
q_total   = q_conv + q_rad
```

### 7.10 Verification and adaptive refinement

Each iteration builds a **fine model** at facet resolution, with the same physics:

- shell P1 FEM on both skins;
- full BEM M, full tet stiffness, lumped bodies as single unknowns;
- user-lumped regions merged into single unknowns;
- facet-level contacts, the coarse h per facet;
- radiation linearised at the coarse solution, h_ij = R_ij(T_i²+T_j²)(T_i+T_j), applied between each facet and the area-average temperature of the receiving node through auxiliary unknowns (so the system stays sparse).

One sparse solve (SuperLU) gives every facet temperature. Per node:

- **spread**: the 2nd–98th percentile range of facet temperatures inside the node (the isothermal-node test);
- **mismatch**: abs(T_node − area-mean of fine facet temperatures) (the lumping test).

The tolerance is max(`tolerance_K`, `tolerance_rel` × temperature range), default max(1 K, 5%). A failing node is cut **across its own fitted temperature gradient** into ⌈spread/tol⌉ slabs (2–4), keeping shell columns intact and connectivity enforced. Slivers below 15% of the largest piece are merged back. Once any node exceeds the tolerance, all nodes above tol/2 are refined. Refinement stops at `max_nodes`, `min_node_size` or `max_iterations`. User-lumped nodes, lumped bodies and shell-edge boundary nodes are never split, and they are excluded from these statistics.

### 7.11 Sensitivity study

Everything unverifiable is perturbed and the network re-solved. Each re-solve takes milliseconds because rays and reductions are cached:

| input | perturbation |
|---|---|
| h on FAIL patches | ×0.5, ×2 |
| h on WARN patches | ×0.75, ×1.33 |
| contact conductances | ×0.1, ×10 |
| assumed emissivities | 0.1 and 0.95 |
| user emissivities | ±0.05 |

### 7.12 Comparison with CFD or test data

`--compare cfd.csv` takes points `x, y, z, T` (case length units; `--compare-units C` for Celsius). Each point is assigned to the nearest facet within 2 facet sizes, and CFD temperatures are averaged per node. ΔT = T_network − T_CFD is reported for all nodes, for **nodes whose checks all passed**, and for WARN and FAIL/ASSUMED nodes. Only the "checks passed" group is an independent test of the CFD.

---

## 8. Assumptions and how each is checked

Every assumption is either **checked** (PASS / WARN / FAIL, with the limit you can change under `checks:` in the case or in the GUI's *Assumption check limits*) or is **your input** (USER, or ASSUMED if you gave none). The sensitivity study covers the inputs.

| # | assumption | how it is checked | if violated | limit key (default) |
|---|---|---|---|---|
| 1 | solids are closed, normals outward | inward thickness rays must hit the opposite wall | FAIL | `inward_ray_miss` (0.01) |
| 2 | bodies do not overlap, normals consistent | radiation rays hitting facet back sides | WARN / FAIL | `backside_rays` (0.005; FAIL above 4×) |
| 3 | thin shell: one temperature through the wall | (h + h_rad)·t/k | WARN | `biot_shell` (0.1) |
| 4 | lumped body is isothermal | Biot number (V/A length scale) | FAIL → auto-upgrade to tet | `biot_lumped` (0.1) |
| 5 | nodes are isothermal | temperature spread inside each node from the fine model | refine, then WARN | `tolerance_K` / `tolerance_rel` (1 K / 5%) |
| 6 | conductors and lumping are accurate | coarse vs fine node means | refine, then WARN | same tolerance |
| 7 | user lumped region / `assume_lumped` body is isothermal | **not checked** (your choice) | USER | – |
| 8 | grey, diffuse radiation; no medium; black environment at T_env | – | USER | – |
| 9 | view factors are converged | Monte Carlo 1σ on dominant view factors; rays topped up automatically | WARN | `mc_sigma` (0.1) |
| 10 | reciprocity (statistical noise) | A_iF_ij vs A_jF_ji on significant pairs | WARN | `reciprocity` (0.1) |
| 11 | correlation used within its range | Ra / Re / Pr ranges of each correlation | WARN (extrapolated) | – (published ranges) |
| 12 | inclined plates use g·cosθ | angle from vertical; unstable side flagged | horizontal correlation / WARN | `inclined_max_deg` (60) |
| 13 | surface behaves as isolated (boundary layers do not interact) | ray along the normal: gap vs k·δ | channel correlation if a vertical open channel, else FAIL | `boundary_layer_gap` (2.0) |
| 14 | channel open at both ends | rays from the channel centre up and down | WARN | – |
| 15 | surface sees open air at T_air | view factor to the environment | WARN / FAIL | `ambient_view_pass` (0.1), `ambient_view_warn` (0.02) |
| 16 | forced flow: surface aligned with the flow | angle between surface and flow | FAIL (windward / leeward) | `parallel_flow_deg` (15) |
| 17 | forced flow: free stream reaches the surface | upstream rays: fraction shadowed by another body | FAIL | `wake_shadow` (0.5) |
| 18 | forced flow: sharp leading edge | upstream-facing face of the same body (bluff body); sheet edges count as sharp | WARN | – |
| 19 | natural vs forced convection regime | Gr/Re² | mixed formula + WARN | `mixed_low` (0.1), `mixed_high` (10) |
| 20 | air properties inside table range | film temperature 250–700 K | WARN (clamped) | – |
| 21 | vertical cylinder treated as plate | D/L ≥ 35/Gr_L^{1/4} | WARN | – |
| 22 | materials isotropic, temperature-independent | – | USER | – |
| 23 | contact conductance | cannot be derived from geometry | USER / ASSUMED (1000) | – |
| 24 | emissivity | – | USER / ASSUMED (0.9) | – |
| 25 | energy is conserved | load = convection + radiation − fixed | FAIL | `energy_balance` (1e-6) |
| 26 | transient: nodes equilibrate internally | node diffusion time L²/α vs time step and period | WARN / FAIL | – (uses your dt) |
| 27 | BEM integration accurate | solid-angle identity, symmetry | WARN | – |
| 28 | tet mesh represents the body | volume and surface-vertex preservation | WARN | – |
| 29 | equivalent circuits | the netlist is exact at the solved state (secant resistances plus fixed heat-flow sources, verified by a test); drawings omit weak paths, which the caption reports; not valid for other loads without re-solving | – | – |

Changing a limit is reported as USER ("assumption-check limits changed"), so a report always shows when the defaults were relaxed.

---

## 9. Outputs: graphs, thermal circuits, files

### Temperature and heat-flux profiles

![profile](docs/profile_tray_floor.png)

The upper panel shows temperature along the line: facets of the fine model (dots and binned mean) and the network nodes (steps). The lower panel shows the heat flux leaving the surface: convection, radiation (node average) and total. The raw facet data goes to `profile_<name>.csv`. The maths is in 7.9.

### Transient

![transient](docs/transient_heatsink.png)

With `--transient T_END DT` (or the GUI checkbox): the hottest node and the capacity-weighted mean temperature of each body against time (`transient.png`, `transient.csv`).

### Thermal circuit diagrams

| body level (tray + module) | patch level |
|---|---|
| ![circuit](docs/circuit_body_tray.png) | ![circuit patch](docs/circuit_patch_tray.png) |

The solved network is reduced to groups (`body`, `patch` or `node`). Every element is an **equivalent at the solved operating point**:

```
Q_ab  = Σ (conductor flows between the nodes of groups a and b)    linear: G(T_i−T_j); radiation: R(T_i⁴−T_j⁴)
T_a   = area-weighted mean node temperature of group a
R_ab  = (T_a − T_b) / Q_ab      [K/W]
```

**Exactness.** The complete equivalent circuit, written to **`circuit_<level>.cir`**, reproduces the solved temperatures and heat flows exactly; a test solves the netlist and recovers every group temperature. Each resistance is a **secant value at the solved state**, R = ΔT/Q, radiation included. It is a snapshot of that operating point, not a model that stays valid when loads change, so re-solve ThermCircuit for a new case. A group is not isothermal, so heat can flow between two groups *against* the difference of their mean temperatures. This is rare at body level but common at patch level inside one solid: on the heat-sink example it is 213 of 453 patch paths. Such a path would need a negative resistance, so it is written as a **fixed heat-flow source** instead, which keeps the equivalent exact.

**The netlist** is SPICE-style (volts = kelvin, amps = watts, ohms = K/W, farads = J/K, node 0 = 0 K), for a circuit simulator or a system model.

**The drawing.** Colours: conduction black, contact brown, radiation between groups orange, convection to the AIR rail blue, radiation to the ENV rail pink. Heat loads and fixed heat flows are current sources; fixed temperatures are voltage sources; optionally each group's capacity is a capacitor to ground. For readability, each group keeps only its 3 strongest paths carrying more than 1% of the largest flow, and the caption counts what was left out. **The drawing alone therefore does not balance; the netlist does.** Body level is readable for a handful of bodies. Patch level suits up to about a dozen patches; a single heat sink with 30 coupled patches gives a dense drawing, so use the netlist there. Node level is limited to 60 nodes.

### All files in `<case>_results/`

| file | content |
|---|---|
| `report.md` | summary, energy budget, run times, refinement, sensitivity, CFD comparison, checks needing attention, convection per patch, figures, all checks |
| `checks.json` | every check: category, check, scope, status, value, limit, message |
| `nodes.csv` | node, body, method, T, fine mean and spread, area, capacity, load, fixed, G_conv, centroid |
| `conductors.csv` | every linear, radiative, environment and convective conductor with its heat flow |
| `network.json` | the full network (nodes, capacities, loads, conductors) for another solver |
| `result.vtk` | facet mesh with node and fine temperatures, node and patch ids, h, contact flags (ParaView) |
| `profile_<name>.png/.csv` | profiles |
| `transient.png/.csv` | transient |
| `circuit_<level>.png/.svg/.cir` | thermal circuits and netlists |
| `comparison.csv` | per-node network vs CFD (with `--compare`) |

---

## 10. Reading the validity report

| status | meaning | what to do |
|---|---|---|
| PASS | tested against the geometry or solution and holds | nothing |
| WARN | holds approximately, or a correlation is near its limits | check the sensitivity row; usually acceptable for estimates |
| FAIL | violated; results depending on it are not trustworthy | supply the missing input (often an h override), change the method, or use CFD for that region |
| USER | your input or your explicit choice; not checkable | make sure it is right; the sensitivity study shows how much it matters |
| ASSUMED | a default for something only you can know | supply it, or confirm from the sensitivity study that it does not matter |

---

## 11. Why it is faster than CFD

1. **Far fewer unknowns.** A conjugate CFD model of a heat sink typically has 10⁶–10⁷ cells, each with 5–7 coupled unknowns (velocity, pressure, temperature, turbulence). ThermCircuit has 10²–10³ temperatures.
2. **No fluid mesh, no boundary-layer resolution.** The air is never meshed. Its effect enters through correlations, which are closed-form fits that already integrate the boundary-layer physics over a surface. The geometric checks decide where that substitution holds.
3. **Linear algebra, not iteration on a nonlinear flow.** Newton converges in a handful of dense solves of a few hundred unknowns (10–300 ms here). CFD needs thousands of iterations of a coupled flow solver.
4. **Expensive geometry work is done once.** Rays are traced once at facet level. Solid and shell reductions are cached per partition. Changing a load, h, ε or contact conductance re-solves in milliseconds, so the sensitivity study is almost free.
5. **Cheap transients.** Implicit steps on a few hundred nodes, with no CFL limit.

Measured on 2 CPU cores without a GPU:

| model | facets | nodes | rays | total | steady solve | transient | sensitivity |
|---|---|---|---|---|---|---|---|
| heat sink, natural convection + radiation, tet solid | 40 896 | 434 | 2.3 M | 11.7 s | 0.23 s | 1.4 s (1 h, 120 steps) | 1.0 s (4 solves) |
| tray + module, forced flow, shell + lump + contact | 36 760 | 206 | 2.2 M | 8.1 s | 0.01 s | 0.6 s (30 min, 180 steps) | 0.4 s (10 solves) |
| thin plate benchmark | 12 456 | 34 | 2.0 M | 1.8 s | 2 ms | – | – |

For comparison, a conjugate CFD run of a natural-convection heat sink typically takes tens of minutes to hours, plus meshing and setup. That is a typical range, not a measurement here.

**What you give up:** local flow detail, local h variation within a surface, and accuracy where no correlation applies. Correlations are typically good to roughly ±20–30% on clean geometry, and the checks tell you where you are outside that regime.

---

## 12. When to use ThermCircuit and when to use CFD

| situation | ThermCircuit | CFD |
|---|---|---|
| early design, trade studies | ✅ seconds per variant | too slow to iterate |
| conduction- or radiation-dominated parts (vacuum, space, solid assemblies, sheet metal) | ✅ verified | overkill |
| external natural convection on plates, fins, cylinders, open vertical channels | ✅ checked correlations (±20–30%) | when you need better |
| forced flow over aligned surfaces with a known free stream | ✅ (leading edges and wakes flagged) | when upstream parts disturb the flow |
| bluff bodies, stagnation or wake faces, impinging jets | ⚠️ FAIL, needs h from elsewhere | ✅ |
| internal flows, fans, enclosures with recirculating air | ❌ not modelled | ✅ |
| gaps where boundary layers merge (except open vertical channels) | ❌ FAIL | ✅ |
| local hot spots within a surface due to the flow | ⚠️ average h per patch | ✅ |
| transients, duty cycles, thermal mass | ✅ very fast | expensive |
| uncertainty and sensitivity | ✅ automatic | expensive |
| **checking a CFD result** | ✅ independent estimate, energy split, map of where the two should agree | – |

**To check a CFD model:**

1. Use the same geometry, materials, powers, environment, contact conductances and emissivities as the CFD model.
2. Export the CFD surface temperatures as `x,y,z,T` and run with `--compare`.
3. Look at the **"checks passed"** row. A large difference there points at the CFD: wall mesh resolution, turbulence or wall treatment, buoyancy, boundary conditions, radiation settings, or a missing contact resistance.
4. Compare the **energy split** (convection / radiation / conduction to mounts) with the CFD surface heat-flux integrals.
5. Treat flagged regions as CFD territory.

---

## 13. Applications and scenarios

- **Electronics.** Heat sinks (natural or forced), sheet-metal chassis and trays, enclosures cooled from outside, PCBs as shells with an effective in-plane k, component-to-chassis contacts, LED luminaires, power supplies. *Scenario:* compare 7 and 11 fins in about 15 s each. The channel correlation switches on when the gap drops below 2δ.
- **Spacecraft and vacuum hardware.** With `convection: false` the model is pure conduction plus radiation: brackets, instrument boxes, optical benches, radiators, test articles. *Scenario:* does the bolted joint or the surface finish control an instrument's temperature? Read the sensitivity table. Apply solar or orbital fluxes as region loads.
- **Mechanical and industrial.** Motor and gearbox housings, pipes and tanks (cylinder correlations), platens, moulds, ovens' outer skins, outdoor enclosures (set the radiation temperature to the sky).
- **Batteries.** Cells as lumped bodies or tet solids, busbars and cooling plates as shells, contacts as inputs; warm-up transients and duty cycles.
- **CFD validation.** An independent, mesh-independent estimate of temperatures and of the convection/radiation/conduction split, with a map of where agreement is expected.
- **Test planning.** Fine facet temperatures and profiles show the gradients (for thermocouple placement); transients give the time constants.
- **Reduced-order models.** `network.json` and the `.cir` netlists feed system tools such as Modelica, Simulink or SPICE.
- **Teaching.** Every conductor, correlation and assumption is visible, and the thermal circuit diagrams make the resistance analogy concrete.

**Where the tool rightly stops you:** fan-cooled enclosures (wake, orientation and enclosure FAILs), parts packed closer than δ (gap FAIL), a box in a wind (windward and leeward FAILs), a thick solid forced to `lump` (Biot FAIL), unless you choose to accept it with `assume_lumped` or a lumped region.

---

## 14. Validation

Analytic benchmarks (`python tests/benchmarks.py`; also asserted in `pytest tests/`):

| case | exact | ThermCircuit | error | nodes | run time s |
|---|---|---|---|---|---|
| thin plate, 1-D conduction (shell) | 59.88 K | 59.87 K | −0.02% | 34 | 1.8 |
| solid cube, 1-D conduction (BEM) | 4.000 K | 3.989 K | −0.26% | 112 | 7.5 |
| solid cube, 1-D conduction (tet) | 4.000 K | 4.000 K | 0.00% | 114 | 1.1 |
| contact conductance between blocks | 5.000 K | 5.000 K | 0.00% | 2 | 0.7 |
| radiating block in vacuum | 455.6 K | 455.6 K | 0.00% | 1 | 0.4 |
| vertical plate natural convection h | 5.395 W/m²K | 5.395 W/m²K | 0.00% | 98 | 0.7 |

The suite of 22 tests also covers:

- view factor of aligned parallel unit squares (exact 0.19982; Monte Carlo within 4σ);
- open-sheet extrusion; mitred folds and contact area;
- lumped transient vs the exponential solution;
- per-surface emissivity vs the analytic radiating cube;
- surface picks surviving refinement;
- a user lumped region against the 1-D solution (exact half-length conduction);
- `assume_lumped` skipping the Biot check;
- changed check limits changing a status;
- FAILs for close horizontal plates, windward and leeward faces, and a WARN for bluff leading edges;
- the equivalent-circuit heat balance, and a netlist solve that reproduces every group temperature (including fixed heat-flow paths);
- profile output;
- the CFD comparison fed with the model's own solution;
- the GUI back end round-tripping a case.

All of it runs on both ray-tracing backends (embreex and open3d).

These tests verify that the equations are implemented correctly. How well correlations predict real flows is set by the cited correlations themselves (typically ±20–30%).

---

## 15. Case file reference

All lengths, including mesh coordinates, boxes, picks, profiles, thickness and sizes, are in `units` (m, mm, cm, in, ft). Temperatures are in K, power in W, h in W/m²K, velocity in m/s.

```yaml
units: mm
environment:
  air_temperature: 293.15
  radiation_temperature: 293.15        # default = air (use the sky / space temperature as needed)
  gravity: [0, 0, -9.81]               # direction defines "up"
  flow_velocity: [0, 0, 0]             # free stream; zero = natural convection only
  convection: true                     # false = vacuum
fluid: air                             # or {k:, nu:, alpha:, Pr:, beta:} constants (USER)

bodies:
  - name: part                         # unique
    mesh: part.stl                     # any format trimesh reads; one body per file
    material: aluminium_6061           # aluminium_pure, aluminium_6061, copper, steel_carbon, stainless_304,
                                       # titanium_6al4v, fr4, abs, glass, or {k:, rho:, cp:}
    emissivity: 0.85                   # missing -> 0.9 ASSUMED
    method: auto                       # auto | shell | lump | bem | tet
    thickness: 1.5                     # open surfaces (mid-surface); overrides measured thickness of shells
    assume_lumped: false               # true: one isothermal node, Biot check skipped (USER)

contacts:
  - bodies: [part, bracket]
    conductance: 2000
default_contact_conductance: null      # for detected contacts not listed

# selections: any combination of body / region (box) / surfaces (picked points); they combine with AND
loads:
  - body: part                         # body only: volumetric for shells, whole body otherwise
    power: 10
  - region: {min: [x, y, z], max: [x, y, z]}   # facets whose centroid is inside: surface heat flux
    power: 5
  - surfaces: [[x, y, z, nx, ny, nz]]  # picked point + normal: the whole smooth patch it lies on
    power: 2
fixed_temperatures:
  - surfaces: [[...]]
    temperature: 320
convection_overrides:
  - body: part
    h: 25
emissivity_overrides:
  - surfaces: [[...]]
    emissivity: 0.05
lumped_regions:                        # isothermal regions, one node per body, not checked (USER)
  - name: spreader
    surfaces: [[...]]

checks:                                # assumption-check limits (defaults shown); see section 8
  biot_lumped: 0.1
  biot_shell: 0.1
  boundary_layer_gap: 2.0
  ambient_view_pass: 0.1
  ambient_view_warn: 0.02
  parallel_flow_deg: 15
  wake_shadow: 0.5
  mixed_low: 0.1
  mixed_high: 10
  inclined_max_deg: 60
  mc_sigma: 0.1
  reciprocity: 0.1
  backside_rays: 0.005
  inward_ray_miss: 0.01
  energy_balance: 1.0e-6

outputs:
  profiles:
    - name: along_floor
      start: [x, y, z]
      end: [x, y, z]
      width: null                      # band half-width; default one facet size
      body: null                       # optional: only this body's facets
  circuits: [body]                     # any of body, patch, node
  circuit_capacitors: false            # draw heat capacities to ground

discretisation:
  facet_size: null                     # default scene diagonal / 40
  initial_node_size: null              # default scene diagonal / 6
  min_node_size: null                  # default 2.5 x facet_size
  max_nodes: 600
  max_iterations: 6
  tolerance_K: 1.0                     # node accuracy: max(tolerance_K, tolerance_rel x range)
  tolerance_rel: 0.05
radiation:
  rays: 2000000
  seed: 0
```

**Command line**

```
thermcircuit CASE.yaml [-o OUT] [--transient T_END DT] [--compare CSV] [--compare-units K|C] [--no-sensitivity] [--quiet]
thermcircuit gui [CASE.yaml | FOLDER] [--port 8765] [--host 127.0.0.1] [--no-browser]
```

---

## 16. Python API

```python
from thermcircuit import Case, ThermalModel, write_outputs

case = Case.from_yaml("case.yaml")            # or Case.from_dict({...}); meshes may be trimesh objects
m = ThermalModel(case)
T = m.run()                                   # node temperatures (K), verified and refined
m.sensitivity()
t, history = m.solve_transient(m.net, t_end=600, dt=1.0, T0=293.15)
write_outputs(m, "results", (t, history))      # report, CSVs, VTK, profiles, circuits, netlists

from thermcircuit.circuit import reduce
eq = reduce(m, "body")                        # equivalent circuit: group temperatures, flows, loads
```

`m.net` holds the network (conductors `I, J, G, kind`, radiative matrix `R`, `Ramb`, capacities `C`, loads `Q`), `m.Tfine` the facet temperatures of the verification model, and `m.log` every check.

---

## 17. Limitations

- **No fluid networks or enclosure air nodes.** Internal flows, ducts, fans and trapped air are flagged (enclosure, gap, wake checks), not solved.
- **Correlations** are typically good to about ±20–30%, with one average h per patch: no leading-edge peaks, plumes or local separation.
- **Forced flow assumes a uniform, known free stream.** Wakes and windward/leeward faces are flagged, not modelled.
- **Radiation is grey-diffuse only**, with no specular or spectral surfaces and no participating media. Solar and orbital fluxes go in as region loads.
- **Materials are isotropic with constant properties.** Use an effective k for PCBs and composites.
- **Correlation families:** fin arrays beyond open vertical channels, and enclosures (Rayleigh–Bénard cells), are not included.
- **Mesh quality:** solids must be closed, bodies must not overlap (both checked), and open surfaces need a thickness.
- **Shells** assume a smoothly varying thickness. Very uneven bodies are classified "mixed" and use the tet method.
- **Size.** The network and radiation matrices are dense, so practical up to about 2 000 nodes. The fine model and tet mesh grow with facet count: about 40k facets solves in ~10 s, 460k takes minutes and much more memory. BEM is dense in facets (up to ~4 000 per body).
- **Contact conductance** is always an input and often the dominant uncertainty, so read the sensitivity table.
- **User lumped regions, `assume_lumped` and relaxed limits** are your decisions. They are reported as USER and not verified.
- **The fine verification model checks discretisation, not physics.** It uses the same correlations as the network.
- **Thermal circuits** are equivalents of one solved state (secant resistances). They are not predictive for other loads, and patch- or node-level circuits of one solid contain fixed heat-flow sources wherever heat runs against the mean temperature difference.
- **The GUI** runs one solve at a time per server and shows the last run's results until the next run.

---

## Questions, bugs and contributions

Please report bugs or ask questions in the [GitHub issues](https://github.com/vortex24nair/ThermCircuit/issues). Include your case file, the mesh if you can share it, and the `report.md` or error message. Pull requests are welcome; run `python -m pytest -q tests/` before submitting.

---

## 18. References

- Incropera, DeWitt, Bergman, Lavine, *Fundamentals of Heat and Mass Transfer*, 7th ed., Wiley, 2011: air properties (Table A.4), correlations (chapters 7, 9).
- Churchill & Chu, *Int. J. Heat Mass Transfer* 18 (1975) 1323 (vertical plate) and 1049 (horizontal cylinder).
- Lloyd & Moran, *J. Heat Transfer* 96 (1974) 443 (horizontal surfaces).
- Churchill & Bernstein, *J. Heat Transfer* 99 (1977) 300 (cylinder in cross flow).
- Bar-Cohen & Rohsenow, *J. Heat Transfer* 106 (1984) 116 (vertical parallel plates).
- Churchill, *AIChE J.* 23 (1977) 10 (mixed convection).
- Gebhart, *Heat Transfer*, McGraw-Hill, 1971 (absorption factors).
- Howell, Mengüç, Daun, Siegel, *Thermal Radiation Heat Transfer*, 7th ed., CRC (Monte Carlo view factors; parallel-rectangle view factor).
- Brebbia & Dominguez, *Boundary Elements: An Introductory Course*, WIT Press.
- Dunavant, *Int. J. Numer. Meth. Eng.* 21 (1985) 1129 (triangle quadrature).
- Si, "TetGen", *ACM TOMS* 41 (2015).
- Wald et al., "Embree", *ACM TOG* 33 (2014); Open3D (Zhou, Park, Koltun, 2018).
- Shapira, Shamir, Cohen-Or, *The Visual Computer* 24 (2008) (shape-diameter function).
- schemdraw (C. J. Delker), three.js, three-mesh-bvh (G. Johnson): drawing and GUI libraries.

License: MIT. Third-party licences for the bundled three.js and three-mesh-bvh are in `thermcircuit/gui/static/vendor/`.
