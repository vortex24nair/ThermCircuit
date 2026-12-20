"""Build the example heat-sink STL (mm): vertical base plate with vertical fins,
so the fin channels are open at top and bottom."""
import numpy as np
import trimesh

W, H, tb = 60.0, 80.0, 5.0         # base width (x), height (z), thickness (y)
nfin, tf, Lf = 7, 1.5, 30.0        # fins: count, thickness, length (y)
parts = [trimesh.creation.box((W, tb, H))]
pitch = (W - tf) / (nfin - 1)
for i in range(nfin):
    x = -W / 2 + tf / 2 + i * pitch
    fin = trimesh.creation.box((tf, Lf, H))
    fin.apply_translation([x, tb / 2 + Lf / 2 - 0.01, 0])
    parts.append(fin)
try:
    from manifold3d import Manifold, Mesh
    ms = [Manifold(Mesh(p.vertices.astype(np.float32), p.faces.astype(np.uint32))) for p in parts]
    u = ms[0]
    for m in ms[1:]:
        u = u + m
    out = u.to_mesh()
    sink = trimesh.Trimesh(out.vert_properties[:, :3], out.tri_verts)
except ImportError:
    sink = trimesh.boolean.union(parts)
sink.export("heatsink.stl")
print("heatsink.stl", len(sink.faces), "faces, watertight:", sink.is_watertight, "volume", sink.volume)
