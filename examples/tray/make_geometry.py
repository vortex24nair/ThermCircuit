"""Example 2 geometry (mm): open sheet-metal U-tray (mid-surface, thickness given
in the case) and a solid module sitting on its floor."""
import numpy as np
import trimesh

L, W, H = 200.0, 150.0, 50.0
V = np.array([[-L/2, -W/2, 0], [L/2, -W/2, 0], [L/2, W/2, 0], [-L/2, W/2, 0],      # floor
              [-L/2, -W/2, H], [L/2, -W/2, H], [L/2, W/2, H], [-L/2, W/2, H]])      # wall tops
F = np.array([[0, 1, 2], [0, 2, 3],          # floor, normal +z
              [0, 4, 5], [0, 5, 1],          # wall y=-W/2, normal +y (into tray)
              [3, 2, 6], [3, 6, 7]])         # wall y=+W/2, normal -y
tray = trimesh.Trimesh(V, F, process=True)
tray.export("tray_midsurface.stl")
module = trimesh.creation.box((40.0, 40.0, 10.0))
module.apply_translation([0, 0, 0.75 + 5.0])   # rests on the floor's top skin (t = 1.5 mm)
module.export("module.stl")
print("tray open surface:", not tray.is_watertight, "| module", module.is_watertight)
