"""Blender side of attachment_engines.py. Compare at 50 ms intervals."""
import json
from pathlib import Path
import sys

import bpy
import numpy as np

heads = []
for style in ("A","B"):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    path = Path(sys.argv[-1])/style
    frames = json.loads((path/"expected.json").read_text())
    scene = bpy.context.scene
    scene.render.fps = 40
    bpy.ops.import_scene.gltf(filepath=str(path/"rig.glb"))
    errors = []
    heads.append([])
    for i,frame in enumerate(frames):
        scene.frame_set(2*i)
        deps = bpy.context.evaluated_depsgraph_get()
        for name,expected in frame.items():
            obj = scene.objects[name].evaluated_get(deps)
            points = np.array([list(obj.matrix_world@v.co) for v in obj.data.vertices])
            points = points[:,[0,2,1]]*[1,1,-1]
            # UV splits can duplicate points on import. Compare both directions.
            distances = np.linalg.norm(points[:,None]-np.array(expected)[None,:],axis=-1)
            errors.append(max(distances.min(0).max(),distances.min(1).max()))
            if name == "Head":
                heads[-1].append(points)
    print(style,"peak error",max(errors))
    if not np.isfinite(errors).all() or max(errors) >= 1e-5:
        raise ValueError("Blender attachment mismatch")
np.testing.assert_array_equal(heads[0],heads[1])
