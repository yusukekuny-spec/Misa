"""Run in a fresh Blender process with --factory-startup --python-exit-code 1.

Only evaluates existing GLB clips. Never saves the scene or source mesh.
"""
import argparse
import itertools
import json
import sys

import numpy as np


def inspect_mesh(rest, weights, triangles, poses):
    """Check exact bind duplicates and area changes near the weighted neck."""
    if not np.any(weights):
        raise ValueError("no neck influence")
    groups = {}
    for i, xyz in enumerate(rest):
        groups.setdefault(tuple(xyz), []).append(i)
    pairs = [pair for group in groups.values() if weights[group].any()
             for pair in itertools.combinations(group, 2)]
    faces = triangles[weights[triangles].any(axis=1)]
    if not len(faces):
        raise ValueError("no neck faces")

    def areas(points):
        a, b, c = points[faces].transpose(1,0,2)
        return np.linalg.norm(np.cross(b-a,c-a), axis=1)

    base = areas(rest)
    valid = base > 0
    if not np.isfinite(base).all() or not valid.any():
        raise ValueError("invalid bind triangles")
    worst = 0.0
    low, high, travel = float("inf"), 0., 0.
    count = 0
    opened = collapsed = peak_fraction = peak_p99 = 0
    pair_ids = np.array(pairs).T
    for points in poses:
        if points.shape != rest.shape or not np.isfinite(points).all():
            raise ValueError("changed topology or invalid positions")
        count += 1
        current = areas(points)
        opened = max(opened, int(np.count_nonzero(current[~valid] > 0)))
        collapsed = max(collapsed, int(np.count_nonzero(current[valid] == 0)))
        ratio = current[valid]/base[valid]
        peak_p99 = max(peak_p99, float(np.percentile(ratio, 99)))
        extreme = valid & ((current > 2*base) | (current < .5*base))
        peak_fraction = max(peak_fraction, float(base[extreme].sum()/base.sum()))
        low = min(low, float(ratio.min()))
        high = max(high, float(ratio.max()))
        travel = max(travel, float(np.linalg.norm(points[weights]-rest[weights], axis=1).max()))
        if pairs:
            a,b = pair_ids
            worst = max(worst, float(np.linalg.norm(points[a]-points[b],axis=1).max()))
    if not count:
        raise ValueError("missing samples")
    return dict(samples=count, faces=len(faces), duplicate_pairs=len(pairs),
                max_split=worst if pairs else None, min_area_ratio=low,
                max_area_ratio=high, peak_p99=peak_p99, extreme_bind_area_fraction=peak_fraction,
                degenerate_bind=int((~valid).sum()), opened=opened, collapsed=collapsed,
                max_displacement=travel)


def run(path, samples):
    import bpy
    if samples < 2:
        raise ValueError("need at least two samples")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=path)
    scene = bpy.context.scene
    mesh, = [o for o in scene.objects if o.type == "MESH" and "Neck" in o.vertex_groups]
    rig = mesh.find_armature()
    rig.animation_data.use_nla = False
    group = mesh.vertex_groups["Neck"].index
    vertices = mesh.data.vertices
    mask = np.array([any(g.group == group and g.weight > 0 for g in v.groups) for v in vertices])
    rest = np.array([tuple(v.co) for v in vertices])
    faces = np.array([tuple(t.vertices) for t in mesh.data.loop_triangles])
    def frames(action):
        rig.animation_data.action = action
        for t in np.linspace(*action.frame_range, samples):
            scene.frame_set(int(t), subframe=float(t-int(t)))
            obj = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
            raw = np.empty(len(obj.data.vertices)*3, dtype=np.float32)
            obj.data.vertices.foreach_get("co", raw)
            yield raw.reshape(-1,3).astype(float)
    if not bpy.data.actions:
        raise ValueError("no animation")
    return {a.name: inspect_mesh(rest, mask, faces, frames(a)) for a in bpy.data.actions}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("--samples", type=int, default=17)
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    print("NECK_AUDIT", json.dumps(run(args.source, args.samples), allow_nan=False))
