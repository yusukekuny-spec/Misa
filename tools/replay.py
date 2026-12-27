"""Offline Misa character archive replay. Run through Blender with --disable-autoexec."""
import ast
import hashlib
import json
import math
from pathlib import Path
import resource
import runpy
import struct
import sys
import tempfile
import time
import zipfile

import bpy
import numpy as np
from mathutils import Vector

APP = Path(__file__).resolve().parents[1] / "misa.py"
misa = runpy.run_path(str(APP))
# Use the production helpers without executing the job entry point.
tree = ast.parse(misa["RIG_SCRIPT"])
tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef) and
             f.name in ("verts_np", "edges_np", "scan_motion")]
exec(compile(tree, "misa-rig", "exec"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_asset(path):
    with zipfile.ZipFile(path) as z:
        def one(suffix, limit):
            found = [f for f in z.infolist() if f.filename.endswith(suffix)]
            if len(found) != 1 or found[0].file_size > limit:
                raise ValueError("expected one bounded " + suffix)
            return z.read(found[0])
        spec = json.loads(one("/spec.json", 1 << 20))
        report = json.loads(one("/work/rig-report.json", 8 << 20))
        data = one("_rigged.glb", 512 << 20)
    magic, version, size, length, kind = struct.unpack_from("<4sIII4s", data)
    if (magic, version, size, kind) != (b"glTF", 2, len(data), b"JSON") or length > 32 << 20:
        raise ValueError("invalid GLB")
    meta = json.loads(data[20:20 + length])
    if any("uri" in r for k in ("images", "buffers") for r in meta.get(k, [])):
        raise ValueError("only self-contained GLBs are supported")
    return spec, report, data


VIEWS = ("face", "front", "profile", "hair", "idle", "walk", "run", "heat")


class Stages:
    """Only finished stages have a checksum. Partial files never replace an accepted replay."""
    def __init__(self, folder):
        self.folder = folder
        self.index = folder/"stages.json"
        self.entries = json.loads(self.index.read_text()) if self.index.exists() else {}

    def cached(self, path):
        row = self.entries.get(path.name)
        return row and path.is_file() and row["sha256"] == digest(path.read_bytes())

    def record(self, path, started):
        self.entries[path.name] = dict(sha256=digest(path.read_bytes()),
                                       seconds=round(time.monotonic()-started, 3),
                                       process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        temp = self.index.with_suffix(".tmp")
        temp.write_text(json.dumps(self.entries, indent=2))
        temp.replace(self.index)


def render_setup(stages):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 1
    sc.cycles.use_denoising = False
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.view_settings.view_transform = "Standard"
    sc.world = bpy.data.worlds.new("Neutral")
    sc.world.color = (0.17, 0.19, 0.23)
    bpy.ops.object.camera_add()
    camera = sc.camera = bpy.context.object
    camera.data.type = "ORTHO"

    def view(path, angle, center, scale):
        if stages.cached(path):
            print("Reusing", path.name)
            return
        started = time.monotonic()
        sc.render.resolution_x = sc.render.resolution_y = 640
        direction = Vector((math.sin(angle), -math.cos(angle), 0))
        camera.location = Vector((0, 0, center)) + 5 * direction
        camera.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
        camera.data.ortho_scale = scale
        sc.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        stages.record(path, started)
    return view


def unlit(mat, color):
    nt = mat.node_tree
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(color, em.inputs[0])
    nt.links.new(em.outputs[0], out.inputs[0])


def render_views(obj, arm, rows, folder, stages):
    view = render_setup(stages)
    anim = arm.animation_data
    anim.use_nla = False
    arm.data.pose_position = "REST"
    for mat in obj.data.materials:
        shader = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        unlit(mat, shader.inputs["Base Color"].links[0].from_socket)
    bpy.context.view_layer.update()
    h = obj.dimensions.z
    for name, angle, center, scale in [("front", 0, .5, 1.07), ("face", 0, .876, .29),
                                       ("profile", math.pi/2, .855, .36), ("hair", math.pi, .80, .45)]:
        view(folder/(name+".png"), angle, h*center, h*scale)
    arm.data.pose_position = "POSE"
    for name, row in rows.items():
        anim.action = bpy.data.actions[name]
        start, end = anim.action.frame_range
        t = start + (end-start) * 0.25  # same cycle phase across assets
        bpy.context.scene.frame_set(math.floor(t), subframe=t % 1)
        label = name.split("-")[0]
        view(folder/(label+".png"), -0.72, h*.5, 1.15*h)
    name = max(rows, key=lambda k: rows[k]["worst"])
    anim.action = bpy.data.actions[name]
    t = rows[name]["frame"]
    bpy.context.scene.frame_set(math.floor(t), subframe=t % 1)
    e = edges_np(obj.data)
    def lengths(points):
        return np.linalg.norm(points[e[:, 0]] - points[e[:, 1]], axis=1)
    rest = lengths(verts_np(obj.data))
    points = verts_np(obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data)
    ratio = lengths(points) / np.maximum(rest, np.median(rest))
    value = np.zeros(len(points))
    np.maximum.at(value, e.ravel(), np.repeat(ratio, 2))
    u = np.clip((value-1)/1.5, 0, 1)
    rgba = np.column_stack((np.minimum(1, 2*u)+.025, .15+.55*(1-abs(2*u-1)),
                            .55*(1-u), np.ones(len(u)))).astype(np.float32)
    attr = obj.data.color_attributes.new(name="Stretch", type="FLOAT_COLOR", domain="POINT")
    attr.data.foreach_set("color", rgba.ravel())
    for mat in obj.data.materials:
        node = mat.node_tree.nodes.new("ShaderNodeVertexColor")
        node.layer_name = attr.name
        unlit(mat, node.outputs[0])
    view(folder/"heat.png", 0, h*.5, h*1.15)


def replay(path, root):
    started = time.monotonic()
    spec, report, data = read_asset(path)
    provenance = dict(glb=digest(data), spec=digest(json.dumps(spec, sort_keys=True).encode()),
                      report=digest(json.dumps(report, sort_keys=True).encode()),
                      script=digest(Path(__file__).read_bytes()), app=digest(APP.read_bytes()),
                      blender=bpy.app.version_string, renderer="Cycles CPU", seed=spec.get("seed"),
                      misa=spec.get("misa"))
    key = digest(json.dumps(provenance, sort_keys=True).encode())[:20]
    out = root/key
    if out.exists():
        result = json.loads((out/"audit.json").read_text())
        if (result["inputs"] != provenance or set(result["renders"]) != {v+".png" for v in VIEWS}
                or not all(digest((out/n).read_bytes()) == v for n,v in result["renders"].items())):
            raise ValueError("cache changed, use a fresh output directory")
        print("Cached", path.name, out)
        return
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        src = Path(tmp)/"input.glb"
        src.write_bytes(data)
        bpy.ops.wm.read_factory_settings(use_empty=True)
        if "FINISHED" not in bpy.ops.import_scene.gltf(filepath=str(src)):
            raise RuntimeError("cannot load GLB")
        obj, = [o for o in bpy.context.scene.objects if o.type == "MESH" and o.find_armature()]
        arm = obj.find_armature()
        for other in bpy.context.scene.objects:
            if other.type == "MESH" and other != obj:
                other.hide_render = True
        acts = list(bpy.data.actions)
        if sorted(a.name.split("-")[0] for a in acts) != ["idle", "run", "walk"]:
            raise ValueError("requires a Misa idle/walk/run rig")
        folder = root/("." + key + ".partial")
        folder.mkdir(exist_ok=True)
        stages = Stages(folder)
        motion = folder/"motion.json"
        if stages.cached(motion):
            rows = json.loads(motion.read_text())
            print("Reusing motion")
        else:
            stamp = time.monotonic()
            rows = scan_motion(obj, arm, acts)
            motion.write_text(json.dumps(rows))
            stages.record(motion, stamp)
            stages.entries.pop("heat.png", None)
        render_views(obj, arm, rows, folder, stages)
        result = dict(inputs=provenance, asset=spec["id"], stretch=rows,
                      triangles=len(obj.data.loop_triangles), budget=spec.get("triangle_budget"),
                      attachment_error=misa["rig_attachment_error"](report),
                      seconds=round(time.monotonic()-started, 2), stages=stages.entries,
                      source_peak_vram_mb=spec.get("generate", {}).get("peak_vram_mb"),
                      renders={p.name:digest(p.read_bytes()) for p in folder.glob("*.png")})
        if len(result["renders"]) != 8:
            raise RuntimeError("missing comparison view")
        (folder/"audit.json").write_text(json.dumps(result, indent=2))
        folder.rename(out)
        print("Saved", path.name, out)


if __name__ == "__main__":
    target, *archives = sys.argv[sys.argv.index("--")+1:]
    if not archives:
        raise SystemExit("Expected OUTPUT ARCHIVE.zip [...]")
    root = Path(target).resolve()
    root.mkdir(parents=True, exist_ok=True)
    for archive in archives:
        replay(Path(archive), root)
