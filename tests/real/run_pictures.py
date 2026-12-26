"""Colours and detail from the pictures (do_pictures in BLENDER_SCRIPT) with the REAL Blender, against a known answer.
A GLB with a square texture is the truth: it is photographed from the four rig cameras, then its texture is darkened
and blurred the way the 3D models return it, and Misa's own finish_asset has to bring the colours back. A second run
gives it pictures whose drawing sits 4 % lower on the body: nothing may be painted twice.
Usage: BLENDER=... GODOT=... python3 tests/real/run_pictures.py <misa.py> <scratch dir> <model.glb>
<model.glb> is a raw model as the engine makes it (assets/<id>/raw/*_raw.glb, about 1 unit big), not a scaled export.
Must end with PICTURES CHECK PASS. About a minute."""
import json, os, subprocess, sys

HELPER = r'''
import json, math, sys
import bpy
import numpy as np
from mathutils import Vector
cfg = json.loads(sys.argv[-1])
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=cfg["glb"])
mat = next(m for m in bpy.data.materials if m.node_tree and any(n.type == "BSDF_PRINCIPLED" for n in m.node_tree.nodes))
nt = mat.node_tree
bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
src = bsdf.inputs["Base Color"].links[0].from_socket
img = src.node.image


def get():
    a = np.empty(img.size[0] * img.size[1] * 4, np.float32)
    img.pixels.foreach_get(a)
    return a.reshape(img.size[1], img.size[0], 4)


if cfg["do"] == "shoot":
    s = bpy.context.scene
    s.render.engine, s.cycles.samples = "CYCLES", 8
    s.view_settings.view_transform = "Standard"
    s.render.resolution_x = s.render.resolution_y = 1024
    s.world = bpy.data.worlds.new("w")
    s.world.use_nodes = True
    s.world.node_tree.nodes["Background"].inputs[0].default_value = (0.65, 0.65, 0.65, 1)
    em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(src, em.inputs[0])
    nt.links.new(em.outputs[0], next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL").inputs[0])
    cam = bpy.data.objects.new("c", bpy.data.cameras.new("c"))
    cam.data.angle = math.radians(20)
    s.collection.objects.link(cam)
    s.camera = cam
    for name, az in (("front", 0), ("left", 90), ("back", 180), ("right", 270)):
        a = math.radians(az)
        d = Vector((math.sin(a), -math.cos(a), 0))
        cam.location = d * (1.1 * 0.5 / math.tan(math.radians(10)))
        cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
        s.render.filepath = cfg["out"] % name
        bpy.ops.render.render(write_still=True)
        if cfg.get("low"):                         # the same outline, the drawing inside it moved down
            p = bpy.data.images.load(s.render.filepath)
            a = np.empty(1024 * 1024 * 4, np.float32)
            p.pixels.foreach_get(a)
            a = a.reshape(1024, 1024, 4)
            on = np.abs(a - np.median(a[-8:].reshape(-1, 4), 0)).max(2) > 0.05
            b, was = np.roll(a, -cfg["low"], 0), np.roll(on, -cfg["low"], 0)
            a[on & was] = b[on & was]
            p.pixels.foreach_set(a.ravel())
            p.filepath_raw = cfg["low_out"] % name
            p.file_format = "PNG"
            p.save()
elif cfg["do"] == "dull":
    a = get()
    c = a[..., :3]
    for _ in range(3):
        c = (c + np.roll(c, 1, 0) + np.roll(c, -1, 0) + np.roll(c, 1, 1) + np.roll(c, -1, 1)) / 5
    a[..., :3] = c ** 1.6 * np.array([1.0, 0.95, 0.9])
    img.pixels.foreach_set(a.astype(np.float32).ravel())
    img.update()
    img.pack()
    bpy.ops.export_scene.gltf(filepath=cfg["out"], export_format="GLB")
else:
    np.save(cfg["out"], get()[..., :3])
'''

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, ".."))
os.environ["MISA_TARGET"] = sys.argv[1]
import numpy as np
import _load as L
A = L.load_misa()
scratch, glb = os.path.abspath(sys.argv[2]), os.path.abspath(sys.argv[3])
A.PATHS.reset(scratch)
A.ensure_dirs()
A.RT.noninteractive = True
s = A.Settings()
s["blender"], s["godot"], s["previews_3d"] = os.environ["BLENDER"], os.environ["GODOT"], False
helper = os.path.join(scratch, "helper.py")
with open(helper, "w") as f:
    f.write(HELPER)


def blender(**cfg):
    subprocess.run([s["blender"], "--background", "--factory-startup", "--python-exit-code", "1", "--python", helper, "--",
                    json.dumps(cfg)], check=True, stdout=subprocess.DEVNULL, env=A.tool_env())


def texture(path):
    blender(do="read", glb=path, out=os.path.join(scratch, "t.npy"))
    return np.load(os.path.join(scratch, "t.npy"))


blender(do="shoot", glb=glb, out=os.path.join(scratch, "true_%s.png"), low=41, low_out=os.path.join(scratch, "low_%s.png"))
dull = os.path.join(scratch, "dull.glb")
blender(do="dull", glb=glb, out=dull)
truth, before = texture(glb), texture(dull)
bad = 0
for kind in ("true", "low"):
    aid = f"pictures_{kind}"
    adir = os.path.join(A.PATHS.assets, aid)
    for sub in ("reference", "raw", "work", "previews", "exports"):
        os.makedirs(os.path.join(adir, sub), exist_ok=True)
    A.shutil.copy2(dull, os.path.join(adir, "raw", aid + "_raw.glb"))
    views = {}
    for v in A.MV_VIEWS:
        views[v] = os.path.join(adir, "reference", f"{v}.png")
        A.shutil.copy2(os.path.join(scratch, f"{kind}_{v}.png"), views[v])
    A.save_json(os.path.join(adir, "spec.json"), {"id": aid, "views": views, "engine": "pixal3d_mv", "size_m": 1.8,
                                                  "size_axis": "height", "triangle_budget": 200000})
    qa = A.finish_asset(s, {"gpus": []}, aid, quiet=True)
    rep = (qa.get("blender") or {}).get("pictures") or {}
    after = texture(os.path.join(adir, "exports", aid + ".glb"))
    e0, e1 = (float(np.abs(t - truth).max(2).mean()) for t in (before, after))
    painted = float(np.mean([d.get("painted", 0) for d in rep.get("views", {}).values()] or [0]))
    good = qa["verdict"] == "pass" and rep.get("result") == "matched" and e1 < (0.4 if kind == "true" else 0.7) * e0
    print(f"{'ok ' if good else 'BAD'} {kind}: texture error {e0:.3f} -> {e1:.3f}, painted {painted:.2f}, {json.dumps(rep)}", qa["fails"], qa["warnings"])
    bad += not good
    paint = dict(globals().get("paint", {}), **{kind: painted})
if paint["low"] > 0.6 * paint["true"]:
    print("BAD the shifted drawing was painted on", paint)
    bad += 1
print("PICTURES CHECK " + ("FAIL" if bad else "PASS"))
sys.exit(bool(bad))
