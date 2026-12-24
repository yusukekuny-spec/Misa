"""Runs inside Blender: a plain test figure (1.8 m, capsule limbs, known joints) as a textured GLB with colour, normal
and occlusion/roughness/metallic maps, like Misa's own exports. blender -b --python rig_figure.py -- out.glb pose
pose: t (arms level), a (45 degrees), down (15 degrees from the body), sword (a, with a long blade in the right hand),
close (straight down and grown together with the body), robe (a, in a robe down to the feet)."""
import json, math, sys
import bpy
import numpy as np
from mathutils import Vector

out, pose = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
ang = math.radians({"t": 0, "a": 45, "down": 72, "sword": 40, "close": 88, "robe": 45}[pose])
J = {"Neck": (0, 0, 1.52), "Head": (0, 0, 1.58)}
tubes = [((0, 0, 0.98), (0, 0, 1.40), 0.135), ((0, 0, 1.40), (0, 0, 1.60), 0.055)]
balls = [((0, -0.01, 1.68), 0.12)]
for name, s in (("Left", 1), ("Right", -1)):
    d = Vector((s * math.cos(ang), 0, -math.sin(ang)))
    sh = Vector((s * 0.18, 0, 1.43))
    el, wr = sh + d * 0.29, sh + d * 0.54
    hip, kn, an = Vector((s * 0.10, 0, 0.93)), Vector((s * 0.11, 0, 0.50)), Vector((s * 0.12, 0.02, 0.09))
    J.update({name + "UpperArm": sh, name + "LowerArm": el, name + "Hand": wr, name + "UpperLeg": hip, name + "LowerLeg": kn, name + "Foot": an})
    tubes += [((0, 0, 1.40), sh, 0.06), (sh, el, 0.047), (el, wr, 0.038), (wr, wr + d * 0.16, 0.03), (hip, kn, 0.075), (kn, an, 0.05),
              (an + Vector((0, 0.03, -0.045)), an + Vector((0, -0.17, -0.05)), 0.04)]
    if pose == "sword" and s < 0:
        tubes.append((wr + d * 0.08, wr + d * 0.08 + Vector((0, -1.0, 0.1)), 0.02))
objs = []
for a, b, r in tubes:
    a, b = Vector(a), Vector(b)
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=r, depth=(b - a).length, location=(a + b) / 2,
                                        rotation=(b - a).to_track_quat("Z", "Y").to_euler())
    objs.append(bpy.context.object)
    balls += [(a, r), (b, r)]
if pose == "robe":
    bpy.ops.mesh.primitive_cone_add(vertices=48, radius1=0.32, radius2=0.14, depth=1.02, location=(0, 0, 0.55))
    objs.append(bpy.context.object)
for p, r in balls:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=r, location=p)
    objs.append(bpy.context.object)
for o in objs:
    o.select_set(True)
bpy.ops.object.join()
ob = bpy.context.object
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
ob.data.remesh_voxel_size = 0.007
bpy.ops.object.voxel_remesh()
low = min(v.co.z for v in ob.data.vertices)
ob.data.transform(__import__("mathutils").Matrix.Translation((0, 0, -low)))
m = ob.modifiers.new("t", "TRIANGULATE")
bpy.ops.object.modifier_apply(modifier="t")
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.smart_project(island_margin=0.002)
bpy.ops.object.mode_set(mode="OBJECT")
ob.data.polygons.foreach_set("use_smooth", [True] * len(ob.data.polygons))


def image(name, rgb, space):
    img = bpy.data.images.new(name, 512, 512)
    img.colorspace_settings.name = space
    img.pixels.foreach_set(np.tile(np.array([*rgb, 1.0], dtype=np.float32), 512 * 512))
    img.pack()
    return img


mat = bpy.data.materials.new("figure")
mat.use_nodes = True
nt = mat.node_tree
bs = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
ob.data.materials.append(mat)


def tex(name, rgb, space="Non-Color"):
    n = nt.nodes.new("ShaderNodeTexImage")
    n.image = image(name, rgb, space)
    return n


nt.links.new(tex("color", (0.8, 0.3, 0.1), "sRGB").outputs[0], bs.inputs["Base Color"])
nm = nt.nodes.new("ShaderNodeNormalMap")
nt.links.new(tex("normal", (0.5, 0.5, 1.0)).outputs[0], nm.inputs["Color"])
nt.links.new(nm.outputs[0], bs.inputs["Normal"])
sep = nt.nodes.new("ShaderNodeSeparateColor")
nt.links.new(tex("orm", (0.9, 0.6, 0.2)).outputs[0], sep.inputs[0])
nt.links.new(sep.outputs[1], bs.inputs["Roughness"])
nt.links.new(sep.outputs[2], bs.inputs["Metallic"])
grp = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
grp.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
g = nt.nodes.new("ShaderNodeGroup")
g.node_tree = grp
nt.links.new(sep.outputs[0], g.inputs["Occlusion"])
bpy.ops.export_scene.gltf(filepath=out, export_format="GLB")
with open(out + ".json", "w") as f:
    json.dump({k: [v[0], v[1], v[2] - low] for k, v in J.items()}, f)
