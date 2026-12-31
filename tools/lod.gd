class_name MisaLOD
extends Node3D
## Shows the lighter copies made by tools/lod.py in the distance. Put this on a node above the character, or call add().
## Godot switches by the distance to the camera; every level hangs on the same skeleton, so a clip never jumps.

## Larger keeps the full model longer. 1 suits 1080 lines and a camera of 50 degrees. Use 2 for 2160 lines.
@export var stretch := 1.0

func _ready():
    add(self,stretch)

## Returns how many meshes got a range.
static func add(root: Node, stretch_by := 1.0) -> int:
    var chains = {}
    for mesh in root.find_children("*","MeshInstance3D",true,false):
        var name = String(mesh.name)
        var cut = name.rfind("_LOD")
        var part = name.substr(0,cut) if cut > 0 else name
        if not chains.has(part):
            chains[part] = []
        var extras = mesh.get_meta("extras",{})
        chains[part].append([float(extras.get("from_metres",0.0))*stretch_by if cut > 0 else 0.0,mesh])
    var count = 0
    for part in chains:
        var chain = chains[part]
        if chain.size() < 2:
            continue
        chain.sort_custom(func(a, b): return a[0] < b[0])
        for i in chain.size():
            var mesh: MeshInstance3D = chain[i][1]
            mesh.visibility_range_begin = chain[i][0]
            mesh.visibility_range_end = chain[i+1][0] if i+1 < chain.size() else 0.0
            # A little overlap in distance, so that a camera on the border does not flicker.
            mesh.visibility_range_begin_margin = .05*mesh.visibility_range_begin
            mesh.visibility_range_end_margin = .05*mesh.visibility_range_end
            count += 1
    return count
