extends SceneTree
## Run by tools/fresh_import.py inside a new project. -- res://character.glb OUT.json
## Lists what Godot's importer made of the file.

func _initialize():
    var args = OS.get_cmdline_user_args()
    var packed = load(args[0])
    if packed == null:
        print("INVENTORY FAIL")
        quit(1)
        return
    var scene = packed.instantiate()
    root.add_child(scene)
    var out = {"meshes":{},"clips":{},"skeletons":[]}
    for mesh in scene.find_children("*","MeshInstance3D",true,false):
        var m: Mesh = mesh.mesh
        var surfaces = []
        for i in m.get_surface_count():
            var arrays = m.surface_get_arrays(i)
            var material = mesh.get_active_material(i)
            var textures = {}
            if material is BaseMaterial3D:
                for slot in ["albedo_texture","normal_texture","roughness_texture","metallic_texture"]:
                    var t = material.get(slot)
                    if t:
                        textures[slot] = [t.get_width(),t.get_height()]
            var normals = arrays[Mesh.ARRAY_NORMAL]
            var bad = 0
            for v in normals:
                if absf(v.length()-1) > .02:
                    bad += 1
            surfaces.append({"triangles":arrays[Mesh.ARRAY_INDEX].size()/3,"points":arrays[Mesh.ARRAY_VERTEX].size(),"material":material != null,
                "textures":textures,"bad_normals":bad,"skinned":arrays[Mesh.ARRAY_WEIGHTS] != null})
        var shapes = []
        for i in m.get_blend_shape_count():
            shapes.append(m.get_blend_shape_name(i))
        var box = m.get_aabb()
        out["meshes"][String(mesh.name)] = {"surfaces":surfaces,"shapes":shapes,"low":[box.position.x,box.position.y,box.position.z],
            "high":[box.end.x,box.end.y,box.end.z],"skin":mesh.skin != null and mesh.get_node_or_null(mesh.skeleton) is Skeleton3D,
            "visible":mesh.is_visible_in_tree()}
    for skeleton in scene.find_children("*","Skeleton3D",true,false):
        var bones = {}
        for i in skeleton.get_bone_count():
            var o = skeleton.get_bone_global_rest(i).origin
            bones[skeleton.get_bone_name(i)] = [o.x,o.y,o.z]
        out["skeletons"].append(bones)
    for player in scene.find_children("*","AnimationPlayer",true,false):
        for name in player.get_animation_list():
            var a = player.get_animation(name)
            out["clips"][String(name)] = {"seconds":a.length,"tracks":a.get_track_count(),"loops":a.loop_mode != Animation.LOOP_NONE}
    var file = FileAccess.open(args[1],FileAccess.WRITE)
    file.store_string(JSON.stringify(out,"  "))
    file.close()
    print("INVENTORY DONE")
    quit(0)
