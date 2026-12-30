extends SceneTree

func read_scene(path):
    var doc = GLTFDocument.new()
    var state = GLTFState.new()
    if doc.append_from_file(path, state) != OK:
        return null
    return doc.generate_scene(state)

func _initialize():
    var ext = GLTFDocumentExtensionConvertImporterMesh.new()
    GLTFDocument.register_gltf_document_extension(ext)
    var folder = OS.get_cmdline_user_args()[0]
    var args = OS.get_cmdline_user_args()
    var samples = 21 if args.size() == 2 and args[1] == "21" else 9
    var scene = read_scene(folder.path_join("rig.glb"))
    root.add_child(scene)
    await process_frame
    var player = scene.get_node("AnimationPlayer")
    player.play("Preview")
    var skel = scene.get_node("Skeleton3D")
    var peak = 0.0
    var count = 0
    for i in range(samples):
        player.seek(float(i)/(samples-1), true)
        var reference = read_scene(folder.path_join("pose%d.glb" % i))
        for part in ["Hair", "Head"]:
            var node = skel.get_node(part)
            var target = reference.get_node(part).mesh
            var transforms = []
            for k in range(node.skin.get_bind_count()):
                var idx = node.skin.get_bind_bone(k)
                if node.skin.get_bind_name(k) != &"":
                    idx = skel.find_bone(node.skin.get_bind_name(k))
                if idx < 0:
                    quit(1)
                    return
                transforms.append(skel.get_bone_global_pose(idx) * node.skin.get_bind_pose(k))
            for s in range(node.mesh.get_surface_count()):
                var arrays = node.mesh.surface_get_arrays(s)
                var points = arrays[Mesh.ARRAY_VERTEX]
                var joints = arrays[Mesh.ARRAY_BONES]
                var weights = arrays[Mesh.ARRAY_WEIGHTS]
                var baked = target.surface_get_arrays(s)[Mesh.ARRAY_VERTEX]
                if points.size() != baked.size() or weights.size() != points.size()*4:
                    quit(1)
                    return
                for v in range(points.size()):
                    var pos = Vector3.ZERO
                    for offset in range(4*v,4*v+4):
                        pos += (transforms[joints[offset]] * points[v]) * weights[offset]
                    peak = maxf(peak, pos.distance_to(baked[v]))
                    count += 1
        reference.free()
    print("Godot CPU skinning samples = ", samples, ", positions = ", count, ", max error = ", peak)
    scene.free()
    quit(0 if count == samples * 36 and peak < 0.0001 else 1)
