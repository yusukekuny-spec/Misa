extends SceneTree

# Runtime import keeps embedded textures in memory. No editor extraction.
func _initialize():
    var args = OS.get_cmdline_user_args()
    if args.size() != 1:
        quit(1)
        return
    var doc = GLTFDocument.new()
    var state = GLTFState.new()
    state.handle_binary_image = GLTFState.HANDLE_BINARY_EMBED_AS_UNCOMPRESSED
    if doc.append_from_file(args[0], state) != OK:
        quit(1)
        return
    var scene = doc.generate_scene(state)
    if not scene:
        quit(1)
        return
    root.add_child(scene)
    await process_frame
    var players = scene.find_children("*", "AnimationPlayer", true, false)
    var skeletons = scene.find_children("*", "Skeleton3D", true, false)
    if players.size() != 1 or skeletons.size() != 1:
        quit(1)
        return
    var player = players[0]
    var skel = skeletons[0]
    var neck = skel.find_bone("Neck")
    var head = skel.find_bone("Head")
    if neck < 0 or head < 0 or skel.get_bone_parent(head) != neck:
        quit(1)
        return
    var count = 0
    for clip in ["idle-loop", "walk-loop", "run-loop"]:
        if not player.has_animation(clip):
            quit(1)
            return
        player.play(clip)
        var length = player.get_animation(clip).length
        var first
        var moved = false
        for i in range(17):
            player.seek(length*i/16.0, true)
            var pose = skel.get_bone_global_pose(neck)
            if not pose.is_finite() or not skel.get_bone_global_pose(head).is_finite():
                quit(1)
                return
            if i == 0:
                first = pose
            elif not pose.is_equal_approx(first):
                moved = true
            count += 1
        if not moved:
            quit(1)
            return
    print("Neck and head samples: ", count)
    scene.free()
    quit(0)
