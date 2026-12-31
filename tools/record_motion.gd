extends SceneTree
## Godot 4.4 or later, no display needed:
## godot --headless --fixed-fps 60 --script record_motion.gd -- CHARACTER.glb POSES.json CLIP [SECONDS]
## Plays a clip with swinging hair and writes where every bone was, frame by frame, for tools/clipping.py --poses.

func _initialize():
    run.call_deferred()

func run():
    var args = OS.get_cmdline_user_args()
    var document = GLTFDocument.new()
    var state = GLTFState.new()
    if not args.size() in [3,4] or document.append_from_file(args[0],state) != OK:
        print("RECORD FAIL: expected CHARACTER.glb POSES.json CLIP [SECONDS]")
        quit(1)
        return
    var scene = document.generate_scene(state)
    root.add_child(scene)
    var skeleton = scene.find_children("*","Skeleton3D",true,false)[0]
    var player = scene.find_children("*","AnimationPlayer",true,false)[0]
    if not player.has_animation(args[2]):
        print("RECORD FAIL: no clip called ",args[2])
        quit(1)
        return
    var sway = load(get_script().resource_path.get_base_dir().path_join("hair_sway.gd"))
    var simulators = []
    for prefix in ["Hair_","HairL_","HairR_"]:
        var one = sway.add(skeleton,prefix) if prefix == "Hair_" else sway.add(skeleton,prefix,12.0,.5,.0,.01)
        if one:
            simulators.append(one)
    if simulators.is_empty():
        print("RECORD FAIL: no hair bones")
        quit(1)
        return
    player.get_animation(args[2]).loop_mode = Animation.LOOP_LINEAR
    player.play(args[2])
    var names = []
    for i in skeleton.get_bone_count():
        names.append(skeleton.get_bone_name(i))
    var frames = []
    var seen = [null]
    # The modifiers' result can only be read from their signal; the last one has everything.
    simulators.back().modification_processed.connect(func():
        var row = []
        for i in skeleton.get_bone_count():
            var t = skeleton.get_bone_global_pose(i)
            for c in [t.basis.x,t.basis.y,t.basis.z,t.origin]:
                row.append_array([snappedf(c.x,1e-6),snappedf(c.y,1e-6),snappedf(c.z,1e-6)])
        seen[0] = row)
    var count = roundi(60*(float(args[3]) if args.size() == 4 else 3.0))
    for i in count + 60:                         # one second to settle first
        await process_frame
        if i >= 60 and seen[0] != null:
            frames.append(seen[0])
    var file = FileAccess.open(args[1],FileAccess.WRITE)
    file.store_string(JSON.stringify({"fps":60,"clip":args[2],"bones":names,"frames":frames}))
    file.close()
    print("RECORDED ",frames.size()," frames")
    quit()
