extends SceneTree
## Godot 4.8. Run in a clean project with a display. -- GLB NEW_DIRECTORY FRONT_YAW X Y Z SIZE
## Poses the eyes and lids of a tools/live_eyes.py model, checks the import and the way back to neutral, and saves a
## picture of every pose. X Y Z SIZE frame the face, as tools/face_probe.py prints them.

const POSES = {
    "neutral":[0,0,0,0], "blink_half":[.5,.5,0,0], "blink_closed":[1,1,0,0], "blink_left":[1,0,0,0], "blink_right":[0,1,0,0],
    "look_left":[0,0,22,0], "look_right":[0,0,-22,0], "look_up":[0,0,0,-15], "look_down":[.2,.2,0,15],
    "head_turned":[0,0,-18,0,25], "head_turned_closed":[1,1,0,0,25], "back_to_neutral":[0,0,0,0]}

func fail(message):
    printerr(message)
    quit(1)

func _initialize():
    call_deferred("run")

func run():
    var args = OS.get_cmdline_user_args()
    if args.size() != 7 or DirAccess.dir_exists_absolute(args[1]):
        fail("Expected GLB, a new directory, front yaw and X Y Z SIZE")
        return
    var state = GLTFState.new()
    var document = GLTFDocument.new()
    if document.append_from_file(args[0],state) != OK:
        fail("The GLB does not load")
        return
    var scene = document.generate_scene(state)
    root.add_child(scene)
    for player in scene.find_children("*","AnimationPlayer",true,false):
        player.stop()
    var skeleton = scene.find_children("*","Skeleton3D",true,false)[0]
    var lids = scene.find_children("Lids","MeshInstance3D",true,false)
    if lids.is_empty():
        lids = scene.find_children("*Lids*","*",true,false)
    var report = {"engine":Engine.get_version_info().string, "device":RenderingServer.get_video_adapter_name(), "poses":{}, "checks":{}}
    var bones = {}
    for name in ["Head","LeftEye","RightEye"]:
        bones[name] = skeleton.find_bone(name)
    if lids.is_empty() or -1 in bones.values():
        fail("Lids or eye bones are missing after import")
        return
    lids = lids[0]
    var shapes = {}
    for i in lids.mesh.get_blend_shape_count():
        shapes[str(lids.mesh.get_blend_shape_name(i))] = i
    if not (shapes.has("blink_L") and shapes.has("blink_R")):
        fail("Blend shapes are missing after import: " + str(shapes))
        return
    report.checks["blend_shapes"] = shapes.keys()
    report.checks["eyes_under_head"] = skeleton.get_bone_parent(bones.LeftEye) == bones.Head and skeleton.get_bone_parent(bones.RightEye) == bones.Head
    DirAccess.make_dir_recursive_absolute(args[1])
    var world = WorldEnvironment.new()
    world.environment = Environment.new()
    world.environment.background_mode = Environment.BG_COLOR
    world.environment.background_color = Color(.18,.18,.18)
    world.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
    world.environment.ambient_light_color = Color.WHITE
    world.environment.ambient_light_energy = .45
    root.add_child(world)
    var light = DirectionalLight3D.new()
    light.light_energy = 1.2
    light.rotation_degrees = Vector3(-35,30,0)
    root.add_child(light)
    var camera = Camera3D.new()
    camera.fov = 34
    root.add_child(camera)
    camera.current = true
    var target = Vector3(args[3].to_float(),args[4].to_float(),args[5].to_float())
    var rest = {}
    for name in bones:
        rest[name] = skeleton.get_bone_pose_rotation(bones[name])
    var before = {}
    for name in bones:
        before[name] = skeleton.get_bone_global_pose(bones[name])
    for pose in POSES:
        var p = POSES[pose]
        lids.set_blend_shape_value(shapes["blink_L"],p[0])
        lids.set_blend_shape_value(shapes["blink_R"],p[1])
        for name in ["LeftEye","RightEye"]:
            var turn = Quaternion(Vector3.UP,deg_to_rad(p[2])) * Quaternion(Vector3.RIGHT,deg_to_rad(p[3]))
            skeleton.set_bone_pose_rotation(bones[name],rest[name] * turn)
        var nod = Quaternion(Vector3.UP,deg_to_rad(p[4] if p.size() > 4 else 0))
        skeleton.set_bone_pose_rotation(bones.Head,rest.Head * nod)
        for yaw in ([0,35,-35] if p.size() < 5 else [0]):
            var direction = Vector3.BACK.rotated(Vector3.UP,deg_to_rad(args[2].to_float() + yaw))
            camera.look_at_from_position(target + direction*args[6].to_float()/2/tan(deg_to_rad(17)),target)
            for i in 2:
                await RenderingServer.frame_post_draw
            root.get_texture().get_image().save_png(args[1].path_join("%s_%d.png" % [pose,yaw]))
        var still = true
        for name in bones:
            still = still and skeleton.get_bone_global_pose(bones[name]).is_equal_approx(before[name])
        report.poses[pose] = {"bones_at_rest":still, "blink":[lids.get_blend_shape_value(shapes["blink_L"]),lids.get_blend_shape_value(shapes["blink_R"])]}
    var same = FileAccess.get_sha256(args[1].path_join("neutral_0.png")) == FileAccess.get_sha256(args[1].path_join("back_to_neutral_0.png"))
    report.checks["neutral_picture_restored"] = same
    report.checks["neutral_bones_restored"] = report.poses["back_to_neutral"].bones_at_rest
    var file = FileAccess.open(args[1].path_join("eyes.json"),FileAccess.WRITE)
    file.store_string(JSON.stringify(report,"  "))
    file.close()
    print("EYES CHECK ","PASS" if same and report.checks.neutral_bones_restored and report.checks.eyes_under_head else "FAIL")
    quit()
