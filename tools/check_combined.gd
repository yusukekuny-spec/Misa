extends SceneTree
## Godot 4.8 with a display, in a clean project. -- ORIGINAL.glb COMBINED.glb NEW_DIRECTORY FRONT_YAW X Y Z SIZE
## Plays every body clip together with the face clip, and checks that neither disturbs the other, that hiding the hair and
## showing it again changes nothing, and that original, combined, original gives the first picture back.
## X Y Z SIZE frame the face, as tools/face_probe.py prints them. Nothing here judges how it looks.

var problems = []

func _initialize():
    run.call_deferred()

func shot(path = ""):
    for i in 3:
        await RenderingServer.frame_post_draw
    var image = root.get_texture().get_image()
    if path != "":
        image.save_png(path)
    return image

func open(path):
    var state = GLTFState.new()
    var document = GLTFDocument.new()
    if document.append_from_file(path,state) != OK:
        problems.append("does not load: " + path)
        return null
    var scene = document.generate_scene(state)
    root.add_child(scene)
    for player in scene.find_children("*","AnimationPlayer",true,false):
        player.stop()
    return scene

func pose(skeleton, skip = []):
    var out = {}
    for i in skeleton.get_bone_count():
        if not skeleton.get_bone_name(i) in skip:
            out[skeleton.get_bone_name(i)] = skeleton.get_bone_global_pose(i)
    return out

func same(a, b):
    for name in a:
        if not b.has(name) or not a[name].is_equal_approx(b[name]):
            return false
    return true

func run():
    var args = OS.get_cmdline_user_args()
    if args.size() != 8 or DirAccess.dir_exists_absolute(args[2]):
        print("COMBINED CHECK FAIL: expected ORIGINAL COMBINED, a new directory, front yaw and X Y Z SIZE")
        quit(1)
        return
    DirAccess.make_dir_recursive_absolute(args[2])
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
    var face = Vector3(args[4].to_float(),args[5].to_float(),args[6].to_float())
    var size = args[7].to_float()
    var look = func(target, reach, yaw):
        var direction = Vector3.BACK.rotated(Vector3.UP,deg_to_rad(args[3].to_float() + yaw))
        camera.look_at_from_position(target + direction*reach/2/tan(deg_to_rad(17)),target)
    look.call(face,size*2.2,0)

    var first = open(args[0])
    if not first:
        print("COMBINED CHECK FAIL: ",problems)
        quit(1)
        return
    var before = await shot()
    # The same body clip on the original, for comparison with the combined model at the same moment.
    var wanted = {}
    var player = first.find_children("*","AnimationPlayer",true,false)[0]
    var skeleton = first.find_children("*","Skeleton3D",true,false)[0]
    for clip in player.get_animation_list():
        if clip == "RESET":
            continue
        player.play(clip)
        for part in [.15,.5,.8]:
            player.seek(player.get_animation(clip).length*part,true)
            wanted[clip + str(part)] = pose(skeleton)
        player.stop()
    first.free()

    var scene = open(args[1])
    if not scene:
        print("COMBINED CHECK FAIL: ",problems)
        quit(1)
        return
    var report = {"engine":Engine.get_version_info().string, "device":RenderingServer.get_video_adapter_name(), "clips":[], "meshes":[]}
    for node in scene.find_children("*","MeshInstance3D",true,false):
        report.meshes.append(str(node.name))
    player = scene.find_children("*","AnimationPlayer",true,false)[0]
    skeleton = scene.find_children("*","Skeleton3D",true,false)[0]
    var lids = scene.find_children("Lids","MeshInstance3D",true,false)
    var hair = scene.find_children("*Hair*","MeshInstance3D",true,false)
    var rest = await shot(args[2].path_join("rest.png"))
    if hair:
        for node in hair:
            node.visible = false
        await shot(args[2].path_join("without_hair.png"))
        for node in hair:
            node.visible = true
        if (await shot()).get_data() != rest.get_data():
            problems.append("hiding the hair and showing it again changes the picture")
    # Every blend shape alone, on all meshes that have it, then neutral again.
    var names = {}
    for node in scene.find_children("*","MeshInstance3D",true,false):
        for i in node.mesh.get_blend_shape_count() if node.mesh is ArrayMesh else 0:
            var name = str(node.mesh.get_blend_shape_name(i))
            names[name] = names.get(name,[]) + [[node,i]]
    report["blend_shapes"] = names.keys()
    look.call(face,size*1.3,0)
    var neutral = await shot()
    for name in names:
        for pair in names[name]:
            pair[0].set_blend_shape_value(pair[1],1.0)
        if (await shot(args[2].path_join("shape_%s.png" % name))).get_data() == neutral.get_data():
            problems.append("the blend shape %s changes nothing" % name)
        for pair in names[name]:
            pair[0].set_blend_shape_value(pair[1],0.0)
    if (await shot()).get_data() != neutral.get_data():
        problems.append("the face does not return to neutral")
    var expression = null
    if player.has_animation("face-check"):
        expression = AnimationPlayer.new()
        player.get_parent().add_child(expression)
        expression.root_node = expression.get_path_to(player.get_node(player.root_node))
        expression.add_animation_library("",player.get_animation_library(""))
    var count = 0
    for clip in player.get_animation_list():
        if clip == "RESET" or clip == "face-check":
            continue
        report.clips.append(clip)
        for step in [[.15,.6],[.5,1.8],[.8,2.6]]:
            player.play(clip)
            player.seek(player.get_animation(clip).length*step[0],true)
            player.pause()
            if expression:
                expression.play("face-check")
                expression.seek(step[1],true)
                expression.pause()
                if step[1] == 1.8 and lids and (lids[0].get_blend_shape_value(0) < .99 or lids[0].get_blend_shape_value(1) < .99):
                    problems.append("the lids do not close during " + clip)
                if step[1] == 2.6 and skeleton.get_bone_pose_rotation(skeleton.find_bone("LeftEye")).is_equal_approx(skeleton.get_bone_rest(skeleton.find_bone("LeftEye")).basis.get_rotation_quaternion()):
                    problems.append("the eyes do not turn during " + clip)
            # Every bone of the original, one by one. Eyes and swinging hair are additions.
            var now = pose(skeleton)
            if not wanted.has(clip + str(step[0])) or not same(wanted[clip + str(step[0])],now):
                problems.append("the body moves differently in %s at %s" % [clip,step[0]])
            var head = skeleton.global_transform * skeleton.get_bone_global_pose(skeleton.find_bone("Head"))
            var still = skeleton.global_transform * skeleton.get_bone_global_rest(skeleton.find_bone("Head"))
            look.call(head * (still.affine_inverse() * face),size*1.5,0 if step[0] == .15 else (35 if step[0] == .5 else -35))
            await shot(args[2].path_join("%s_%d.png" % [clip.replace("/","_"),step[0]*100]))
            count += 1
    scene.free()
    look.call(face,size*2.2,0)
    var again = open(args[0])
    if (await shot()).get_data() != before.get_data():
        problems.append("original, combined, original does not give the first picture back")
    report["poses"] = count
    report["problems"] = problems
    var file = FileAccess.open(args[2].path_join("combined.json"),FileAccess.WRITE)
    file.store_string(JSON.stringify(report,"  "))
    file.close()
    print("COMBINED CHECK ","PASS" if problems.is_empty() and count > 0 else "FAIL"," ",problems)
    quit(0 if problems.is_empty() else 1)
