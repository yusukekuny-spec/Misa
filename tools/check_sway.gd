extends SceneTree
## Godot 4.8, no display needed: godot --headless --fixed-fps 60 --script check_sway.gd -- SWAY.glb REPORT.json [HairL_]
## Turns the head and the whole character sharply, at several frame rates and with a stall, and measures the tail.

func _initialize():
    run.call_deferred()

func bone(skeleton, name):
    return skeleton.global_transform * skeleton.get_bone_global_pose(skeleton.find_bone(name))

func tip(skeleton, last):
    # In the head's own space, so that only the swing counts.
    var end = bone(skeleton,last) * Vector3(0,.08,0)
    return bone(skeleton,"Head").affine_inverse() * end

func run():
    var args = OS.get_cmdline_user_args()
    var sway = load(get_script().resource_path.get_base_dir().path_join("hair_sway.gd"))
    var document = GLTFDocument.new()
    var state = GLTFState.new()
    if not args.size() in [2,3] or document.append_from_file(args[0],state) != OK:
        print("SWAY CHECK FAIL: expected SWAY.glb REPORT.json")
        quit(1)
        return
    var chain = args[2] if args.size() == 3 else "Hair_"
    var problems = []
    var report = {"engine":Engine.get_version_info().string, "rates":{}}
    var packed = PackedScene.new()
    var one = document.generate_scene(state)
    for child in one.find_children("*","",true,false):
        child.owner = one
    packed.pack(one)
    one.free()
    var least = 10 if chain == "Hair_" else 2
    for rate in [30,60,144,"stall"]:
        var scene = packed.instantiate()
        root.add_child(scene)
        for player in scene.find_children("*","AnimationPlayer",true,false):
            player.free()
        var skeleton = scene.find_children("*","Skeleton3D",true,false)[0]
        var last = chain + "1"
        while skeleton.find_bone(chain + str(int(last.trim_prefix(chain)) + 1)) >= 0:
            last = chain + str(int(last.trim_prefix(chain)) + 1)
        var before = tip(skeleton,last)
        var root_before = bone(skeleton,"Head").affine_inverse() * bone(skeleton,chain + "1").origin
        var simulator = sway.add(skeleton,chain) if chain == "Hair_" else sway.add(skeleton,chain,12.0,.5,.0,.01)
        if not simulator:
            print("SWAY CHECK FAIL: no hair bones")
            quit(1)
            return
        # Frames always last 1/60 s here; the time scale turns them into the wanted length.
        var step = 1.0/(60 if rate is String else rate)
        Engine.time_scale = 60*step
        var advance = func(seconds, each):
            var left = roundi(seconds/step)
            for i in left:
                each.call(float(i + 1)/left)
                await process_frame
        # What the modifiers did is only readable from their signal: the poses are put back afterwards.
        var seen = {"tip":before, "root":root_before, "most":0.0, "drift":0.0, "wild":false}
        var watch = func():
            seen.tip = tip(skeleton,last)
            seen.most = maxf(seen.most,seen.tip.distance_to(before))
            seen.drift = maxf(seen.drift,(bone(skeleton,"Head").affine_inverse() * bone(skeleton,chain + "1").origin).distance_to(root_before))
            seen.wild = seen.wild or not seen.tip.is_finite()
        simulator.modification_processed.connect(watch)
        await advance.call(1.0,func(_t): pass)
        var row = {"at_rest_mm":seen.most*1000, "capsules":simulator.get_child_count()}
        var head = skeleton.find_bone("Head")
        var rest = skeleton.get_bone_pose_rotation(head)
        seen.most = 0.0
        await advance.call(.2,func(t): skeleton.set_bone_pose_rotation(head,rest * Quaternion(Vector3.UP,deg_to_rad(50*t))))
        row["head_turn_swing_mm"] = seen.most*1000
        if rate is String:
            Engine.time_scale = 30
            await process_frame
            Engine.time_scale = 1
        # Resting against a turned head's own shape: the tail should come back to where the sculptor put it.
        await advance.call(.3,func(_t): pass)
        row["after_0.3_s_mm"] = seen.tip.distance_to(before)*1000
        await advance.call(1.7,func(_t): pass)
        var late = seen.tip
        await advance.call(.3,func(_t): pass)
        row["still_moving_mm"] = seen.tip.distance_to(late)*1000
        row["after_2_s_mm"] = seen.tip.distance_to(before)*1000
        skeleton.set_bone_pose_rotation(head,rest)
        await advance.call(2.0,func(_t): pass)
        row["back_home_mm"] = seen.tip.distance_to(before)*1000
        seen.most = 0.0
        await advance.call(.4,func(t): scene.position = Vector3(1.6*t,0,0))
        row["dash_swing_mm"] = seen.most*1000
        await advance.call(2.0,func(_t): pass)
        # A jump to another place, with a reset, must not swing at all.
        scene.position = Vector3(100,5,-30)
        simulator.reset()
        seen.most = 0.0
        await advance.call(.5,func(_t): pass)
        row["after_jump_and_reset_mm"] = seen.most*1000
        row["root_drift_mm"] = seen.drift*1000
        report.rates[str(rate)] = row
        if seen.wild:
            problems.append("%s: the simulation blew up" % rate)
        if row.at_rest_mm > 3:
            problems.append("%s: the tail does not keep its shape at rest" % rate)
        if row.head_turn_swing_mm < least or row.dash_swing_mm < least:
            problems.append("%s: the tail does not swing" % rate)
        # A lock beside the face may come to rest on the shoulder it was turned onto; it only has to lie still there.
        var far = chain == "Hair_" and (row["after_2_s_mm"] > 25 or row["after_2_s_mm"] > .5*row.head_turn_swing_mm)
        if far or row.still_moving_mm > 1 or row.back_home_mm > 3:
            problems.append("%s: the tail does not settle" % rate)
        if row.after_jump_and_reset_mm > 5:
            problems.append("%s: the tail whips after a jump" % rate)
        if row.root_drift_mm > .1:
            problems.append("%s: the root leaves the head" % rate)
        scene.free()
    var most = report.rates.values().map(func(r): return r.head_turn_swing_mm)
    if most.max() > 2*most.min():
        problems.append("the swing depends on the frame rate")
    report["problems"] = problems
    var file = FileAccess.open(args[1],FileAccess.WRITE)
    file.store_string(JSON.stringify(report,"  "))
    file.close()
    print("SWAY CHECK ","PASS" if problems.is_empty() else "FAIL"," ",problems)
    quit(0 if problems.is_empty() else 1)
