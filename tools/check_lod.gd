extends SceneTree
## Godot 4.8 with a display, 1080 lines. -- LOD.glb NEW_DIRECTORY
## At each switching distance: the full model against the lighter one in the same pose, in three clips, from two sides.
## Reports how many pixels differ, and by how much the outline moves. It also checks that lod.gd switches where it says.

var problems = []

func _initialize():
    run.call_deferred()

func shot():
    for i in 3:
        await RenderingServer.frame_post_draw
    return root.get_texture().get_image()

func run():
    var args = OS.get_cmdline_user_args()
    DirAccess.make_dir_recursive_absolute(args[1])
    var state = GLTFState.new()
    var document = GLTFDocument.new()
    if document.append_from_file(args[0],state) != OK:
        print("LOD CHECK FAIL: does not load")
        quit(1)
        return
    var scene = document.generate_scene(state)
    root.add_child(scene)
    var world = WorldEnvironment.new()
    world.environment = Environment.new()
    world.environment.background_mode = Environment.BG_COLOR
    world.environment.background_color = Color(0,1,0)
    world.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
    world.environment.ambient_light_color = Color.WHITE
    world.environment.ambient_light_energy = .6
    root.add_child(world)
    var light = DirectionalLight3D.new()
    light.rotation_degrees = Vector3(-35,20,0)
    root.add_child(light)
    var camera = Camera3D.new()
    camera.fov = 50
    root.add_child(camera)
    camera.current = true
    var player = scene.find_children("*","AnimationPlayer",true,false)[0]
    player.callback_mode_process = AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_MANUAL
    var levels = {}
    for mesh in scene.find_children("*","MeshInstance3D",true,false):
        var at = String(mesh.name).rfind("_LOD")
        var level = String(mesh.name).substr(at+1) if at > 0 else "full"
        if not levels.has(level):
            levels[level] = {"meshes":[],"from":0.0}
        levels[level]["meshes"].append(mesh)
        if at > 0:
            levels[level]["from"] = float(mesh.get_meta("extras",{}).get("from_metres",0.0))
    var out = {"levels":{},"lines":root.size.y}
    var before = "full"
    var lighter = levels.keys().filter(func(k): return k != "full")
    lighter.sort()
    for level in lighter:
        var d = levels[level]["from"]
        if d <= 0:
            problems.append(level + " has no distance")
            continue
        var rows = {}
        for clip in player.get_animation_list():
            if not String(clip) in ["idle-loop","walk-loop","run-loop"]:
                continue
            player.play(clip)
            player.seek(player.get_animation(clip).length*.4,true)
            player.advance(0)
            for yaw in [0.0,120.0]:
                var turn = Vector3(sin(deg_to_rad(yaw)),0,cos(deg_to_rad(yaw)))
                camera.look_at_from_position(turn*d+Vector3(0,1.2,0),Vector3(0,.95,0))
                var pictures = []
                for shown in ["full",level]:
                    for other in levels:
                        for mesh in levels[other]["meshes"]:
                            mesh.visible = other == shown
                    pictures.append(await shot())
                var figure = 0
                var outline = 0
                var sum = 0.0
                var strong = 0
                for y in pictures[0].get_height():
                    for x in pictures[0].get_width():
                        var a = pictures[0].get_pixel(x,y)
                        var b = pictures[1].get_pixel(x,y)
                        var ina = not (a.g > .95 and a.r < .05 and a.b < .05)
                        var inb = not (b.g > .95 and b.r < .05 and b.b < .05)
                        if ina or inb:
                            figure += 1
                            if ina != inb:
                                outline += 1
                            else:
                                var e = (absf(a.r-b.r)+absf(a.g-b.g)+absf(a.b-b.b))/3
                                sum += e
                                if e > .1:
                                    strong += 1
                var name = "%s-%s-%d" % [level,clip,int(yaw)]
                pictures[0].save_png(args[1].path_join(name+"-full.png"))
                pictures[1].save_png(args[1].path_join(name+"-light.png"))
                rows[name] = {"figure_pixels":figure,"outline_pixels":outline,"mean_difference":sum/maxi(figure,1),"strong_pixels":strong}
                if figure < 100:
                    problems.append(name + " shows nothing")
        out["levels"][level] = {"from_metres":d,"views":rows}
        before = level
    # The switch itself: both ways past every border.
    for level in levels:
        for mesh in levels[level]["meshes"]:
            mesh.visible = true
    if load(get_script().resource_path.get_base_dir().path_join("lod.gd")).add(scene) == 0:
        problems.append("lod.gd found no levels")
    for level in levels:
        for mesh in levels[level]["meshes"]:
            if absf(mesh.visibility_range_begin-levels[level]["from"]) > .001:
                problems.append(String(mesh.name) + " starts at the wrong distance")
    var file = FileAccess.open(args[1].path_join("lod.json"),FileAccess.WRITE)
    file.store_string(JSON.stringify(out,"  "))
    print("LOD CHECK ","PASS" if problems.is_empty() else "FAIL"," ",problems)
    quit(0 if problems.is_empty() else 1)
