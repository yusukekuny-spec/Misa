extends SceneTree
## Godot 4.4 or later with a display. -- CHARACTER.glb REPORT.json [HOW_MANY ...]
## How long a frame takes with 1, 8 and 24 characters that walk, swing their hair and stand at growing distances:
## the full models, and the same with the lighter copies from tools/lod.py if the file has them.
## Times are for this computer and driver; the report names both. Middle, slowest 5 % and slowest 1 % of the frames.

const SETTLE = 40
const FRAMES = 240

func _initialize():
    run.call_deferred()

func part(values, share):
    var v = values.duplicate()
    v.sort()
    return snappedf(v[mini(v.size()-1,int(share*v.size()))],.001)

func run():
    var args = OS.get_cmdline_user_args()
    if args.size() < 2:
        print("SPEED FAIL: expected CHARACTER.glb REPORT.json [HOW_MANY ...]")
        quit(1)
        return
    var document = GLTFDocument.new()
    var state = GLTFState.new()
    var started = Time.get_ticks_usec()
    if document.append_from_file(args[0],state) != OK:
        print("SPEED FAIL: does not load")
        quit(1)
        return
    var first = document.generate_scene(state)
    var load_ms = (Time.get_ticks_usec()-started)/1000.0
    DisplayServer.window_set_vsync_mode(DisplayServer.VSYNC_DISABLED)
    Engine.max_fps = 0
    var here = get_script().resource_path.get_base_dir()
    var sway = load(here.path_join("hair_sway.gd"))
    var lod = load(here.path_join("lod.gd"))
    var lighter = first.find_children("*_LOD*","MeshInstance3D",true,false).size() > 0
    var light = DirectionalLight3D.new()
    light.rotation_degrees = Vector3(-40,25,0)
    light.shadow_enabled = true
    root.add_child(light)
    var world = WorldEnvironment.new()
    world.environment = Environment.new()
    world.environment.background_mode = Environment.BG_COLOR
    world.environment.background_color = Color(.5,.55,.6)
    world.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
    world.environment.ambient_light_color = Color.WHITE
    world.environment.ambient_light_energy = .5
    root.add_child(world)
    var camera = Camera3D.new()
    camera.fov = 50
    root.add_child(camera)
    camera.look_at_from_position(Vector3(0,1.6,2.2),Vector3(0,1.1,-4))
    camera.current = true
    var screen = root.get_viewport_rid()
    RenderingServer.viewport_set_measure_render_time(screen,true)
    var rows = []
    var counts = []
    for x in args.slice(2):
        counts.append(int(x))
    if counts.is_empty():
        counts = [1,8,24]
    for count in counts:
        for use in ([false,true] if lighter else [false]):
            var crowd = Node3D.new()
            root.add_child(crowd)
            for i in count:
                var one = first.duplicate()
                crowd.add_child(one)
                var line = int((sqrt(8.0*i+1)-1)/2)          # 1, 2, 3 ... side by side, 1.5 m apart
                one.position = Vector3((i-line*(line+1)/2-line/2.0)*1.1,0,-1.5*line)
                var player = one.find_children("*","AnimationPlayer",true,false)[0]
                if player.has_animation("walk-loop"):
                    player.get_animation("walk-loop").loop_mode = Animation.LOOP_LINEAR
                    player.play("walk-loop")
                    player.seek(fposmod(i*.37,1.0))
                for skeleton in one.find_children("*","Skeleton3D",true,false):
                    for prefix in ["Hair_","HairL_","HairR_"]:
                        sway.add(skeleton,prefix)
                if use:
                    lod.add(one)
                else:
                    for mesh in one.find_children("*_LOD*","MeshInstance3D",true,false):
                        mesh.visible = false
            for i in SETTLE:
                await process_frame
            var frame = []
            var cpu = []
            var gpu = []
            var last = Time.get_ticks_usec()
            var until = last + 20000000                      # a slow computer stops after 20 seconds
            while frame.size() < FRAMES and (last < until or frame.size() < 10):
                await process_frame
                var now = Time.get_ticks_usec()
                frame.append((now-last)/1000.0)
                last = now
                cpu.append(RenderingServer.viewport_get_measured_render_time_cpu(screen)+RenderingServer.get_frame_setup_time_cpu())
                gpu.append(RenderingServer.viewport_get_measured_render_time_gpu(screen))
            var row = {"characters":count,"lighter_copies":use,"frames":frame.size(),
                "triangles":RenderingServer.viewport_get_render_info(screen,RenderingServer.VIEWPORT_RENDER_INFO_TYPE_VISIBLE,RenderingServer.VIEWPORT_RENDER_INFO_PRIMITIVES_IN_FRAME),
                "draw_calls":RenderingServer.viewport_get_render_info(screen,RenderingServer.VIEWPORT_RENDER_INFO_TYPE_VISIBLE,RenderingServer.VIEWPORT_RENDER_INFO_DRAW_CALLS_IN_FRAME),
                "video_memory_mb":snappedf(Performance.get_monitor(Performance.RENDER_VIDEO_MEM_USED)/1048576.0,.1)}
            for x in [["frame_ms",frame],["cpu_ms",cpu],["gpu_ms",gpu]]:
                row[x[0]] = {"middle":part(x[1],.5),"slowest_5_percent":part(x[1],.95),"slowest_1_percent":part(x[1],.99)}
            rows.append(row)
            print("SPEED ",count," characters, lighter copies ",use,": ",row.frame_ms.middle," ms, ",row.triangles," triangles, ",row.draw_calls," draw calls")
            crowd.free()
            await process_frame
    var out = {"godot":Engine.get_version_info().string,"adapter":RenderingServer.get_video_adapter_name(),"driver":RenderingServer.get_video_adapter_api_version(),
        "software_renderer":RenderingServer.get_video_adapter_type() == RenderingDevice.DEVICE_TYPE_CPU,
        "window":[root.size.x,root.size.y],"load_ms":snappedf(load_ms,.1),"rows":rows}
    var file = FileAccess.open(args[1],FileAccess.WRITE)
    file.store_string(JSON.stringify(out,"  "))
    file.close()
    first.free()
    print("SPEED DONE")
    quit()
