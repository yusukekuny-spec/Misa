extends SceneTree
## Godot 4.8. Run in a clean project. -- GLB NEW_DIRECTORY FRONT_YAW [--plan] [--face X Y Z SIZE]
## --face frames a square of SIZE metres around a point in the model's own space (tools/face_probe.py prints it),
## from nine directions, and adds the lit material under light from the left, the right and behind.
## FRONT_YAW is camera azimuth in degrees, measured from +Z towards +X.

const VIEWS = {"front":0, "profile_minus":-90, "profile_plus":90,
    "oblique_minus":-45, "oblique_plus":45, "rear":180, "close":0, "gameplay_proxy":150}
const FACE_VIEWS = {"front":0, "yaw_m15":-15, "yaw_p15":15, "yaw_m30":-30, "yaw_p30":30,
    "yaw_m45":-45, "yaw_p45":45, "yaw_m90":-90, "yaw_p90":90, "front_far":0}
const LIGHTS = {"lit":[-35,30], "lit_left":[-15,-70], "lit_right":[-15,70], "lit_behind":[-30,170]}

func fail(message):
    printerr(message)
    quit(1)

func _initialize():
    run.call_deferred()

func run():
    var args = OS.get_cmdline_user_args()
    var face = []
    var at = args.find("--face")
    if at >= 0:
        for text in args.slice(at+1,at+5):
            if text.is_valid_float() and is_finite(text.to_float()):
                face.append(text.to_float())
        args = args.slice(0,at) + args.slice(at+5)
        if face.size() != 4 or face[3] <= 0:
            fail("--face needs X Y Z and a size in metres")
            return
    var plan = args.size() == 4 and args[3] == "--plan"
    if args.size() != (4 if plan else 3) or not args[2].is_valid_float() or not is_finite(args[2].to_float()):
        fail("Expected GLB, fresh directory, numeric front yaw and optional --plan")
        return
    var source = args[0]
    var folder = args[1]
    if not source.is_absolute_path() or not folder.is_absolute_path() or not FileAccess.file_exists(source):
        fail("Use absolute paths and an existing GLB")
        return
    if not plan and DisplayServer.get_name() == "headless":
        fail("Native rendering requires a display. Use --plan for camera checks only.")
        return
    var digest = FileAccess.get_sha256(source)
    var ext = GLTFDocumentExtensionConvertImporterMesh.new()
    GLTFDocument.register_gltf_document_extension(ext)
    var doc = GLTFDocument.new()
    var state = GLTFState.new()
    if digest.is_empty() or doc.append_from_file(source,state) != OK:
        fail("Could not load source")
        return
    var model = doc.generate_scene(state)
    if not model:
        fail("Scene generation failed")
        return
    model.process_mode = Node.PROCESS_MODE_DISABLED
    root.add_child(model)
    var meshes = model.find_children("*","MeshInstance3D",true,false)
    if model is MeshInstance3D:
        meshes.append(model)
    var bounds = AABB()
    var originals = []
    for node in meshes:
        if not node.mesh or not node.is_visible_in_tree():
            continue
        var box = node.global_transform * node.get_aabb()
        bounds = box if originals.is_empty() else bounds.merge(box)
        var surfaces = []
        for i in node.mesh.get_surface_count():
            var material = node.get_active_material(i)
            if material != null and not material is BaseMaterial3D:
                fail("Unsupported shader for the unlit comparison")
                return
            var unlit = material.duplicate() if material else StandardMaterial3D.new()
            unlit.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
            surfaces.append([node.get_surface_override_material(i),unlit])
        originals.append([node,node.material_override,surfaces])
    var height = bounds.size.y
    if originals.is_empty() or not bounds.is_finite() or height <= 0:
        fail("No visible mesh bounds")
        return
    var camera = Camera3D.new()
    root.add_child(camera)
    camera.current = true
    camera.near = height * 0.005
    camera.far = height * 20
    var light = DirectionalLight3D.new()
    root.add_child(light)
    light.rotation_degrees = Vector3(-35,30,0)
    light.light_energy = 1.2
    var env = Environment.new()
    env.background_mode = Environment.BG_COLOR
    env.background_color = Color(0.19,0.19,0.19)
    env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
    env.ambient_light_color = Color.WHITE
    env.ambient_light_energy = 0.45
    camera.environment = env
    var clay = StandardMaterial3D.new()
    clay.albedo_color = Color(0.7,0.7,0.7)
    clay.roughness = 1
    if DirAccess.dir_exists_absolute(folder) or DirAccess.make_dir_absolute(folder) != OK:
        fail("Use a new output directory with an existing parent")
        return
    var record = {"plan_only":plan, "source_sha256":digest, "height":height, "pose":"static import",
        "version":Engine.get_version_info().string, "started_utc":Time.get_datetime_string_from_system(true),
        "renderer":RenderingServer.get_current_rendering_method(), "device":RenderingServer.get_video_adapter_name(),
        "light_degrees":[-35,30,0], "light_energy":1.2, "ambient_energy":0.45, "views":[]}
    var views = VIEWS if face.is_empty() else FACE_VIEWS
    var modes = ["clay","unlit","lit"] if face.is_empty() else ["clay","unlit"] + LIGHTS.keys()
    if not face.is_empty():
        record["face"] = face
        record["lights"] = LIGHTS
    for label in views:
        var target = bounds.get_center()
        var distance = height * 2
        camera.fov = 34
        if label == "close":
            target.y += height * 0.39
            distance = height * 0.53
        elif label == "gameplay_proxy":
            distance = height * 3
            camera.fov = 50
        if not face.is_empty():
            target = Vector3(face[0],face[1],face[2])
            distance = face[3]/2/tan(deg_to_rad(17))*(4 if label == "front_far" else 1)
        var yaw = args[2].to_float() + views[label]
        var direction = Vector3.BACK.rotated(Vector3.UP,deg_to_rad(yaw))
        if label == "gameplay_proxy":
            direction = (direction + Vector3.UP*0.2).normalized()
        camera.look_at_from_position(target + direction*distance,target)
        var pos = camera.position
        var view = {"name":label,"azimuth":yaw,"position":[pos.x,pos.y,pos.z],
            "target":[target.x,target.y,target.z],"vertical_fov":camera.fov,"images":[]}
        record.views.append(view)
        if plan:
            continue
        for mode in modes:
            if LIGHTS.has(mode):
                light.rotation_degrees = Vector3(LIGHTS[mode][0],LIGHTS[mode][1],0)
            var lit = LIGHTS.has(mode)
            for entry in originals:
                var mesh_node = entry[0]
                mesh_node.material_override = entry[1] if lit else (clay if mode == "clay" else null)
                for i in entry[2].size():
                    mesh_node.set_surface_override_material(i,entry[2][i][1 if mode == "unlit" else 0])
            await RenderingServer.frame_post_draw
            var image = root.get_texture().get_image()
            var file = label+"_"+mode+".png"
            if image == null or image.is_empty() or image.save_png(folder.path_join(file)) != OK:
                fail("Capture failed for "+file)
                return
            view.images.append({"file":file,"sha256":FileAccess.get_sha256(folder.path_join(file)),
                "width":image.get_width(),"height":image.get_height(),"frame":Engine.get_frames_drawn(),
                "utc":Time.get_datetime_string_from_system(true)})
    if FileAccess.get_sha256(source) != digest:
        fail("GLB changed during capture")
        return
    var manifest = folder.path_join("plan.json" if plan else "capture.json")
    var out = FileAccess.open(manifest+".tmp",FileAccess.WRITE)
    if not out or not out.store_string(JSON.stringify(record,"  ")):
        fail("Manifest write failed")
        return
    out.close()
    if DirAccess.rename_absolute(manifest+".tmp",manifest) != OK:
        fail("Manifest commit failed")
        return
    quit(0)
