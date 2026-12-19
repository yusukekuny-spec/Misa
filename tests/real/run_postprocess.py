"""Run Misa's real post-process chain (nodes 30-40 of build_graph3d, exact parameters) in the REAL ComfyUI on the
CPU, then Misa's finish_asset with the REAL Blender and Godot. Usage: BLENDER=... GODOT=... run_postprocess.py <misa.py> <Misa folder with engine> <scratch dir>"""
import json, os, shutil, subprocess, sys, time, urllib.request
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ["MISA_TARGET"] = sys.argv[1]
import _load as L
A = L.load_misa()
eng, scratch = sys.argv[2], sys.argv[3]
shutil.rmtree(scratch, ignore_errors=True)
A.PATHS.reset(scratch); A.ensure_dirs(); A.RT.noninteractive = True
L.write_3d_set(A.PATHS.models)
models, _ = A.models_3d(A.Settings())
res = int(os.environ.get("RES", "512")); tex = int(os.environ.get("TEX", "1024"))
p3 = {"res": res, "texture": True, "texture_size": tex, "faces": 6000, "bake": True, "remove_bg": True,
      "remesh": 768 if res >= 1024 else 512, "notes": []}
g = A.build_graph3d(models, p3, "x.png", 1, prefix="misa-3d/tail_001")
keep = {k: v for k, v in g.items() if int(k) >= 30}
keep["21"] = {"class_type": "MisaTestMesh", "inputs": {"segments": 200}}
keep["34"] = {"class_type": "EmptyImage", "inputs": {"width": tex, "height": tex, "batch_size": 1, "color": 0xB07040}}
keep["37"]["inputs"] = {k: v for k, v in keep["37"]["inputs"].items() if k not in ("metallic", "roughness")}
print("nodes:", sorted((k, v["class_type"]) for k, v in keep.items()))
cn = os.path.join(eng, "bin", "ComfyUI", "custom_nodes", "misa_test_mesh.py")
shutil.copy2(os.path.join(os.path.dirname(os.path.abspath(__file__)), "misa_test_mesh.py"), cn)
port = 8311
out_dir = A.PATHS.outputs
log = open(os.path.join(scratch, "comfy.log"), "w")
proc = subprocess.Popen([os.path.join(eng, "bin", "venv", "bin", "python3"), os.path.join(eng, "bin", "ComfyUI", "main.py"),
                         "--cpu", "--port", str(port), "--disable-auto-launch", "--output-directory", out_dir], stdout=log, stderr=subprocess.STDOUT)
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
try:
    for _ in range(240):
        try:
            op.open(f"http://127.0.0.1:{port}/system_stats", timeout=1); break
        except OSError:
            time.sleep(0.5)
    t0 = time.time()
    try:
        r = json.load(op.open(urllib.request.Request(f"http://127.0.0.1:{port}/prompt", data=json.dumps({"prompt": keep}).encode(),
                                                     headers={"Content-Type": "application/json"}), timeout=30))
    except urllib.error.HTTPError as e:
        print("REFUSED", e.read().decode()[:2000]); sys.exit(1)
    pid = r["prompt_id"]
    while True:
        h = json.load(op.open(f"http://127.0.0.1:{port}/history/{pid}", timeout=10))
        if pid in h and (h[pid].get("status") or {}).get("completed") is not None and (h[pid]["outputs"] or h[pid]["status"].get("status_str") == "error"):
            break
        if time.time() - t0 > 3000:
            print("TIMEOUT"); sys.exit(1)
        time.sleep(2)
    entry = h[pid]
    print("status", entry["status"]["status_str"], f"{time.time() - t0:.0f} s")
    if entry["status"]["status_str"] != "success":
        print(json.dumps(entry["status"]["messages"])[-3000:]); sys.exit(1)
    files = A.saved_files(entry, "3d")
    print("files", files)
finally:
    proc.terminate(); proc.wait(); os.remove(cn)
gi = A.glb_info(files[0])
print("raw glb:", json.dumps({k: gi.get(k) for k in ("ok", "problems", "triangles", "vertices", "size_m", "min_y", "textured", "images", "has_uv", "normal_map", "occlusion_map")}))
aid = "tail_001"
adir = os.path.join(A.PATHS.assets, aid)
for sub in ("raw", "work", "previews", "exports", "reference"):
    os.makedirs(os.path.join(adir, sub), exist_ok=True)
shutil.copy2(files[0], os.path.join(adir, "raw", aid + "_raw.glb"))
A.save_json(os.path.join(adir, "spec.json"), {"id": aid, "size_m": 1.2, "triangle_budget": 6000, "generate": {"texture_size": tex}})
s = A.Settings(); s["blender"], s["godot"] = os.environ["BLENDER"], os.environ["GODOT"]
qa = A.finish_asset(s, {"gpus": []}, aid)
print(json.dumps({k: qa.get(k) for k in ("verdict", "fails", "warnings")}, indent=1))
print("blender:", json.dumps({k: (qa.get("blender") or {}).get(k) for k in ("errors", "warnings", "render_device", "triangles")}))
print("godot:", json.dumps(qa.get("godot")))
