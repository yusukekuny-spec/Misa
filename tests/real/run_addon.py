"""Misa started by a real Godot the way an add-on does it (docs/ADDON.md), with the real ComfyUI, Blender and Godot. No
weights are needed: the part of the 3D graph that makes the shape is replaced by a dense test mesh, everything after it
is Misa's own (as in run_postprocess.py). Checks a whole run, --cancel while ComfyUI and Blender work, and a hard kill.
Usage: run_addon.py <misa.py> <Misa folder with engine, Blender and Godot> <scratch dir>"""
import glob, json, os, shutil, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "fake"))
import _load as L
import glb_tools as G

PATCH = '''
_full_graph = build_graph3d


def build_graph3d(models, p3, image, seed, prefix="misa-3d/asset", views=None):
    g = {k: v for k, v in _full_graph(models, p3, image, seed, prefix=prefix, views=views).items() if int(k) >= 30 and int(k) <= 40}
    g["21"] = {"class_type": "MisaTestMesh", "inputs": {"segments": 200}}
    g["34"] = {"class_type": "EmptyImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1, "color": 0xB07040}}
    g["37"]["inputs"] = {k: v for k, v in g["37"]["inputs"].items() if k not in ("metallic", "roughness")}
    return g


'''
misa, eng, scratch = (os.path.abspath(p) for p in sys.argv[1:4])
shutil.rmtree(scratch, ignore_errors=True)
root, proj = os.path.join(scratch, "Misa folder"), os.path.join(scratch, "game")
os.makedirs(os.path.join(root, "config"))
os.makedirs(proj)
open(os.path.join(proj, "project.godot"), "w").close()
with open(misa, encoding="utf-8") as f:
    text = f.read()
end = 'if __name__ == "__main__":\n    run()'
assert text.count(end) == 1
with open(os.path.join(root, "misa.py"), "w", encoding="utf-8") as f:
    f.write(text.replace(end, PATCH + end))
shutil.copy2(os.path.join(os.path.dirname(misa), "misa.sh"), root)
os.symlink(os.path.join(eng, "bin"), os.path.join(root, "bin"))
L.write_3d_set(os.path.join(root, "models"))
blender = glob.glob(os.path.join(eng, "bin", "blender", "*", "blender"))[0]
godot = [p for p in glob.glob(os.path.join(eng, "bin", "godot", "*", "Godot_v*")) if os.access(p, os.X_OK)][0]
with open(os.path.join(root, "config", "settings.json"), "w") as f:
    json.dump({"port": 8317, "blender": blender, "godot": godot, "faces_3d": 6000, "texture_size_3d": "1024", "res3d": "512",
               "remove_bg_3d": False, "auto_update": "off", "misa_update": "off", "custom_nodes": True}, f)
pic = os.path.join(scratch, "test picture.png")
with open(pic, "wb") as f:
    f.write(G.png_bytes(64, 64))
node = os.path.join(eng, "bin", "ComfyUI", "custom_nodes", "misa_test_mesh.py")
shutil.copy2(os.path.join(HERE, "misa_test_mesh.py"), node)


def left_over():
    """Programs of this run that are still there."""
    out = []
    for p in glob.glob("/proc/[0-9]*/cmdline"):
        try:
            with open(p, "rb") as f:
                args = f.read().decode("utf-8", "replace").split("\0")
        except OSError:
            continue
        if any(a.startswith(root) for a in args):
            out.append(" ".join(args)[:160])
    return out


def client(*how):
    t0 = time.time()
    r = subprocess.run([godot, "--headless", "--script", os.path.join(HERE, "addon_client.gd"), "--",
                        os.path.join(root, "misa.sh"), pic, proj] + list(how), capture_output=True, text=True, timeout=1200)
    print(f"\n===== {' '.join(how) or 'whole run'} ({time.time() - t0:.0f} s)\n" + r.stdout[-6000:] + r.stderr[-1500:], flush=True)
    line = [x for x in r.stdout.splitlines() if x.startswith("CLIENT ")][-1]
    end_ = time.time() + 40
    while left_over() and time.time() < end_:
        time.sleep(0.2)
    return json.loads(line[7:])


bad = []


def check(what, good):
    print(("ok   " if good else "BAD  ") + what, flush=True)
    if not good:
        bad.append(what)


try:
    for stage in ("generate", "clean_up"):
        c = client("cancel", stage)
        check(f"cancel at {stage}: result line, exit 143", c["result"].get("status") == "cancelled" and c["exit"] == 143)
        check(f"cancel at {stage}: nothing left running {left_over()}", not left_over())
    c = client("kill", "generate")
    check("hard kill, then --cancel: nothing left running", not c["result"] and not left_over())
    made = os.listdir(os.path.join(root, "assets"))
    check(f"only the model cancelled in Blender is kept {made}", made == ["addon_001"])
    c = client()
    r = c["result"]
    check("whole run: ok, exit 0, same pid, only JSON lines",
          r.get("ok") is True and c["exit"] == 0 and c["same_pid"] and not c["bad_lines"])
    check(f"never silent for long ({c['longest_silence_s']:.1f} s)", c["longest_silence_s"] < 8)
    check("the model is in the project", os.path.isfile((r.get("godot") or {}).get("file") or ""))
    check("nothing left running", not left_over())
finally:
    os.remove(node)
print("ADDON CHECK " + ("FAIL: " + "; ".join(bad) if bad else "PASS"))
sys.exit(1 if bad else 0)
