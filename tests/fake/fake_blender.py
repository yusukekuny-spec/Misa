#!/usr/bin/env python3
"""A fake Blender for Misa's tests: answers --version, and for `--background --factory-startup --python script --
job.json` does what misa_blender.py promises: a game GLB scaled to size_m with its base at 0, previews, a .blend and
the report. Behaviour from the FAKE_BLENDER environment variable (JSON): {"crash": true} exits without a report,
{"error": "text"} reports an error and writes no GLB, {"warn": "text"} adds a warning, {"version": "4.2.0"},
{"crash_after_export": true} exports, saves the interim report, then dies while "rendering" like a GPU driver crash."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import glb_tools

mode = json.loads(os.environ.get("FAKE_BLENDER") or "{}")
argv = sys.argv[1:]
if "--version" in argv:
    print(f"Blender {mode.get('version', '5.3.1')}\n\tbuild date: 2026-12-01")
    sys.exit(0)
if "--" not in argv or "--python" not in argv:
    print("fake blender: nothing to do")
    sys.exit(0)
job = json.load(open(argv[argv.index("--") + 1]))
if mode.get("crash"):
    print("Segmentation fault (core dumped)")
    sys.exit(139)
rep = {"ok": True, "errors": [], "warnings": [], "steps": ["import", "join", "clean", "decimate", "scale", "export"],
       "blender": mode.get("version", "5.3.1"), "render_device": "CPU"}
if mode.get("error"):
    rep["ok"] = False
    rep["errors"].append(mode["error"])
else:
    k = float(job["size_m"]) / 0.8          # fake ComfyUI's model is 0.5 x 0.8 x 0.3 m
    glb_tools.make_glb(job["output"], size=(0.5 * k, 0.8 * k, 0.3 * k), min_y=0.0)
    rep["triangles"] = 12
    rep["exported"] = True
    if mode.get("crash_after_export"):
        with open(job["report"], "w") as f:
            json.dump(rep, f)
        print("Segmentation fault (core dumped)")
        sys.exit(139)
    if job.get("previews_dir"):
        os.makedirs(job["previews_dir"], exist_ok=True)
        for v in job.get("views") or ("front", "right", "back", "three_quarter"):
            with open(os.path.join(job["previews_dir"], f"{job['name']}_{v}.png"), "wb") as f:
                f.write(glb_tools.png_bytes())
    if job.get("blend"):
        with open(job["blend"], "wb") as f:
            f.write(b"BLENDER-v500 fake")
if mode.get("warn"):
    rep["warnings"].append(mode["warn"])
rep["finished"] = True
with open(job["report"], "w") as f:
    json.dump(rep, f)
print("Blender quit")
sys.exit(0 if rep["ok"] else 1)
