#!/usr/bin/env python3
"""A fake Godot for Misa's tests: --version, --import (exit 0) and --script res://misa_check.gd (prints the
MISA_CHECK line from the project's asset.glb, read with Misa's own GLB rules: a cut file fails like Godot does).
FAKE_GODOT (JSON): {"error": "text"} prints an ERROR line, {"no_result": true} prints nothing, {"version": "4.8.stable"},
{"import_exit": N} / {"check_exit": N} end that step with exit code N and no ERROR line (a crash)."""
import json, os, struct, sys

mode = json.loads(os.environ.get("FAKE_GODOT") or "{}")
argv = sys.argv[1:]
if "--version" in argv:
    print(mode.get("version", "4.8.stable.official.a1b2c3d4e"))
    sys.exit(0)
proj = argv[argv.index("--path") + 1] if "--path" in argv else "."
if "--import" in argv:
    print("Godot Engine v4.8.stable.official - https://godotengine.org\nimport done")
    sys.exit(int(mode.get("import_exit", 0)))
if "--script" in argv:
    if mode.get("no_result"):
        sys.exit(0)
    if mode.get("error"):
        print("ERROR: " + mode["error"])
    data = open(os.path.join(proj, "asset.glb"), "rb").read()
    ok = len(data) >= 20 and struct.unpack("<I", data[8:12])[0] == len(data)
    if not ok:
        print("ERROR: Failed loading resource: res://asset.glb.")
        print('MISA_CHECK {"ok": false}')
        sys.exit(1)
    js = json.loads(data[20:20 + struct.unpack("<I", data[12:16])[0]])
    acc = js["accessors"][js["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
    size = [round(acc["max"][i] - acc["min"][i], 3) for i in range(3)]
    tex = ["albedo"] if js.get("images") else []
    rig = {}
    if js.get("skins"):
        have = {n.get("name") for n in js["nodes"]}
        rig = {"skeleton": {"bones": len(js["skins"][0]["joints"]), "skinned_meshes": 1, "missing": [b for b in ("Hips", "Head", "LeftHand") if b not in have],
                            "humanoid": os.path.isfile(os.path.join(proj, "asset.glb.import")),
                            "clips": {c: {"seconds": 1.0, "loops": True, "tracks": 15, "lost_tracks": 0} for c in ("idle", "run", "walk")}}}
    print("MISA_CHECK " + json.dumps({**rig, "ok": True, "godot": "4.8.stable", "meshes": 1, "surfaces": 1, "vertices": 24,
                                      "triangles": 12, "no_uv": 0, "no_material": 0, "textures": tex,
                                      "size_m": size, "min_y": round(acc["min"][1], 3)}))
    sys.exit(int(mode.get("check_exit", 0)))
