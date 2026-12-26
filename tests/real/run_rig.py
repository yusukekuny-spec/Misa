"""Rig test figures with the REAL Blender and Godot, through Misa's own rig_asset, and measure the joints against the
known ones. Usage: BLENDER=... GODOT=... python3 tests/real/run_rig.py <misa.py> <scratch dir> [pose or .glb ...]
Poses: t a down sword close robe (default: all; one to three minutes each on 4 cores). A .glb is rigged the same way, unmeasured.
Must end with RIG CHECK PASS."""
import json, math, os, shutil, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, ".."))
os.environ["MISA_TARGET"] = sys.argv[1]
import _load as L
A = L.load_misa()
scratch = os.path.abspath(sys.argv[2])
A.PATHS.reset(scratch)
A.ensure_dirs()
A.RT.noninteractive = True
s = A.Settings()
s["blender"], s["godot"] = os.environ["BLENDER"], os.environ["GODOT"]
bad = 0
for what in sys.argv[3:] or ["t", "a", "down", "sword", "close", "robe"]:
    own = what.endswith(".glb")
    aid = A.asset_slug("rig_" + (os.path.splitext(os.path.basename(what))[0] if own else what)) + "_001"
    adir = os.path.join(A.PATHS.assets, aid)
    shutil.rmtree(adir, ignore_errors=True)
    for sub in ("raw", "work", "previews", "exports"):
        os.makedirs(os.path.join(adir, sub))
    raw = os.path.join(adir, "raw", aid + "_raw.glb")
    truth = {}
    if own:
        shutil.copy2(what, raw)
    else:
        subprocess.run([s["blender"], "--background", "--factory-startup", "--python", os.path.join(here, "rig_figure.py"), "--", raw, what],
                       check=True, stdout=subprocess.DEVNULL, env=A.tool_env())
        truth = json.load(open(raw + ".json"))
    A.save_json(os.path.join(adir, "spec.json"), {"id": aid, "kind": "character", "size_m": 1.8, "size_axis": "height",
                                                  "triangle_budget": 60000, "floater_ratio": 0.0005})
    A.finish_asset(s, {"gpus": []}, aid, quiet=True)
    rig = A.rig_asset(s, {"gpus": []}, aid) or {"verdict": "not started", "fails": ["not started"]}
    rep = rig.get("blender") or {}
    h = (rep.get("body") or {}).get("height_m") or 1.8
    k = h / max(1e-6, A.glb_info(raw)["size_m"][1])

    def hips(js):                                       # compare from between the legs: Misa puts that on the origin
        return [(js["LeftUpperLeg"][i] + js["RightUpperLeg"][i]) / 2 for i in (0, 1)] + [0.0]
    got = rep.get("joints") or {}
    off = {j: round(100 * math.dist([a - b for a, b in zip(got[j], hips(got))], [k * (a - b) for a, b in zip(p, hips(truth))]), 1)
           for j, p in truth.items() if j in got}
    print("   joints off (cm):", json.dumps(off))
    print("   ", json.dumps({x: rep.get(x) for x in ("steps", "quads", "quad_tries", "stretch", "maps", "split", "fingers")}))
    print("   godot:", json.dumps({x: (rig.get("godot") or {}).get(x) for x in ("textures", "skeleton", "errors")}))
    clean = ((A.load_json(os.path.join(adir, "qa.json"), {}).get("blender") or {}).get("clean") or {})
    problems = list(rig["fails"]) + [f"{j} is {v} cm off" for j, v in off.items() if v > 9 and not (what == "robe" and ("Leg" in j or "Foot" in j))]
    seen = ((rig.get("godot") or {}).get("skeleton") or {}).get("bones")
    if seen != len(rep.get("bones") or []):
        problems.append(f"Godot sees {seen} bones, not {len(rep.get('bones') or [])}")
    if truth and (clean.get("parts"), clean.get("floaters_removed")) != (1, 0):
        problems.append(f"the clean-up saw UV patches as loose parts: {clean}")
    if what == "close" and sorted(rep.get("split") or {}) != ["Left", "Right"]:
        problems.append("the arms were not cut free")
    if truth and not rep.get("quads"):
        problems.append("no quad mesh")
    if truth and sorted((rig.get("godot") or {}).get("textures") or []) != ["albedo", "ao", "normal", "orm"]:
        problems.append("maps were lost")
    if truth and max(v["stretched_edges"] for v in (rep.get("stretch") or {"-": {"stretched_edges": 1}}).values()) > 0.005:
        problems.append("the skin tears when it moves")
    print("   ", what, "OK" if not problems else "PROBLEM: " + "; ".join(problems))
    bad += bool(problems)
print("RIG CHECK " + ("PASS" if not bad else f"FAIL ({bad})"))
sys.exit(1 if bad else 0)
