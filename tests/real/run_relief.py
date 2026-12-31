"""Does the relief survive the clean-up the right way up? Runs Misa's finish_asset with the REAL Blender on a raw model
and compares the directions its normal map gives with those of the raw model read with its own tangents.
Usage: BLENDER=... GODOT=... python3 tests/real/run_relief.py <misa.py> <scratch dir> <raw .glb>  (needs numpy, scipy, Pillow)
Must end with RELIEF CHECK PASS. Under a minute."""
import os, shutil, sys
from pathlib import Path
here = Path(__file__).resolve().parent
sys.path[:0] = [str(here.parent), str(here.parent.parent)]
os.environ["MISA_TARGET"] = sys.argv[1]
import numpy as np
from scipy.spatial import cKDTree
import _load as L
from tools import face_paint, normal_rebuild as nr, refine
A = L.load_misa()
A.PATHS.reset(os.path.abspath(sys.argv[2]))
A.ensure_dirs()
A.RT.noninteractive = True
s = A.Settings()
s["blender"], s["godot"], s["previews_3d"] = os.environ["BLENDER"], os.environ["GODOT"], False
adir = Path(A.PATHS.assets)/"relief_001"
shutil.rmtree(adir, ignore_errors=True)
for sub in ("raw", "work", "previews", "exports"):
    (adir/sub).mkdir(parents=True)
shutil.copy2(sys.argv[3], adir/"raw"/"relief_001_raw.glb")
A.save_json(str(adir/"spec.json"), {"id": "relief_001", "kind": "character", "size_m": 1.8, "size_axis": "height", "triangle_budget": 200000})
qa = A.finish_asset(s, {"gpus": []}, "relief_001", quiet=True)
raw = refine.Model((adir/"raw"/"relief_001_raw.glb").read_bytes())
new = refine.Model((adir/"exports"/"relief_001.glb").read_bytes())
face_paint.place(raw, new, float(np.ptp(new.xyz[:, 1])))
spot, flat, world = nr.surface_normals(raw, 1024)
# Read the export as an engine does: no tangents in the file, so standard ones.
n, uv = (new.read(new.attrs[k], t).astype(float) for k, t in (("NORMAL", "VEC3"), ("TEXCOORD_0", "VEC2")))
new.attrs["TANGENT"] = new.append_array(nr.tangents(new.xyz.astype(float), nr.unit(n), uv, new.faces).astype("<f4"), "VEC4", 5126)
at, flat2, got = nr.surface_normals(new, 1024)
pick = np.random.default_rng(0).choice(len(at), min(60000, len(at)), False)
away, link = cKDTree(spot).query(at[pick])
ok = (away < .003) & ((flat[link]*flat2[pick]).sum(1) > .9)
bump = (world[link]-flat[link])[ok]                     # what the map adds to the smooth surface
bump2 = (got[pick]-flat2[pick])[ok]
strong = np.linalg.norm(bump, axis=1) > .15
same = float(((bump*bump2).sum(1)/np.linalg.norm(bump, axis=1).clip(1e-9)/np.linalg.norm(bump2, axis=1).clip(1e-9))[strong].mean())
turned = (qa.get("blender") or {}).get("relief_turned")
print(f"turned {turned}, {ok.sum()} spots, {strong.sum()} with relief, relief agreement {same:.3f} (1 = same, -1 = reversed)")
good = qa["verdict"] == "pass" and same > .8
print("RELIEF CHECK " + ("PASS" if good else "FAIL"), qa["fails"], qa["warnings"])
sys.exit(not good)
