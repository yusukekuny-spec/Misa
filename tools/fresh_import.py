"""Import a character into a brand-new Godot project and compare what arrives with what the file holds.

python3 tools/fresh_import.py CHARACTER.glb NEW_DIRECTORY --godot /path/to/godot

Nothing from another project or cache can help the file along: pictures must come from inside the GLB. The report lists
meshes, pictures, bones, clips and blend shapes, and every difference. It says nothing about how it looks.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

if __package__:
    from . import refine
    from .hairstyle import binds
else:
    import refine
    from hairstyle import binds

require = refine.require


def expected(blob):
    n = int.from_bytes(blob[12:16],"little")
    d = json.loads(blob[20:20+n])
    out = dict(meshes={},clips={},bones={})
    for x in d["nodes"]:
        if "mesh" in x:
            m = refine.Model(blob,x["name"])
            material = m.doc["materials"][m.prim["material"]]
            pbr = material.get("pbrMetallicRoughness",{})
            used = m.xyz[np.unique(m.faces)]   # points no triangle uses do not arrive, and are not missed
            out["meshes"][x["name"]] = dict(triangles=len(m.faces),shapes=len(m.prim.get("targets",[])),low=used.min(0).tolist(),high=used.max(0).tolist(),
                                            pictures=[k for k,v in (("albedo_texture",pbr.get("baseColorTexture")),("normal_texture",material.get("normalTexture"))) if v])
            if not out["bones"] and "skin" in x:
                names,bind = binds(m)
                out["bones"] = {a:b[:3,3].tolist() for a,b in zip(names,bind)}
    for a in d.get("animations",[]):
        out["clips"][a["name"]] = max(d["accessors"][s["input"]]["max"][0] for s in a["samplers"])
    for image in d.get("images",[]):
        require("bufferView" in image,"A picture lies outside the file")
    return out


def compare(want, got):
    out = []
    # Godot drops characters it does not allow in names.
    clean = lambda s: "".join(c if c not in '.:@/"%' else "_" for c in s)
    for name,w in want["meshes"].items():
        g = got["meshes"].get(clean(name))
        if not g:
            out.append(name+" did not arrive")
            continue
        if sum(s["triangles"] for s in g["surfaces"])!=w["triangles"]:
            out.append(name+": triangles differ")
        if len(g["shapes"])!=w["shapes"]:
            out.append(name+": blend shapes differ")
        # Godot's box also holds the blend shapes at full strength.
        more = np.concatenate((np.subtract(w["low"],g["low"]),np.subtract(g["high"],w["high"])))
        if more.min()<-.002 or more.max()>(.05 if w["shapes"] else .002):
            out.append(name+": size or place differs")
        if not g["skin"]:
            out.append(name+": lost its skeleton")
        for s in g["surfaces"]:
            if not s["material"]:
                out.append(name+": no material")
            if s["bad_normals"]:
                out.append(name+f": {s['bad_normals']} bad normals")
            for p in w["pictures"]:
                if min(s["textures"].get(p,[0]))<1:
                    out.append(name+": no "+p)
    for name in got["meshes"]:
        if name not in map(clean,want["meshes"]):
            out.append(name+" appeared from nowhere")
    if len(got["skeletons"])!=1:
        out.append(f"{len(got['skeletons'])} skeletons")
    else:
        bones = got["skeletons"][0]
        for name,p in want["bones"].items():
            if name not in bones:
                out.append(name+": bone missing")
            elif np.abs(np.subtract(bones[name],p)).max()>.002:
                out.append(name+": bone moved")
    for name,seconds in want["clips"].items():
        short = name[:-5] if name.endswith("-loop") else name       # the importer reads the ending and removes it
        g = got["clips"].get(name) or got["clips"].get(short)
        if not g:
            out.append(name+": clip missing")
        else:
            if abs(g["seconds"]-seconds)>.02:
                out.append(name+f": lasts {g['seconds']:.3f} s instead of {seconds:.3f} s")
            if name.endswith("-loop") and not g["loops"]:
                out.append(name+": does not loop")
    return out


def run(blob, out, godot, timeout=300):
    require(not out.exists(),"Use a new output folder")
    want = expected(blob)
    out.mkdir(mode=0o700)
    project = out/"project"
    project.mkdir()
    (project/"project.godot").write_text('config_version=5\n\n[application]\nconfig/name="fresh import"\n')
    (project/"character.glb").write_bytes(blob)
    shutil.copy(Path(__file__).with_name("inventory.gd"),project/"inventory.gd")
    def call(*args):
        r = subprocess.run([str(godot),"--headless","--path",str(project),*args],capture_output=True,text=True,timeout=timeout)
        return r.returncode,r.stdout+r.stderr
    code,log = call("--import")
    (out/"import.log").write_text(log)
    require(code==0 and (project/"character.glb.import").exists(),"The import failed, see import.log")
    code,said = call("--script","res://inventory.gd","--","res://character.glb",str((out/"inventory.json").resolve()))
    (out/"inventory.log").write_text(said)
    require(code==0 and "INVENTORY DONE" in said,"The imported scene does not load, see inventory.log")
    got = json.loads((out/"inventory.json").read_text())
    noise = [line for line in log.splitlines() if line.startswith(("ERROR","SCRIPT ERROR")) and "shader_cache" not in line]
    problems = compare(want,got)+["import said: "+line for line in noise[:10]]
    report = dict(source=hashlib.sha256(blob).hexdigest(),passed=not problems,problems=problems,
                  meshes={k:sum(s["triangles"] for s in v["surfaces"]) for k,v in got["meshes"].items()},clips=got["clips"],
                  bones=[len(s) for s in got["skeletons"]],visual_approval=False)
    (out/"report.json").write_text(json.dumps(report,indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("character",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--godot",type=Path,required=True)
    args = parser.parse_args()
    try:
        report = run(args.character.read_bytes(),args.output,args.godot)
        print(json.dumps(report,indent=2))
        raise SystemExit(not report["passed"])
    except (ValueError, KeyError, OSError, ImportError, subprocess.TimeoutExpired) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
