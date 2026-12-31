"""What a character file was made from, in one record: pictures, settings, every later step, and whether it still fits.

python3 tools/lineage.py ASSET_DIRECTORY NEW_JSON [STEP_DIRECTORY ...]

Reads the reports Misa and the tools already write (spec.json, qa.json, rig.json, report.json) and changes none of them.
STEP_DIRECTORY is the output folder of --face-paint, --live-eyes, --compose, --hairstyle, --hair-sway, --hair-locks or --lod.
What a report does not say stays null or "missing". Paths are not written, only file names, so the record can be passed on.
"""
import argparse
import hashlib
import json
from pathlib import Path

SCHEMA = 1


def digest(path):
    h = hashlib.sha256()
    with open(path,"rb") as f:
        while chunk := f.read(1<<20):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    """A report, or {} if there is none. A damaged one is an error, not an absent one."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(data,dict):
        raise ValueError(f"{Path(path).name} is not a report")
    return data


def key(**parts):
    """One name for a complete set of dependencies. None as soon as one of them is unknown."""
    def known(v):
        return v is not None and (not isinstance(v,(dict,list,tuple)) or all(map(known,v.values() if isinstance(v,dict) else v)))
    if not known(parts):
        return None
    return hashlib.sha256(json.dumps(parts,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def artifact(role, path, recorded):
    """state: same, changed, missing, or unrecorded when no report says what it should be."""
    now = digest(path) if path.is_file() else None
    state = "missing" if now is None else "unrecorded" if recorded is None else "same" if now==recorded else "changed"
    return dict(role=role,file=path.name,sha256=now,recorded=recorded,state=state)


def job(asset):
    """The engine's part of the record."""
    asset = Path(asset)
    spec,qa,rig = (read(asset/n) for n in ("spec.json","qa.json","rig.json"))
    if not spec.get("id"):
        raise ValueError("No Misa asset in this folder (spec.json)")
    name,made = spec["id"],spec.get("generate") or {}
    views,hashes = spec.get("views") or {},spec.get("view_sha256") or {}
    inputs = [artifact(k,asset/"reference"/Path(v).name,hashes.get(k)) for k,v in views.items()]
    files = [artifact("raw",asset/"raw"/f"{name}_raw.glb",spec.get("raw_sha256")),
             artifact("master",asset/"raw"/f"{name}_master.glb",spec.get("master_sha256")),
             artifact("static",asset/"exports"/f"{name}.glb",rig.get("source_sha256")),
             artifact("rigged",asset/"exports"/f"{name}_rigged.glb",rig.get("export_sha256"))]
    chosen = spec.get("engine_chosen_by")
    requested = dict(engine=("auto" if chosen=="auto" else spec.get("engine")) if chosen else None,seed=spec.get("seed"),size_m=spec.get("size_m"),
                     triangle_budget=spec.get("triangle_budget"))
    effective = {k:made.get(k) for k in ("engine","precision","weights","res","texture_size","faces","upscaled_with")}
    fails = [r["fails"] for r in (qa,rig) if isinstance(r.get("fails"),list)]
    return dict(job_id=name,misa=spec.get("misa"),comfyui=spec.get("comfyui"),identity=spec.get("identity"),inputs=inputs,requested=requested,
                effective=effective,frame=dict(units="m",up="+Y",space="glTF mesh bind"),artifacts=files,
                depends=key(inputs={r["role"]:r["recorded"] for r in inputs} or None,requested=requested,weights=made.get("weights"),
                            misa=spec.get("misa"),comfyui=spec.get("comfyui")),
                evidence=dict(technical="missing" if not fails else "failed" if any(fails) else "passed",visual="unreviewed",independent="missing"))


FROM = ("original","source","source_sha256","recipient")
TO = ("candidate","candidate_sha256")


def step(folder):
    """One tool's output folder."""
    folder = Path(folder)
    report = read(folder/"report.json")
    if not report:
        raise ValueError(f"No report.json in {folder.name}")
    first = lambda names:next((report[n] for n in names if isinstance(report.get(n),str)),None)
    source,made = first(FROM),first(TO)
    glbs = sorted(folder.glob("*.glb"))
    files = [artifact("candidate" if len(glbs)==1 else "candidate "+p.stem,p,made if len(glbs)==1 else None) for p in glbs]
    code = report.get("code") if isinstance(report.get("code"),dict) else None
    here = Path(__file__).parent
    changed = None if code is None else sorted(n for n,h in code.items() if isinstance(h,str) and (not (here/Path(n).name).is_file() or digest(here/Path(n).name)!=h))
    return dict(attempt_id=folder.name,parent=source,inputs=report.get("inputs") if isinstance(report.get("inputs"),dict) else None,
                layers=report.get("layers"),donor=report.get("donor"),candidate=made,artifacts=files,tools_changed_since=changed,
                evidence=dict(technical="missing",visual="approved" if report.get("visual_approval") is True else "unreviewed",independent="missing"))


def record(asset, folders=()):
    top = job(asset)
    steps = [step(f) for f in folders]
    good = {a["sha256"] for a in top["artifacts"] if a["state"] in ("same","unrecorded") and a["sha256"]}
    todo,problems = list(steps),[f"{a['file']}: {a['state']}" for a in top["inputs"]+top["artifacts"] if a["state"] in ("missing","changed")]
    # A step fits if its parent is a file of this asset, or of a step that fits. The order of the folders does not matter.
    while True:
        fits = [s for s in todo if s["parent"] in good and all(a["state"]!="changed" for a in s["artifacts"])]
        if not fits:
            break
        for s in fits:
            s["fits"] = True
            todo.remove(s)
            good |= {a["sha256"] for a in s["artifacts"]}
    for s in todo:
        s["fits"] = None if s["parent"] is None else False
        changed = [a["file"] for a in s["artifacts"] if a["state"]=="changed"]
        problems.append(f"{s['attempt_id']}: "+("the report does not say what it was made from" if s["parent"] is None else
                        f"{', '.join(changed)} changed after it was made" if changed else "made from another file. Make it again"))
    return dict(schema=SCHEMA,**top,steps=steps,problems=problems,release=dict(approved=False,previous=None))


def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("asset",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("steps",type=Path,nargs="*")
    args = p.parse_args()
    try:
        out = record(args.asset,args.steps)
        with args.output.open("x",encoding="utf-8") as f:
            json.dump(out,f,indent=2,allow_nan=False)
    except (ValueError,OSError,KeyError,TypeError,AttributeError) as exc:
        raise SystemExit("Lineage stopped: "+str(exc))
    print("\n".join(out["problems"]) or "Everything fits together")
    raise SystemExit(bool(out["problems"]))


if __name__=="__main__":
    main()
