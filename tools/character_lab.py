"""Offline registration and optional dedicated head reconstruction, outside the production asset.

python tools/character_lab.py STATIC.glb VIEWS.zip PROFILE.json NEW_DIRECTORY
Use --fit only for reviewed multi-view annotations. Use --generate-head only with an
installed Pixal3D multi-view backend. This does not graft an unreviewed head onto a body.
"""
import argparse
import json
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent


def tool(name):
    return runpy.run_path(str(HERE/(name+".py")))


def dump(path, data):
    with path.open("x", encoding="utf8") as stream:
        json.dump(data, stream, allow_nan=False, indent=2)


def head_plan(directory, manifest, seed, precision):
    benchmark = tool("benchmark_characters")
    front = manifest["views"]["front"]
    data = (directory/front["file"]).read_bytes()
    box = tool("reference_profile")["inspect_png"](data)
    # This estimates the visible height including any collar. It is not a skull measurement.
    height = round(manifest["total_height_m"] * abs(front["plane"][2]) * box["span"], 5)
    args = argparse.Namespace(source=directory.resolve(), output=directory.parent/"head-run",
                              seeds=[seed], variants=["pixal3d:"+precision], res=1536,
                              texture_size=2048, faces=100000, size_m=height)
    plan = benchmark["plan"](args)
    if plan["views"] != {k:v["sha256"] for k,v in manifest["views"].items()}:
        raise ValueError("Prepared head views changed")
    return benchmark, args, plan


def exclude_marks(profile, side):
    if side not in ("left","right") or not profile["views"].get(side,{}).get("landmarks"):
        raise ValueError("Holdout needs an annotated side view")
    views = profile["views"].copy()
    views[side] = dict(views[side], landmarks={})
    return dict(profile, views=views)


def scores(target, before, after):
    import numpy as np
    y = np.nonzero(target)[0]
    end = int(y.min()+.23*(y.max()-y.min()+1))
    def region(t, a, b):
        return dict(corrected=int(((a != t) & (b == t)).sum()),
                    regressed=int(((a == t) & (b != t)).sum()))
    return dict(full=region(target,before,after),
                upper=region(target[:end],before[:end],after[:end]))


def audit(model, fitted, source, cameras, fit):
    import hashlib
    import numpy as np
    c = tool("calibrate_views")
    def read(path, digest):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Mesh changed during trial")
        return c["mesh"](data)
    a, faces = read(model,cameras["mesh_sha256"])
    b, other = read(fitted,fit["sha256"])
    if a.shape != b.shape or not np.array_equal(faces,other):
        raise ValueError("Fit changed topology")
    images = c["references"]["pictures"](source)
    results = {}
    for key, view in cameras["views"].items():
        if hashlib.sha256(images[key]).hexdigest() != view["sha256"]:
            raise ValueError("Reference changed during trial")
        target, _ = c["foreground"](images[key])
        scale = np.array(view["grid"])/view["pixels"]
        def render(points):
            uv = c["project"](points,np.array(view["projection"]))
            return c["silhouette"](uv*scale,faces,target.shape)
        results[key] = scores(target,render(a),render(b))
    return results


def run(args):
    source = json.loads(args.profile.read_bytes())
    out = args.destination.resolve()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    manifest = tool("head_inputs")["prepare"](args.source, source, out/"head", source["identity"])
    suggested, added = tool("suggest_landmarks")["propose"](out/"head", source)
    dump(out/"review-profile.json",suggested)
    calibration = tool("calibrate_views")["run"](args.model,args.source,out/"cameras")
    # Machine proposals never feed geometry before review.
    if args.holdout:
        source = exclude_marks(source,args.holdout)
    marks = tool("triangulate_landmarks")["triangulate"](calibration,source)
    dump(out/"landmarks.json",marks)
    summary = dict(landmark_holdout=args.holdout, identity=source["identity"], mesh_sha256=marks["mesh_sha256"],
                   proposed_for_review=added, usable=marks["usable_count"],
                   camera_notes={k:v["flags"] for k,v in calibration["views"].items() if v["flags"]})
    if args.fit:
        if any(row["usable"] and row["flags"] for row in marks["landmarks"].values()):
            raise ValueError("Review flagged cameras before fitting")
        summary["fit"] = tool("fit_face")["run"](args.model,out/"landmarks.json",out/"fit")
        summary["pixel_changes"] = audit(args.model,out/"fit/fitted.glb",args.source,calibration,summary["fit"])
    if len(manifest["views"]) == 4:
        runner, job, plan = head_plan(out/"head",manifest,args.seed,args.precision)
        dump(out/"head-plan.json", plan)
        summary["head_status"] = "planned"
        if args.generate_head:
            summary["head_status"] = "verified" if runner["run"](job, plan)==0 else "failed"
    elif args.generate_head:
        raise ValueError("Head reconstruction needs all four views")
    dump(out/"summary.json",summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model","source","profile","destination"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--holdout",choices=("left","right"),help="Exclude this side’s landmarks from fitting only")
    parser.add_argument("--fit",action="store_true")
    parser.add_argument("--generate-head",action="store_true")
    parser.add_argument("--seed",type=int,default=41)
    parser.add_argument("--precision",choices=("int8","bf16"),default="int8")
    result = run(parser.parse_args())
    print(json.dumps(result,indent=2))
    sys.exit(int(result.get("head_status")=="failed"))
