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


def run(args):
    source = json.loads(args.profile.read_bytes())
    out = args.destination.resolve()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    manifest = tool("head_inputs")["prepare"](args.source, source, out/"head", source["identity"])
    suggested, added = tool("suggest_landmarks")["propose"](out/"head", source)
    dump(out/"review-profile.json",suggested)
    calibration = tool("calibrate_views")["run"](args.model,args.source,out/"cameras")
    # Machine proposals never feed geometry before review.
    marks = tool("triangulate_landmarks")["triangulate"](calibration,source)
    dump(out/"landmarks.json",marks)
    summary = dict(identity=source["identity"], mesh_sha256=marks["mesh_sha256"],
                   proposed_for_review=added, usable=marks["usable_count"],
                   camera_notes={k:v["flags"] for k,v in calibration["views"].items() if v["flags"]})
    if args.fit:
        if any(row["usable"] and row["flags"] for row in marks["landmarks"].values()):
            raise ValueError("Review flagged cameras before fitting")
        summary["fit"] = tool("fit_face")["run"](args.model,out/"landmarks.json",out/"fit")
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
    parser.add_argument("--fit",action="store_true")
    parser.add_argument("--generate-head",action="store_true")
    parser.add_argument("--seed",type=int,default=41)
    parser.add_argument("--precision",choices=("int8","bf16"),default="int8")
    result = run(parser.parse_args())
    print(json.dumps(result,indent=2))
    sys.exit(int(result.get("head_status")=="failed"))
