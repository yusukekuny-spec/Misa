"""Create private, non-destructive review material for a finished Misa character."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image

if __package__:
    from . import calibrate_views as cal, refine, suggest_landmarks, hair_regions
else:
    import calibrate_views as cal
    import refine
    import suggest_landmarks
    import hair_regions


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def front(model, image, dest):
    data = image.read_bytes()
    mask, size = cal.foreground(data)
    row, _ = cal.fit(model.xyz.astype(float), model.faces, mask, "front", size)
    row["sha256"] = hashlib.sha256(data).hexdigest()
    camera = dest/"camera.json"
    camera.write_text(json.dumps(dict(mesh_sha256=model.digest, views=dict(front=row))))
    y,x = np.nonzero(mask)
    w,h = size
    top = int(y.min()*h/len(mask))
    cx = (x.min()+x.max())*w/(2*mask.shape[1])
    guesses = []
    with Image.open(image) as im:
        for scale in (.20,.22):
            side = int(scale*np.ptp(y)*h/len(mask))
            l = int(cx-side/2)
            pair = suggest_landmarks.pupil_pair(im.crop((l,top,l+side,top+side)))
            if not pair:
                return dict(status="manual landmarks needed", flags=row["flags"])
            guesses.append(np.array([pair[k] for k in ("Right pupil","Left pupil")])*side+[l,top])
    if np.max(np.abs(guesses[0]-guesses[1]))>max(3,w*.005):
        return dict(status="inconsistent pupil estimates")
    a,b = np.mean(guesses,axis=0)
    dx = b[0]-a[0]
    if dx<12:
        return dict(status="insufficient pupil separation")
    middle = (a+b)/2
    marks = {"Right pupil":a,"Left pupil":b,"nose region":middle+[0,.60*dx],
             "lip region":middle+[0,.92*dx]}
    path = dest/"marks.json"
    path.write_text(json.dumps({k:np.rint(v).astype(int).tolist() for k,v in marks.items()}))
    args = SimpleNamespace(camera=camera,reference=image,marks=path,output=dest,
                           view="front",radius=int(np.clip(round(dx/6),5,20)),
                           search=int(np.clip(round(dx*.25),4,16)))
    return dict(refine.face_review(model,args),status="estimated input-view patches, review only")


def hair(model, dest, split):
    try:
        plan,found = hair_regions.propose(model,hair_regions.from_review(dest))
        hair_regions.picture(model,plan,dest/"selection.png")
    except (KeyError,ValueError,IndexError,ImportError) as exc:
        return dict(by_colour(model,dest,split),regions_refused=str(exc)[:200])
    return finish(model,dest,split,plan,dict(found,status="proposal by colour, connection and place",
                                             triangles=len(plan["parts"]["Hair"]),kinds=found["triangles"]))


def finish(model, dest, split, plan, report):
    (dest/"proposal.json").write_text(json.dumps(plan))
    if split:
        report["split"] = refine.separate(model,plan)
        candidate = dest/"hair-preview.glb"
        candidate.write_bytes(model.encode())
        report["candidate_sha256"] = digest(candidate)
    return report


def by_colour(model, dest, split):
    pixels,uv = refine.texture(model)
    p = model.xyz
    h = float(np.ptp(p[:,1]))
    lo,hi = p.min(0),p.max(0)
    center = (lo[0]+hi[0])/2
    top = (p[:,1]>hi[1]-.056*h)&(np.abs(p[:,0]-center)<.09*h)
    colours = ((uv[top]%1)*[pixels.shape[1],pixels.shape[0]]).astype(int)
    rgb = pixels[colours[:,1],colours[:,0],:3]
    if len(rgb)<24:
        return dict(status="select hair manually")
    palette = [bytes(c).hex() for c in np.percentile(rgb,[5,25,50,80,97],axis=0).astype(np.uint8)]
    box = [center-.115*h,hi[1]-.42*h,float(lo[2]),center+.115*h,float(hi[1]),float(hi[2])]
    ids = refine.hair_proposal(model,palette,36,box)
    ids = refine.clean_selection(model,ids,box,40)
    if not ids or len(ids)>.55*len(model.faces):
        return dict(status="unreliable selection",triangles=len(ids))
    plan = dict(source_sha256=model.digest,parts={"Hair":ids})
    refine.preview_selection(model,ids,dest/"selection.png")
    return finish(model,dest,split,plan,dict(status="colour proposal only",triangles=len(ids),colours=palette))


def run(folder,dest,split=False):
    dest.mkdir(mode=0o700)
    spec = json.loads((folder/"spec.json").read_text())
    aid = spec["id"]
    if Path(aid).name!=aid or not aid:
        raise ValueError("Invalid character name")
    report = dict(asset=aid,seed=spec["seed"],automatic_approval=False)
    static = folder/"exports"/(aid+".glb")
    rigged = folder/"exports"/(aid+"_rigged.glb")
    ref = folder/"reference"/Path(spec["views"]["front"]).name
    for stage in ("face","hair"):
        try:
            use_rig = stage=="hair" and rigged.exists()
            qa = json.loads((folder/("rig.json" if use_rig else "qa.json")).read_text())
            model = refine.Model((rigged if use_rig else static).read_bytes())
            if use_rig and qa.get("source_sha256")!=digest(static):
                raise ValueError("Rig belongs to another static export")
            if (qa["export_sha256"]!=model.digest or qa["asset"]!=aid or qa.get("fails")
                    or qa.get("verdict") not in ("pass","pass with notes")):
                raise ValueError("Unverified export")
            if stage=="face":
                known = spec.get("view_sha256")
                if known and digest(ref)!=known["front"]:
                    raise ValueError("Front input changed")
                result = front(model,ref,dest)
                if not known:  # made before Alpha 4, which began to record them
                    result["unrecorded_inputs"] = True
            else:
                result = hair(model,dest,split)
            report[stage] = dict(result,source_sha256=model.digest)
        except (KeyError,TypeError,ValueError,OSError,IndexError,RuntimeError) as exc:
            report[stage] = dict(status="blocked",reason=str(exc)[:200])
    (dest/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--split",action="store_true")
    opts = parser.parse_args()
    run(opts.asset,opts.output,opts.split)
