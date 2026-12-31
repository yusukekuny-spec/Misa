"""Which pictures may judge a character, and which already shaped it? Offline, read-only.

python3 tools/evidence.py ASSET [--view oblique_left=PICTURE.png ...] [--out REPORT.json]

A model checked against the pictures it was made from can only show consistency. This lists every picture that
reached reconstruction, painting or fitting, compares extra pictures with them (same pixels, mirrored, cropped,
scaled or recoloured copies count as reused) and says for each view whether independent evidence exists or is missing.
Being different is necessary, not sufficient: only the owner knows whether a picture was drawn or generated from the
same source, so unused pictures are reported as `unused`, never as proven independent.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

VIEWS = ("front","oblique_left","oblique_right","profile_left","profile_right","back")
SIDE = {"left":"profile_left","right":"profile_right","front":"front","back":"back"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def figure(path, tall=160):
    """Grey foreground crop, `tall` pixels high, and its mask."""
    with Image.open(path) as im:
        rgba = im.convert("RGBA")
    a = np.asarray(rgba).astype(float)
    solid = a[:,:,3]>127
    if solid.mean()>.98:
        edge = np.concatenate((a[0],a[-1],a[:,0],a[:,-1]))[:,:3]
        solid = np.abs(a[:,:,:3]-np.median(edge,axis=0)).sum(2)>45
    if solid.sum()<100:
        raise ValueError(f"No figure found in {Path(path).name}")
    y,x = np.nonzero(solid)
    box = (int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1)
    grey = np.where(solid,a[:,:,:3]@[.299,.587,.114],128)[box[1]:box[3],box[0]:box[2]]
    size = (max(8,round(grey.shape[1]*tall/grey.shape[0])),tall)
    return np.asarray(Image.fromarray(grey.astype(np.uint8)).resize(size,Image.Resampling.BOX)).astype(float)


def best_match(piece, whole):
    """Highest normalized correlation of `piece` anywhere inside `whole`."""
    from scipy.signal import fftconvolve
    if piece.shape[0]>whole.shape[0] or piece.shape[1]>whole.shape[1]:
        return 0.
    p = piece-piece.mean()
    norm = np.sqrt((p**2).sum())
    if norm<1e-6:
        return 0.
    ones = np.ones_like(p)
    dot = fftconvolve(whole,p[::-1,::-1],"valid")
    total = fftconvolve(whole,ones,"valid")
    power = fftconvolve(whole**2,ones,"valid")-total**2/p.size
    return float((dot/(norm*np.sqrt(np.maximum(power,p.size*4.)))).max())


def reused(extra, used, limit=.965):
    """(similarity, how) of an extra picture against one that was used. Whole figure, mirror image, or a crop of it."""
    best = (0.,"different")
    for flip,name in ((False,""),(True,"mirrored ")):
        a = figure(extra)
        a = a[:,::-1] if flip else a
        b = figure(used)
        pad = np.pad(b,6,mode="edge")
        same = best_match(np.asarray(Image.fromarray(a.astype(np.uint8)).resize(b.shape[::-1])).astype(float),pad)
        best = max(best,(same if abs(a.shape[1]/b.shape[1]-1)<.06 else 0.,name+"copy"))
        for one,two,how in ((a,b,"crop of it"),(b,a,"larger picture of it")):
            def at(share):
                h = round(two.shape[0]*share)
                w = round(one.shape[1]*h/one.shape[0])
                if h<14 or w<8 or share>1:
                    return 0.
                piece = np.asarray(Image.fromarray(one.astype(np.uint8)).resize((w,h),Image.Resampling.BOX)).astype(float)
                return best_match(piece,two) if piece.std()>=12 else 0.
            shares = np.geomspace(.12,.95,22)
            scores = [at(x) for x in shares]
            top = int(np.argmax(scores))
            score = scores[top]
            if score>.8:                                  # close: look between the steps
                score = max([score]+[at(shares[top]*f) for f in np.linspace(.93,1.07,15)])
            best = max(best,(score,name+how))
    return dict(similarity=round(best[0],3),relation=best[1] if best[0]>=limit else "different")


def lineage(folder):
    """Every reference picture that reached the asset, with the stages it touched."""
    folder = Path(folder)
    spec = json.loads((folder/"spec.json").read_text())
    engine = (spec.get("generate") or {}).get("engine") or spec.get("engine") or "unknown"
    many = engine=="pixal3d_mv"
    found = {}
    views = spec.get("views") or {}
    if not views and spec.get("reference"):
        views = {"front":spec["reference"]}
    for name,path in views.items():
        file = folder/"reference"/Path(path).name
        stages = (["reconstruction"] if many or name=="front" else [])+["texture"]
        if name=="front" and (folder/"review"/"marks.json").is_file():
            stages += ["face marks and repaint"]
        want = (spec.get("view_sha256") or {}).get(name)
        found[name] = dict(file=file,stages=stages,sha256=sha(file) if file.is_file() else None,
                           state="missing file" if not file.is_file() else "changed since" if want and want!=sha(file) else "used")
    return dict(asset=spec["id"],engine=engine,views=found)


def assess(folder, extra=None):
    used = lineage(folder)
    out = dict(asset=used["asset"],engine=used["engine"],inputs={},extra={},views={})
    files = {}
    for name,row in used["views"].items():
        out["inputs"][name] = dict(row,file=row["file"].name)
        if row["sha256"]:
            files[name] = row["file"]
    # Loose files beside the inputs, such as the original a used copy came from.
    for path in sorted((Path(folder)/"reference").glob("*")):
        if path.suffix.lower() in (".png",".jpg",".jpeg",".webp") and path not in files.values():
            files.setdefault("reference/"+path.name,path)
    for name,path in (extra or {}).items():
        if name not in VIEWS:
            raise ValueError("Views are "+", ".join(VIEWS))
        rows = {k:reused(path,p) for k,p in files.items()}
        worst = max(rows.items(),key=lambda kv:(kv[1]["relation"]!="different",kv[1]["similarity"]),default=(None,dict(relation="different",similarity=0)))
        hit = worst[1]["relation"]!="different"
        out["extra"][name] = dict(file=Path(path).name,sha256=sha(path),closest=worst[0],**worst[1],status="reused" if hit else "unused")
    inputs = {SIDE.get(k,k) for k in used["views"]}
    for view in VIEWS:
        if out["extra"].get(view,{}).get("status")=="unused":
            out["views"][view] = "unused picture: may judge once the owner confirms where it came from"
        elif view in inputs:
            out["views"][view] = "input only: consistency, not independent evidence"
        else:
            out["views"][view] = "missing"
    free = [v for v,text in out["views"].items() if text.startswith("unused")]
    out["independent_side_evidence"] = "candidate" if {"oblique_left","oblique_right"}<=set(free) or {"profile_left","profile_right"}<=set(free) else "missing"
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("asset",type=Path)
    parser.add_argument("--view",action="append",default=[],metavar="NAME=PICTURE")
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    extra = {}
    for item in args.view:
        name,_,path = item.partition("=")
        if not path or name in extra:
            parser.error("Use --view NAME=PICTURE, each view once")
        extra[name] = Path(path)
    report = assess(args.asset,extra)
    if args.out:
        with open(args.out,"x") as f:
            json.dump(report,f,indent=2)
    for view,text in report["views"].items():
        print(f"{view:14} {text}")
    for view,row in report["extra"].items():
        print(f"{view:14} {row['file']}: {row['status']} ({row['relation']}, {row['similarity']})")
    print("Independent side evidence:",report["independent_side_evidence"])


if __name__=="__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, ImportError) as exc:
        raise SystemExit(f"Stopped: {exc}") from exc
