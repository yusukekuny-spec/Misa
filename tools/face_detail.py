"""Opt-in reference detail transfer to an isolated rig preview. Never modifies the source."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image


if __package__:
    from . import refine
else:
    import refine

require = refine.require
KEYS = ("Right pupil","Left pupil","nose region","lip region")


def fit_offsets(reference, painted, valid, marks, distance):
    results = []
    for x,y in marks:
        result = refine.feature_offset(reference,painted,valid,x,y,
                                       int(np.clip(round(distance/6),6,14)),
                                       int(np.clip(round(distance*.3),8,24)))
        require(result["status"]=="matched" and result["correlation"]>=.78,
                "Weak or ambiguous face match")
        results.append(result)
    offsets = np.array([r["offset_px"] for r in results])
    require(np.max(np.linalg.norm(offsets-np.median(offsets,axis=0),axis=1))<=distance*.09,
            "Inconsistent face matches")
    return offsets,results


def transfer(model, view, source, landmarks):
    from scipy.ndimage import map_coordinates, binary_opening
    marks = np.array([landmarks[k] for k in KEYS])
    require(marks.shape==(4,2) and marks.dtype.kind in "iu","Invalid anchors")
    d = int(marks[1,0]-marks[0,0])
    require(32<=d<=180 and abs(marks[0,1]-marks[1,1])<.12*d,"Need level front eyes")
    center = marks[:2].mean(axis=0)
    require(np.max(np.abs(marks[2:,0]-center[0]))<.2*d and
            .35*d < marks[2,1]-center[1] < .8*d and
            .75*d < marks[3,1]-center[1] < 1.25*d, "Unexpected feature layout")
    pad = d+8
    start = marks.min(0)-pad
    end = marks.max(0)+pad
    require((start>=0).all() and (end<=source.size).all(),"Face outside frame")
    box = (*start,*end)
    ref = source.crop(box).convert("RGBA")
    marks = marks-start
    rgb,valid = refine.paint_crop(model,view,box)
    grey = np.asarray(ref.convert("L"))
    valid &= np.asarray(ref)[:,:,3]>200
    delta,matches = fit_offsets(grey,np.asarray(Image.fromarray(rgb).convert("L")),valid,marks,d)
    # Render only the face at subpixel resolution, retaining the frontmost UV.
    scale = 5
    p = np.array(view["projection"],float)
    p[:2] *= scale
    size = tuple((end-start)[::-1]*scale)
    uv = np.zeros((*size,2),np.float32)
    facing = np.zeros(size,np.float32)
    seen,mask = refine.paint_crop(model,dict(view,projection=p),np.array(box)*scale,uv_map=uv,facing=facing)
    y,x = np.nonzero(mask)
    xy = (np.column_stack((x,y))+.5)/scale-.5
    # Independent soft supports stop at the temples, fringe and chin.
    supports = []
    for anchor,shift,(rx,ry,dy) in zip(marks,delta,[(.455,.46,-.11),(.455,.46,-.11),
                                                    (.31,.32,-.08),(.46,.25,.01)]):
        r = np.linalg.norm(((xy-anchor-shift)/d-[0,dy])/[rx,ry],axis=1)
        supports.append(np.clip((1-r)*3.8,0,1))
    weights = np.stack(supports,axis=1)
    strength = weights.max(1)*np.clip((facing[y,x]-.38)/.38,0,1)
    use = strength>0
    x,y,weights,strength = x[use],y[use],weights[use],strength[use]
    coords = xy[use]-weights@delta/weights.sum(1)[:,None]
    pixels = np.asarray(ref)
    sampled = np.column_stack([map_coordinates(c,coords[:,::-1].T,order=1)
                               for c in pixels.transpose(2,0,1)]).astype(float)
    # Protect contiguous dark fringe without preserving isolated dark bake errors.
    cool = seen[:,:,2].astype(float)>seen[:,:,0].astype(float)+15
    fringe = binary_opening(cool,iterations=scale)
    # Estimate a local colour bias only from low-contrast warm skin. Limit
    # the correction to avoid copying the original shadows into the eyes.
    old = seen[y,x].astype(float)
    ok = (sampled[:,3]>250)&(sampled[:,2]<sampled[:,0]+18)&~fringe[y,x]
    skin = ok & (old[:,0]>160) & (sampled[:,0]>160) & (old[:,0]>old[:,2]+30) & (sampled[:,0]>sampled[:,2]+30)
    bias = np.zeros(3)
    if skin.sum()>100:
        bias = np.clip(np.median(old[skin]-sampled[skin,:3],axis=0),-12,12)
        sampled[:,:3] = np.clip(sampled[:,:3]+bias,0,255)
    tex,_ = refine.texture(model)
    h,w = tex.shape[:2]
    require(max(h,w)<=4096,"Unsupported texture size")
    factor = 2 if max(h,w)<=2048 else 1
    h,w = h*factor,w*factor
    loc = (uv[y,x].astype(float)*[w,h]).astype(int)
    keys,inverse = np.unique(loc[ok,1]*w+loc[ok,0],return_inverse=True)
    require(len(keys)>128 and len(keys)<.04*h*w,"Implausible face area")
    counts = np.bincount(inverse)
    def avg(values):
        return np.bincount(inverse,weights=values[ok])/counts
    colors = np.column_stack([avg(c) for c in sampled[:,:3].T])
    alpha = avg(strength)[:,None]*.92
    atlas = np.array(Image.fromarray(tex).resize((w,h),Image.Resampling.BILINEAR))
    yy,xx = divmod(keys,w)
    atlas[yy,xx,:3] = np.rint(colors*alpha+atlas[yy,xx,:3]*(1-alpha))
    buf = io.BytesIO()
    Image.fromarray(atlas).save(buf,format="PNG",compress_level=2)
    doc = model.doc
    mat = doc["materials"][model.prim["material"]]
    slot = mat["pbrMetallicRoughness"]["baseColorTexture"]
    index = doc["textures"][slot["index"]]["source"]
    model.bin = model.bin+bytes(-len(model.bin)%4)
    doc["images"][index] = dict(mimeType="image/png",bufferView=len(doc["bufferViews"]))
    doc["bufferViews"].append(dict(buffer=0,byteOffset=len(model.bin),byteLength=buf.tell()))
    model.bin.extend(buf.getvalue())
    return dict(matches=dict(zip(KEYS,matches)),texels=len(keys),size=[w,h],skin_bias=bias.tolist())


def run(folder,dest):
    def load(name):
        return json.loads((folder/name).read_bytes())
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    spec,rig,cam = load("spec.json"),load("rig.json"),load("review/camera.json")
    aid = spec["id"]
    require(Path(aid).name==aid and aid==rig["asset"],"Invalid asset")
    ref = folder/"reference"/Path(spec["views"]["front"]).name
    view = cam["views"]["front"]
    model = refine.Model((folder/"exports"/(aid+"_rigged.glb")).read_bytes())
    require(rig["export_sha256"]==model.digest and rig["verdict"] in ("pass","pass with notes")
            and not rig["fails"] and rig["source_sha256"]==cam["mesh_sha256"]==
            sha(folder/"exports"/(aid+".glb")) and
            view["sha256"]==spec["view_sha256"]["front"]==sha(ref),"Stale inputs")
    if view["flags"]==["search boundary reached"] and abs(view["azimuth_deg"])==6:
        # A boundary is not evidence for a new pose. Refit and accept only
        # if the wider search agrees with the original interior solution.
        if __package__:
            from . import calibrate_views as cal
        else:
            import calibrate_views as cal
        mesh = refine.Model((folder/"exports"/(aid+".glb")).read_bytes())
        mask,size = cal.foreground(ref.read_bytes())
        trial,_ = cal.fit(mesh.xyz.astype(float),mesh.faces,mask,"front",size,wide=True)
        require(np.allclose(trial["projection"],view["projection"],atol=1e-6,rtol=0),
                "Wider search changed camera. Review manually")
        view = trial
    require(not view["flags"] and abs(view["azimuth_deg"])<=9 and view["upper_23pct_iou"]>=.9,
            "Camera needs review")
    dx,dy,dz = rig["blender"]["moved_m"]
    p = np.asarray(view["projection"],float)
    p[:,3] -= p[:,:3]@[dx,dz,-dy]
    view = dict(view,projection=p.tolist())
    with Image.open(ref) as source:
        require(list(source.size)==view["pixels"],"Wrong reference size")
        report = transfer(model,view,source,load("review/marks.json"))
    out = model.encode()
    candidate = refine.Model(out)
    require(np.array_equal(candidate.xyz,model.xyz) and np.array_equal(candidate.faces,model.faces),
            "Mesh changed")
    dest.mkdir(mode=0o700)
    (dest/"face-preview.glb").write_bytes(out)
    report.update(original=model.digest,candidate=candidate.digest,visual_approval=False)
    (dest/"detail.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    try:
        run(args.asset,args.output)
    except (ValueError, KeyError, OSError, ImportError) as exc:
        parser.error(str(exc))
    print("Inspect", args.output/"face-preview.glb", "before using it in a game.")
