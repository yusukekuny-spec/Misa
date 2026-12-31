"""Matching pictures of one character: colour, depth, normals and part masks from the same cameras, with a list.

python3 tools/paired_views.py CHARACTER.glb NEW_DIRECTORY --id ANY_LABEL [--size 768] [--yaws 0 45 90 ...] [--without Hair]

Each camera is rendered twice if --without is given: everything, and everything but that part. Nothing else differs between
the two. The list of pictures is written before the first one is made; a set that is not complete is not in index.json.
Every picture is checked against the mesh: depth goes back to a point on the surface, and the masks agree with the depth.
Keep the results private. This makes no training set: rights, approval and a split between people are separate questions.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import refine, face_probe
    from .lod import to_triangle
else:
    import refine
    import face_probe
    from lod import to_triangle

require = refine.require
KINDS = dict(colour="8 bit sRGB, colour picture without light",depth="16 bit, metres = value * depth_step + depth_first, 0 is empty",
             normal="8 bit, (n+1)*127.5 in camera space: x right, y up, z towards the camera",
             part="8 bit, 0 is empty, otherwise the number in parts; no smoothing at edges")


def view(yaw, pitch, centre, span, size):
    """Orthographic camera: rows right, down and away in model space, and the scale."""
    a,b = np.deg2rad([yaw,pitch])
    toward = np.array([np.sin(a)*np.cos(b),np.sin(b),np.cos(a)*np.cos(b)])
    right = np.array([np.cos(a),0,-np.sin(a)])
    up = np.cross(toward,right)
    scale = size/span
    return dict(yaw=float(yaw),pitch=float(pitch),right=right.tolist(),up=up.tolist(),toward=toward.tolist(),centre=list(map(float,centre)),pixels_per_metre=float(scale),size=size)


def to_camera(xyz, cam):
    p = np.asarray(xyz,float)-cam["centre"]
    s,half = cam["pixels_per_metre"],cam["size"]/2
    return np.column_stack((p@cam["right"]*s+half-.5,half-.5-p@cam["up"]*s)),-(p@cam["toward"])


def to_model(xy, depth, cam):
    s,half = cam["pixels_per_metre"],cam["size"]/2
    x,y = (xy[:,0]+.5-half)/s,(half-.5-xy[:,1])/s
    return np.asarray(cam["centre"])+x[:,None]*cam["right"]+y[:,None]*np.asarray(cam["up"])-depth[:,None]*np.asarray(cam["toward"])


def render(models, cam):
    """{kind: array} plus the exact depth, nearest part first."""
    n = cam["size"]
    best = np.full((n,n),np.inf)
    out = dict(colour=np.zeros((n,n,3),np.uint8),normal=np.zeros((n,n,3)),part=np.zeros((n,n),np.uint8),triangle=np.full((n,n),-1))
    axes = np.stack([cam["right"],cam["up"],cam["toward"]],1)
    for number,(m,pixels,uv,factor) in models.items():
        xy,z = to_camera(m.xyz,cam)
        tri,bary,depth = face_probe.rasterize(xy,z,m.faces,(n,n))
        hit = (tri>=0)&(depth<best)
        idx,b = m.faces[tri[hit]],bary[hit][:,:,None]
        normal = (m.read(m.attrs["NORMAL"],"VEC3").astype(float)[idx]*b).sum(1)
        normal /= np.linalg.norm(normal,axis=1,keepdims=True).clip(1e-9)
        best[hit] = depth[hit]
        out["triangle"][hit] = tri[hit]
        out["part"][hit] = number
        out["normal"][hit] = normal@axes
        colour = face_probe.sample(pixels,(uv[idx]*b).sum(1))[:,:3] if pixels is not None else np.full((hit.sum(),3),255.)
        linear = np.where(colour/255<=.04045,colour/255/12.92,((colour/255+.055)/1.055)**2.4)*factor
        out["colour"][hit] = np.round(255*np.where(linear<=.0031308,12.92*linear,1.055*np.maximum(linear,1e-9)**(1/2.4)-.055)).clip(0,255)
    out["depth"] = best
    return out


def save(folder, name, data, first, step):
    from PIL import Image
    hit = np.isfinite(data["depth"])
    code = np.zeros(hit.shape,np.uint16)
    code[hit] = np.round((data["depth"][hit]-first)/step).clip(1,65535)
    normal = np.zeros((*hit.shape,3),np.uint8)
    normal[hit] = np.round((data["normal"][hit]+1)*127.5).clip(0,255)
    for kind,image in (("colour",Image.fromarray(data["colour"])),("depth",Image.fromarray(code)),("normal",Image.fromarray(normal)),("part",Image.fromarray(data["part"]))):
        image.save(folder/f"{name}-{kind}.png")


def replay(folder, name, cam, models, first, step, samples=2000):
    """Read the files back and compare them with the mesh. Returns the worst distances."""
    from PIL import Image
    read = lambda kind: np.array(Image.open(folder/f"{name}-{kind}.png"))
    depth,part,normal = read("depth").astype(np.int64),read("part"),read("normal").astype(float)/127.5-1
    require(np.array_equal(depth>0,part>0),name+": mask and depth disagree")
    require(set(np.unique(part))<=set(models)|{0},name+": unknown part in the mask")
    ys,xs = np.nonzero(depth)
    require(len(ys)>0,name+": empty picture")
    pick = np.random.default_rng(0).choice(len(ys),min(samples,len(ys)),replace=False)
    ys,xs = ys[pick],xs[pick]
    points = to_model(np.column_stack((xs,ys)),depth[ys,xs]*step+first,cam)
    worst = 0
    for number,(m,*_) in models.items():
        mine = part[ys,xs]==number
        if not mine.any():
            continue
        # The triangle is found again from the picture alone.
        xy,z = to_camera(m.xyz,cam)
        tri,_,_ = face_probe.rasterize(xy,z,m.faces,(cam["size"],)*2)
        t = tri[ys[mine],xs[mine]]
        require((t>=0).all(),name+": the mask shows a part where it is not")
        worst = max(worst,float(to_triangle(points[mine],m.xyz[m.faces[t]].astype(float)).max()))
    require(worst<=step+1e-6,f"{name}: depth is {1000*worst:.2f} mm off the surface")
    length = np.linalg.norm(normal[ys,xs],axis=1)
    require(np.abs(length-1).max()<.02,name+": normals are not of length one")
    return dict(depth_error_mm=1000*worst,pixels=int((depth>0).sum()))


def run(blob, out, label, *, size=768, yaws=tuple(range(0,360,45)), pitch=0, without=None):
    require(not out.exists(),"Use a new output folder")
    require(64<=size<=4096 and len(yaws)==len(set(yaws))>0,"Invalid size or angles")
    n = int.from_bytes(blob[12:16],"little")
    doc = json.loads(blob[20:20+n])
    names = [x["name"] for x in doc["nodes"] if "mesh" in x and "_LOD" not in x["name"]]
    require(without is None or without in names and len(names)>1,"No such part")
    models = {}
    for i,name in enumerate(names,1):
        m = refine.Model(blob,name)
        pbr = doc["materials"][m.prim["material"]].get("pbrMetallicRoughness",{})
        pixels,uv = refine.texture(m) if "baseColorTexture" in pbr else (None,m.read(m.attrs["TEXCOORD_0"],"VEC2").astype(float))
        models[i] = (m,pixels,uv,np.array(pbr.get("baseColorFactor",[1]*4)[:3]))
    points = np.concatenate([m.xyz for m,*_ in models.values()]).astype(float)
    lo,hi = points.min(0),points.max(0)
    centre,radius = (lo+hi)/2,float(np.linalg.norm(points-(lo+hi)/2,axis=1).max())
    first,step = -radius*1.02,radius*2.04/65535
    cameras = [view(y,pitch,centre,2.04*radius,size) for y in yaws]
    sets = [("full",list(models))]+([("without-"+without,[i for i,x in enumerate(names,1) if x!=without])] if without else [])
    plan = dict(version=1,label=label,source=hashlib.sha256(blob).hexdigest(),parts={str(i):x for i,x in enumerate(names,1)},pose="rest",light="none",
                depth_first=first,depth_step=step,kinds=KINDS,surfaces="seen on the mesh; a Scalp part is a guess",changes_between_sets=without,
                pictures=[dict(name=f"{s}-{int(round(c['yaw'])):03d}",set=s,camera=i) for s,_ in sets for i,c in enumerate(cameras)],
                cameras=cameras,training_allowed=False)
    out.mkdir(mode=0o700)
    (out/"plan.json").write_text(json.dumps(plan,indent=2))
    done = []
    use = dict(sets)
    for i in range(len(cameras)):
        group = [p for p in plan["pictures"] if p["camera"]==i]
        rows = []
        for p in group:
            chosen = {k:models[k] for k in use[p["set"]]}
            data = render(chosen,cameras[i])
            save(out,p["name"],data,first,step)
            row = dict(p,**replay(out,p["name"],cameras[i],chosen,first,step))
            row["files"] = {k:hashlib.sha256((out/f"{p['name']}-{k}.png").read_bytes()).hexdigest() for k in KINDS}
            rows.append((row,data))
        if len(rows)==2:
            # Leaving a part out may only change pixels where that part was seen.
            (a,x),(b,y) = rows
            other = x["part"]!=names.index(without)+1
            require(np.array_equal(x["colour"][other],y["colour"][other]) and np.array_equal(x["depth"][other],y["depth"][other]),"The pair differs outside the part")
        done += [r for r,_ in rows]
    index = dict(plan=hashlib.sha256((out/"plan.json").read_bytes()).hexdigest(),complete=len(done)==len(plan["pictures"]),pictures=done)
    (out/"index.json").write_text(json.dumps(index,indent=2))
    return plan,index


def verify(out):
    """Is a finished set still whole? Partial sets have no index and are refused."""
    require((out/"index.json").exists(),"This set was never finished")
    index = json.loads((out/"index.json").read_text())
    raw = (out/"plan.json").read_bytes()
    plan = json.loads(raw)
    require(hashlib.sha256(raw).hexdigest()==index["plan"] and index["complete"]
            and {p["name"] for p in plan["pictures"]}=={p["name"] for p in index["pictures"]},"The list does not match its plan")
    for p in index["pictures"]:
        for kind,sha in p["files"].items():
            path = out/f"{p['name']}-{kind}.png"
            require(path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==sha,f"{path.name} is missing or changed")
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("character",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--id",required=True)
    parser.add_argument("--size",type=int,default=768)
    parser.add_argument("--yaws",type=float,nargs="+",default=list(range(0,360,45)))
    parser.add_argument("--pitch",type=float,default=0)
    parser.add_argument("--without")
    a = parser.parse_args()
    try:
        _,index = run(a.character.read_bytes(),a.output,a.id,size=a.size,yaws=a.yaws,pitch=a.pitch,without=a.without)
        verify(a.output)
        print(json.dumps(dict(pictures=len(index["pictures"]),worst_depth_error_mm=max(p["depth_error_mm"] for p in index["pictures"])),indent=2))
    except (ValueError, KeyError, OSError, ImportError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
