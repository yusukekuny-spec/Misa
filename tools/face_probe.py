"""Trace what each face pixel shows: triangle, UV island, normal, depth and what lies behind. Offline, read-only.

python3 tools/face_probe.py ASSET NEW_DIRECTORY [--candidate PREVIEW.glb] [--scale 6]
Writes labelled layers (albedo, clay, normals, UV checker, UV islands, close second layer), sheet.png and probe.json.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

if __package__:
    from . import refine
else:
    import refine

require = refine.require


def rasterize(xy, depth, faces, size, *, behind=None, gap=0., chunk=2_000_000):
    """Nearest triangle at each pixel centre: (triangle or -1, barycentric, depth). Smaller depth is nearer.

    With `behind` (a depth image) only surfaces more than `gap` behind it count, which gives the second layer.
    """
    w,h = size
    best = np.full(h*w,np.inf)
    owner = np.full(h*w,-1,np.int64)
    bary = np.zeros((h*w,3))
    p = xy[faces]
    lo = np.ceil(p.min(1)-1e-9).clip([0,0],[w,h]).astype(np.int64)
    hi = np.floor(p.max(1)+1e-9).clip([-1,-1],[w-1,h-1]).astype(np.int64)
    e1,e2 = p[:,1]-p[:,0],p[:,2]-p[:,0]
    det = e1[:,0]*e2[:,1]-e1[:,1]*e2[:,0]
    keep = np.flatnonzero((hi>=lo).all(1)&(np.abs(det)>1e-12))
    total = np.cumsum((hi[keep]-lo[keep]+1).prod(1))
    cuts = np.searchsorted(total,np.arange(chunk,total[-1] if len(total) else 0,chunk))+1
    for ids in np.split(keep,np.unique(cuts)):
        if not len(ids):
            continue
        cols = hi[ids,0]-lo[ids,0]+1
        count = cols*(hi[ids,1]-lo[ids,1]+1)
        t = np.repeat(np.arange(len(ids)),count)
        k = np.arange(len(t))-np.repeat(np.cumsum(count)-count,count)
        x,y,f = lo[ids,0][t]+k%cols[t],lo[ids,1][t]+k//cols[t],ids[t]
        dx,dy = x-p[f,0,0],y-p[f,0,1]
        s = (dx*e2[f,1]-dy*e2[f,0])/det[f]
        r = (dy*e1[f,0]-dx*e1[f,1])/det[f]
        b = np.column_stack((1-s-r,s,r))
        z = (b*depth[faces[f]]).sum(1)
        pix = y*w+x
        ok = (b>=-1e-9).all(1)
        if behind is not None:
            ok &= z>behind.ravel()[pix]+gap
        f,b,pix,z = f[ok],b[ok],pix[ok],z[ok]
        order = np.lexsort((f,z,pix))
        pix,first = np.unique(pix[order],return_index=True)
        order = order[first]
        ok = z[order]<best[pix]
        pix,order = pix[ok],order[ok]
        best[pix],owner[pix],bary[pix] = z[order],f[order],b[order]
    return owner.reshape(h,w),bary.reshape(h,w,3),best.reshape(h,w)


def islands(faces, count):
    """UV island of each triangle: the connected component of its UV-split vertices."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    a = np.concatenate((faces[:,0],faces[:,1]))
    b = np.concatenate((faces[:,1],faces[:,2]))
    return connected_components(coo_matrix((np.ones(len(a)),(a,b)),(count,count)),directed=False)[1][faces[:,0]]


def camera(view):
    """Projection and the direction towards an orthographic Misa camera."""
    p = np.asarray(view["projection"],float)
    require(p.shape==(3,4) and np.linalg.norm(p[2,:3])<1e-10,"Expected an orthographic front camera")
    angle = np.deg2rad(view["azimuth_deg"])
    return p,np.array([np.sin(angle),0,np.cos(angle)])


def rig_view(rig, view):
    """The static export's camera moved into rig space by the recorded translation."""
    dx,dy,dz = rig["blender"]["moved_m"]
    p = np.asarray(view["projection"],float)
    p[:,3] -= p[:,:3]@[dx,dz,-dy]
    return dict(view,projection=p.tolist())


def look(xyz, faces, view, box, scale, **kw):
    """Rasterize a pixel box of the camera at `scale` samples per source pixel."""
    p,toward = camera(view)
    left,top,right,bottom = box
    xy = (xyz@p[:2,:3].T+p[:2,3]-[left,top])*scale-.5
    return rasterize(xy,-(xyz@toward),faces,(round((right-left)*scale),round((bottom-top)*scale)),**kw)


def face_box(marks, margin=1.6):
    a,b = np.array(marks["Right pupil"]),np.array(marks["Left pupil"])
    d = b[0]-a[0]
    x,y = (a+b)/2
    return [int(x-margin*d),int(y-margin*d*.95),int(x+margin*d),int(y+margin*d*1.35)]


def sample(pixels, uv):
    h,w = pixels.shape[:2]
    u,v = (uv%1).T
    return pixels[(v*h).astype(int).clip(0,h-1),(u*w).astype(int).clip(0,w-1)]


def layers(model, view, box, scale):
    pixels,uv = refine.texture(model)
    normal = model.read(model.attrs["NORMAL"],"VEC3").astype(float)
    xyz = model.xyz.astype(float)
    tri,bary,z = look(xyz,model.faces,view,box,scale)
    hit = tri>=0
    second,_,z2 = look(xyz,model.faces,view,box,scale,behind=z,gap=.0005)
    idx = model.faces[tri[hit]]
    b = bary[hit][:,:,None]
    n = (normal[idx]*b).sum(1)
    n /= np.linalg.norm(n,axis=1,keepdims=True).clip(1e-9)
    t = (uv[idx]*b).sum(1)
    p = xyz[idx]
    flat = np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])
    flat /= np.linalg.norm(flat,axis=1,keepdims=True).clip(1e-15)
    out = dict(triangle=tri,bary=bary,depth=z,second=second,depth2=z2,hit=hit)
    for key,value in dict(uv=t,normal=n,flat=flat,rgb=sample(pixels,t)[:,:3],
                          island=islands(model.faces,len(xyz))[tri[hit]]).items():
        out[key] = np.zeros((*tri.shape,*value.shape[1:]),value.dtype)
        out[key][hit] = value
    return out


def pictures(found):
    hit = found["hit"]
    def image(a):
        a = np.clip(a if a.ndim==3 else np.repeat(a[:,:,None],3,2),0,255).astype(np.uint8)
        a[~hit] = 40
        return Image.fromarray(a)
    light = np.array([-.35,.55,.75])/np.linalg.norm([-.35,.55,.75])
    clay = 60+170*np.clip(found["flat"]@light,0,1)
    colors = np.random.default_rng(1).integers(60,255,(found["island"].max()+1,3))
    gap = np.where(hit,found["depth2"],np.inf)-np.where(hit,found["depth"],0)
    return dict(albedo=image(found["rgb"]),clay=image(clay),normal=image(found["normal"]*127+128),
                checker=image(((found["uv"]*256).astype(int).sum(-1)%2)*110+90),
                island=image(colors[found["island"]]),
                # Red: another surface lies within 1 cm behind this one.
                close_layer=image(np.stack([np.clip(1-gap/.01,0,1)*255]+[clay*.6]*2,2)))


def load(asset):
    """Read an asset's records and rig. Every file must belong to the same export."""
    def text(name):
        return json.loads((asset/name).read_bytes())
    spec,rig,cam,marks = map(text,("spec.json","rig.json","review/camera.json","review/marks.json"))
    aid = spec["id"]
    require(Path(aid).name==aid==rig["asset"],"Invalid asset")
    data = (asset/"exports"/(aid+"_rigged.glb")).read_bytes()
    require(hashlib.sha256(data).hexdigest()==rig["export_sha256"] and rig["source_sha256"]==cam["mesh_sha256"],
            "Stale rig or camera")
    return spec,rig,cam,marks,data


def face_frame(model, view, marks):
    """Centre (on the surface, in model space) and size in metres of a square around the face, for matched renders."""
    a,b,nose = [np.array(marks[k],float) for k in ("Right pupil","Left pupil","nose region")]
    x,y = (a+b+nose)/3
    tri,bary,_ = look(model.xyz.astype(float),model.faces,view,[int(x),int(y),int(x)+1,int(y)+1],1)
    require(tri[0,0]>=0,"No face under the marks")
    centre = bary[0,0]@model.xyz[model.faces[tri[0,0]]].astype(float)
    return centre.tolist(),float(4.4*(b[0]-a[0])/np.linalg.norm(camera(view)[0][0,:3]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--candidate",type=Path)
    parser.add_argument("--scale",type=int,default=6)
    args = parser.parse_args()
    spec,rig,cam,marks,data = load(args.asset)
    view = rig_view(rig,cam["views"]["front"])
    box = face_box(marks)
    toward = camera(view)[1]
    rows = []
    report = dict(asset=spec["id"],box=box,scale=args.scale,camera_flags=view["flags"],
                  azimuth_deg=view["azimuth_deg"],models=[])
    centre,size = face_frame(refine.Model(data),view,marks)
    report.update(face_centre=centre,face_size_m=size)
    for blob in [data]+([args.candidate.read_bytes()] if args.candidate else []):
        model = refine.Model(blob)
        found = layers(model,view,box,args.scale)
        rows.append(pictures(found))
        hit = found["hit"]
        gap = found["depth2"][hit]-found["depth"][hit]
        report["models"].append(dict(sha256=model.digest,triangles_seen=len(np.unique(found["triangle"][hit])),
            islands_seen=len(np.unique(found["island"][hit])),
            facing_away=float((found["flat"]@toward<0)[hit].mean()),layer_within_5mm=float((gap<.005).mean())))
    args.output.mkdir(mode=0o700)
    w,h = rows[0]["albedo"].size
    sheet = Image.new("RGB",(w*3,h*2*len(rows)))
    for r,row in enumerate(rows):
        for i,(name,im) in enumerate(row.items()):
            im.save(args.output/f"{r}_{name}.png")
            sheet.paste(im,(i%3*w,(r*2+i//3)*h))
    sheet.save(args.output/"sheet.png")
    (args.output/"probe.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, ImportError) as exc:
        raise SystemExit(f"Probe stopped: {exc}") from exc
