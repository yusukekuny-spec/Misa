"""How much face does each stage keep? Master, raw, static and game model, region by region. Offline, read-only.

python3 tools/face_compare.py ASSET NEW_DIRECTORY [--scale 6]

Every stage is laid over the others by the recorded transforms, never by fitting one to the other, and looked at from
the front camera and 45 degrees to each side. Per region: signed distance to the most detailed stage, angle between
the surfaces, and `relief`, the height of small shapes (lids, lips, nostrils) above their smooth surroundings.
A stage that keeps the relief of the master cannot be improved by more triangles. If the master itself has none where
an eyelid should be, the generator never made one, and only new geometry can add it.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

if __package__:
    from . import refine, face_probe as probe
    from .face_detail import KEYS
else:
    import refine
    import face_probe as probe
    from face_detail import KEYS

require = refine.require
STAGES = ("master","raw","static","game")


def placement(raw, static):
    """Scale and shift from the generator's space to the export: the clean-up only scales evenly and moves."""
    x,t = raw.xyz.astype(float),static.xyz.astype(float)
    s = np.ptp(t[:,1])/np.ptp(x[:,1])
    middle = lambda a: (a.max(0)+a.min(0))/2
    shift = middle(t)-middle(x)*s
    from scipy.spatial import cKDTree
    gap = np.quantile(cKDTree(x*s+shift).query(t[::7])[0],.95)
    require(gap<.0005*np.ptp(t[:,1]),"The raw model does not match the export")
    return s,shift


def turned(view, degrees, about):
    """The same camera, orbited around a point."""
    p = np.asarray(view["projection"],float)
    a = np.deg2rad(degrees)
    r = np.array([[np.cos(a),0,-np.sin(a)],[0,1,0],[np.sin(a),0,np.cos(a)]])
    q = p.copy()
    q[:2,:3] = p[:2,:3]@r
    q[:2,3] += (p[:2,:3]-q[:2,:3])@about
    return dict(view,projection=q.tolist(),azimuth_deg=view["azimuth_deg"]+degrees)


def regions(marks):
    """Ellipses in front-picture pixels: centre and radii."""
    a,b,nose,lips = [np.array(marks[k],float) for k in KEYS]
    d = b[0]-a[0]
    require(d>16,"Need two pupils from the front")
    return {"right eye":(a,(.42*d,.26*d)),"left eye":(b,(.42*d,.26*d)),
            "right brow":(a-[0,.38*d],(.42*d,.13*d)),"left brow":(b-[0,.38*d],(.42*d,.13*d)),
            "nose":(nose,(.28*d,.34*d)),"lips":(lips,(.36*d,.18*d)),
            "right cheek":(a*[1,0]+[-.12*d,nose[1]+.1*d],(.25*d,.25*d)),"left cheek":(b*[1,0]+[.12*d,nose[1]+.1*d],(.25*d,.25*d))},d


def surfaces(xyz, faces, view, box, scale):
    """Triangle, hit and depth per pixel. Single-pixel pits of a voxel surface are closed."""
    from scipy import ndimage as nd
    tri,_,depth = probe.look(xyz,faces,view,box,scale)
    hit = tri>=0
    depth = np.where(hit,depth,depth[hit].max() if hit.any() else 0.)
    return tri,hit,np.where(hit,nd.median_filter(depth,5),depth)


def smooth(depth, ok, sigma):
    from scipy import ndimage as nd
    w = nd.gaussian_filter(ok.astype(float),sigma)
    return nd.gaussian_filter(np.where(ok,depth,0.),sigma)/w.clip(1e-6)


def slopes(depth, px):
    """Surface directions in camera space, from the depth picture: independent of how triangles are wound."""
    gy,gx = np.gradient(depth,px)
    n = np.stack((gx,-gy,np.ones_like(gx)),-1)
    return n/np.linalg.norm(n,axis=-1,keepdims=True)


def sheet_of(depth, area, reach=.006):
    """Pixels on the surface that carries the region: near a plane laid through it, so a strand in front is left out."""
    yy,xx = np.indices(depth.shape)
    a = np.column_stack((xx.ravel(),yy.ravel(),np.ones(depth.size)))
    keep = area.ravel().copy()
    z = depth.ravel()
    for limit in (None,.015,.010,reach):
        if limit is not None:
            keep = area.ravel()&(np.abs(z-a@plane)<limit)
        if keep.sum()<50:
            return np.zeros_like(area)
        plane = np.linalg.lstsq(a[keep],z[keep],rcond=None)[0]
    return (np.abs(z-a@plane)<reach).reshape(depth.shape)


def compare(models, view, marks, scale=6):
    """`models` maps stage to (xyz, faces) in one space, most detailed first."""
    from scipy import ndimage as nd
    where,d = regions(marks)
    names = list(models)
    box = probe.face_box(marks,1.25)
    toward = probe.camera(view)[1]
    px = 1/np.linalg.norm(np.asarray(view["projection"],float)[0,:3])/scale
    first = models[names[0]]
    tri,hit,_ = surfaces(*first,view,box,scale)
    nose = (np.array(marks["nose region"])-box[:2])*scale
    y,x = int(nose[1]),int(nose[0])
    require(hit[y,x],"No face under the marks")
    about = first[0][first[1][tri[y,x]]].mean(0)-toward*.03
    result,sheets = {},{}
    for label,angle in (("front",0),("yaw_-45",-45),("yaw_+45",45)):
        cam = turned(view,angle,about)
        p = np.asarray(cam["projection"])
        found = {n:surfaces(*m,cam,box,scale) for n,m in models.items()}
        ref = found[names[0]]
        sheets[label] = {n:(f[1],slopes(smooth(f[2],f[1],.012*d*scale),px),np.where(f[1]&ref[1],f[2]-ref[2],0)) for n,f in found.items()}
        towards = probe.camera(cam)[1]
        for region,(centre,radii) in where.items():
            # The region's own surface, found from the front and followed into the turned camera.
            q = (np.array(centre)-box[:2])*scale
            i,j = int(q[1]),int(q[0])
            if not hit[i,j]:
                continue
            spot = first[0][first[1][tri[i,j]]].mean(0)
            at = (p[:2,:3]@spot+p[:2,3]-box[:2])*scale
            yy,xx = np.indices(ref[1].shape)
            squash = max(.35,abs(np.cos(np.deg2rad(angle))))
            area = ((xx-at[0])/(radii[0]*squash*scale))**2+((yy-at[1])/(radii[1]*scale))**2<1
            own = sheet_of(ref[2],area&ref[1]&(np.abs(ref[2]+spot@towards)<.03))&ref[1]
            row = dict(pixels=int((area&own).sum()),share=float((area&own).sum()/max(1,area.sum())),stages={})
            result.setdefault(region,{})[label] = row
            if row["pixels"]<200:
                row["hidden"] = True
                continue
            # The same pixels for every stage. Where one of them shows another surface nobody is compared.
            shared = own.copy()
            for f in found.values():
                shared &= f[1]&(np.abs(f[2]-ref[2])<.006)
            inside = area&shared
            if inside.sum()<200:
                row["hidden"] = True
                continue
            sigma = .12*d*scale
            fine = {n:np.where(shared,f[2]-smooth(f[2],shared,sigma),0)[inside] for n,f in found.items()}
            facing = {n:slopes(smooth(f[2],shared,.03*d*scale),px)[inside] for n,f in found.items()}
            strength = fine[names[0]]
            for n,f in found.items():
                gap = (ref[2]-f[2])[inside]*facing[names[0]][:,2]*1000      # positive: this stage stands out further
                angle_ = np.degrees(np.arccos(np.clip((facing[n]*facing[names[0]]).sum(1),-1,1)))
                row["stages"][n] = dict(triangles=int(len(np.unique(f[0][inside]))),covered=float((area&own&shared).sum()/row["pixels"]),
                    signed_mm=float(np.median(gap)),p95_mm=float(np.quantile(np.abs(gap),.95)),
                    angle_deg=float(np.median(angle_)),angle_p95_deg=float(np.quantile(angle_,.95)),
                    relief_mm=float(1000*fine[n].std()),
                    relief_kept=float((fine[n]*strength).sum()/max(1e-15,(strength**2).sum())))
    return dict(regions=result,compared_with=names[0],pixel_mm=1000*px,views=list(sheets)),sheets


def verdict(report):
    """Where is the detail lost: before the game model, on the way to it, or was it never there?"""
    out = {}
    for region,views in report["regions"].items():
        row = views.get("front",{}).get("stages",{})
        keep = {n:s.get("relief_kept") for n,s in row.items() if n!=report["compared_with"]}
        out[region] = dict(master_relief_mm=row.get(report["compared_with"],{}).get("relief_mm"),kept=keep)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("asset",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--scale",type=int,default=6)
    args = parser.parse_args()
    require(not args.output.exists(),"Use a new output folder")
    spec,rig,cam,marks,data = probe.load(args.asset)
    aid = spec["id"]
    files = dict(raw=args.asset/"raw"/f"{aid}_raw.glb",static=args.asset/"exports"/f"{aid}.glb")
    master = args.asset/"raw"/f"{aid}_master.glb"
    models = {n:refine.Model(p.read_bytes()) for n,p in files.items()}
    require(models["raw"].digest==spec.get("raw_sha256",models["raw"].digest) and models["static"].digest==rig["source_sha256"],"Stale inputs")
    s,shift = placement(models["raw"],models["static"])
    dx,dy,dz = rig["blender"]["moved_m"]
    moved = np.array([dx,dz,-dy])
    stages = {}
    if master.is_file():
        blob = master.read_bytes()
        require(spec.get("master_sha256") in (None,hashlib.sha256(blob).hexdigest()),"Stale master")
        m = refine.Model(blob)
        stages["master"] = (m.xyz*s+shift,m.faces)
    stages["raw"] = (models["raw"].xyz*s+shift,models["raw"].faces)
    stages["static"] = (models["static"].xyz.astype(float),models["static"].faces)
    game = refine.Model(data)
    stages["game"] = (game.xyz.astype(float)-moved,game.faces)
    report,sheets = compare(stages,cam["views"]["front"],marks,args.scale)
    report.update(asset_sha256=game.digest,triangles={n:len(f) for n,(_,f) in stages.items()},verdict=verdict(report),
                  master_present="master" in stages,note="Differences from the most detailed stage, not from the real person or picture.")
    args.output.mkdir(mode=0o700)
    lamp = np.array([-.35,.55,.75])/np.linalg.norm([-.35,.55,.75])
    for label,row in sheets.items():
        tiles = []
        for hit,flat,gap in row.values():
            clay = np.where(hit[...,None],(60+180*np.clip(flat@lamp,0,1))[...,None],40).repeat(3,2)
            heat = np.clip(gap/.003,-1,1)              # red: nearer to the camera by up to 3 mm, blue: further
            shade = 255*(1-np.abs(heat))
            heat = np.where(hit[...,None],np.stack([np.where(heat<0,255,shade),shade,np.where(heat>0,255,shade)],-1),40)
            tiles.append(np.concatenate((clay,heat)))
        Image.fromarray(np.concatenate(tiles,1).clip(0,255).astype(np.uint8)).save(args.output/f"{label}.png")
    (args.output/"compare.json").write_text(json.dumps(report,indent=2))
    for region,v in report["verdict"].items():
        print(f"{region:12} relief {v['master_relief_mm'] or 0:5.2f} mm  kept",{k:None if x is None else round(x,2) for k,x in v["kept"].items()})


if __name__=="__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, ImportError) as exc:
        raise SystemExit(f"Comparison stopped: {exc}") from exc
