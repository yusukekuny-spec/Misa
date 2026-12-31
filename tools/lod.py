"""Lighter copies of a combined character for the distance, in the same file and on the same skeleton.

python3 tools/lod.py COMBINED.glb NEW_DIRECTORY [--levels-mm 2.5 8]

Points are only ever left out, never moved: every corner that stays keeps its place, picture coordinate, bone weights and
blend shapes exactly. Lids, lips and the edge between hair and head are protected. Each level is measured against the full
model, and the report says from which distance the difference is smaller than one pixel. Input stays as it is.
Copy tools/lod.gd into the Godot project to switch between the levels.
"""
import argparse
import hashlib
import heapq
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import refine
    from .hairstyle import binds, samples
else:
    import refine
    from hairstyle import binds, samples

require = refine.require
# Picture the levels are judged in: 1080 lines, 50 degrees from bottom to top.
LINES, FOV = 1080, 50
PIXELS = LINES/(2*np.tan(np.deg2rad(FOV/2)))        # pixels for one metre at a distance of one metre


def simplify(points, faces, wedge, limit, care, fixed):
    """Collapse edges onto existing points, cheapest first.

    points: welded positions. faces: triangles of welded points. wedge: the same corners as original vertices, which may
    differ across a texture seam. limit: allowed distance in metres. care: factor per point. Returns the wedges left."""
    faces,wedge = faces.copy(),wedge.copy()
    n = len(points)
    alive = (faces[:,0]!=faces[:,1])&(faces[:,1]!=faces[:,2])&(faces[:,2]!=faces[:,0])
    around = [set() for _ in range(n)]
    for i in np.flatnonzero(alive):
        for v in faces[i]:
            around[v].add(int(i))
    quad = np.zeros((n,4,4))
    weight = np.zeros(n)
    p = points[faces]
    normal = np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])
    area = np.linalg.norm(normal,axis=1)
    normal = normal/np.maximum(area,1e-20)[:,None]
    def add(ids, nrm, at, w):
        plane = np.concatenate((nrm,-(nrm*at).sum(1,keepdims=True)),axis=1)
        q = plane[:,:,None]*plane[:,None,:]*w[:,None,None]
        np.add.at(quad,ids,q)
        np.add.at(weight,ids,w)
    for k in range(3):
        add(faces[alive,k],normal[alive],p[alive,0],area[alive])
    # Open edges and texture seams get a wall, so that they keep their line.
    half = np.concatenate([faces[alive][:,[k,(k+1)%3]] for k in range(3)])
    side = np.concatenate([wedge[alive][:,[k,(k+1)%3]] for k in range(3)])
    owner = np.tile(np.flatnonzero(alive),3)
    order = np.argsort(half,axis=1)
    key,back,count = np.unique(np.take_along_axis(half,order,1),axis=0,return_inverse=True,return_counts=True)
    back = back.ravel()
    side = np.take_along_axis(side,order,1)
    first = np.full((len(key),2),-1)
    first[back] = side
    seam = np.zeros(len(key),bool)
    np.logical_or.at(seam,back,(first[back]!=side).any(1))
    wall = (count[back]!=2)|seam[back]
    a,b = points[half[wall,0]],points[half[wall,1]]
    out = np.cross(b-a,normal[owner[wall]])
    size = np.linalg.norm(out,axis=1)
    out /= np.maximum(size,1e-20)[:,None]
    for k in range(2):
        add(half[wall,k],out,a,size**2)
    rim = np.zeros(n,bool)
    rim[key[count!=2]] = True
    rims = {tuple(map(int,e)) for e in key[count!=2]}
    version = np.zeros(n,int)
    xh = np.column_stack((points,np.ones(n)))

    def cost(u, v):
        """Distance in metres that the surface around u would move, as the quadric estimates it."""
        w = weight[u]+weight[v]
        e = xh[v]@quad[u]@xh[v]
        return float(np.sqrt(max(e,0)/max(w,1e-20))*max(care[u],care[v]))

    heap = []
    def offer(u, v):
        for a,b in ((u,v),(v,u)):
            if not fixed[a]:
                c = cost(a,b)
                if c<=limit:
                    heapq.heappush(heap,(c,float(((points[a]-points[b])**2).sum()),a,b,int(version[a]),int(version[b])))
    for u,v in key:
        offer(int(u),int(v))
    while heap:
        _,_,u,v,vu,vv = heapq.heappop(heap)
        if version[u]!=vu or version[v]!=vv:
            continue
        fu = around[u]
        shared = fu&around[v]
        if not shared:
            continue
        if rim[u] and ((u,v) if u<v else (v,u)) not in rims:
            continue
        # The two ends may only have the corner points of the vanishing triangles in common.
        ring = lambda x: {int(i) for t in around[x] for i in faces[t]}-{u,v}
        third = {int(i) for t in shared for i in faces[t]}-{u,v}
        if ring(u)&ring(v)!=third:
            continue
        # Every texture side of u needs its counterpart at v.
        swap = {}
        good = True
        for t in shared:
            a,b = (int(wedge[t][faces[t]==x][0]) for x in (u,v))
            good &= swap.setdefault(a,b)==b
        rest = fu-shared
        for t in rest:
            good &= int(wedge[t][faces[t]==u][0]) in swap
        if not good or not rest:            # and no piece may vanish
            continue
        # No triangle may turn over or shrink to a line.
        if rest:
            r = np.fromiter(rest,int)
            before = points[faces[r]]
            after = points[np.where(faces[r]==u,v,faces[r])]
            na,nb = (np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]) for q in (before,after))
            la,lb = np.linalg.norm(na,axis=1),np.linalg.norm(nb,axis=1)
            longest = ((after-np.roll(after,1,axis=1))**2).sum(2).max(1)
            if ((na*nb).sum(1)<.5*la*lb).any() or (lb<.02*longest).any():
                continue
        for t in shared:
            alive[t] = False
            for x in faces[t]:
                around[x].discard(t)
        for t in rest:
            k = faces[t]==u
            wedge[t][k] = swap[int(wedge[t][k][0])]
            faces[t][k] = v
            around[v].add(t)
        around[u] = set()
        if rim[u]:
            for e in [e for e in ((min(u,x),max(u,x)) for x in ring(v)|third|{v}) if e in rims]:
                rims.discard(e)
                x = e[0] if e[1]==u else e[1]
                if x!=v:
                    rims.add((min(x,v),max(x,v)))
        quad[v] += quad[u]
        weight[v] += weight[u]
        care[v] = max(care[u],care[v])
        version[u] += 1
        version[v] += 1
        for x in {int(i) for t in around[v] for i in faces[t]}-{v}:
            offer(v,x)
    return wedge[alive]


def near(at, spots, radius):
    if not len(spots):
        return np.zeros(len(at),bool)
    from scipy.spatial import cKDTree
    return cKDTree(spots).query(at)[0]<radius


def distance(a, fa, b, fb):
    """How far each sample of surface a is from surface b."""
    from scipy.spatial import cKDTree
    p,q = samples(a,fa),b[fb].astype(float)
    # Closest of the nearest triangles, found through their samples.
    mids = np.concatenate([q.mean(1)]+[q[:,k] for k in range(3)]+[(q[:,k]+q[:,(k+1)%3])/2 for k in range(3)])
    tri = cKDTree(mids).query(p,k=12,workers=-1)[1]%len(fb)
    best = np.full(len(p),np.inf)
    for k in range(tri.shape[1]):
        best = np.minimum(best,to_triangle(p,q[tri[:,k]]))
    return p,best


def to_triangle(p, t):
    a,b,c = t[:,0],t[:,1],t[:,2]
    n = np.cross(b-a,c-a)
    l = np.linalg.norm(n,axis=1)
    n = n/np.maximum(l,1e-20)[:,None]
    h = ((p-a)*n).sum(1)
    inside = np.ones(len(p),bool)
    d = np.full(len(p),np.inf)
    for x,y in ((a,b),(b,c),(c,a)):
        e = y-x
        inside &= (np.cross(e,p-x)*n).sum(1)>=0
        s = (((p-x)*e).sum(1)/np.maximum((e*e).sum(1),1e-20)).clip(0,1)
        d = np.minimum(d,np.linalg.norm(p-x-s[:,None]*e,axis=1))
    return np.where(inside&(l>1e-20),np.abs(h),d)


def sensitive(model, parts, names, bind):
    """Points that matter most: around the eyes and the mouth."""
    head = bind[names.index("Head")][:3,3]
    eyes = [bind[names.index(n)][:3,3] for n in ("LeftEye","RightEye") if n in names]
    spots = np.array(eyes).reshape(-1,3)
    if len(eyes)==2:
        mid = (eyes[0]+eyes[1])/2
        apart = np.linalg.norm(eyes[0]-eyes[1])
        spots = np.concatenate((spots,[mid+[0,-.95*apart,.35*apart]]))
        return spots,.55*apart
    return spots,.03 if len(spots) else 0


def build(blob, levels=((.0025,"LOD1"),(.008,"LOD2"))):
    """(new bytes, report)"""
    from scipy.spatial import cKDTree
    first = refine.Model(blob,json_name(blob,0))
    doc = first.doc
    require(not any("_LOD" in n.get("name","") for n in doc["nodes"]),"This file already has lighter levels")
    parts = [n["name"] for n in doc["nodes"] if "mesh" in n]
    views = {n:refine.Model(blob,n) for n in parts}
    names,bind = binds(first)
    spots,radius = sensitive(first,parts,names,bind)
    # Where two parts touch, both keep their points, or a slit would open.
    open_points = {}
    for n,m in views.items():
        points,weld = np.unique(m.xyz,axis=0,return_inverse=True)
        weld = weld.ravel()
        f = weld[m.faces]
        e,c = np.unique(np.sort(np.concatenate([f[:,[k,(k+1)%3]] for k in range(3)]),axis=1),axis=0,return_counts=True)
        rim = np.unique(e[c!=2])
        open_points[n] = (points,weld,rim)
    report = dict(picture=dict(lines=LINES,vertical_degrees=FOV),levels={},visual_approval=False)
    report["full"] = {n:len(m.faces) for n,m in views.items()}
    source = views
    out = first
    for limit,suffix in levels:
        entry = dict(parts={},limit_mm=1000*limit)
        errors = {}
        for n,m in source.items():
            points,weld,rim = open_points[n]
            others = [open_points[o][0][open_points[o][2]] for o in parts if o!=n and len(open_points[o][2])]
            fixed = np.zeros(len(points),bool)
            if others and len(rim):
                fixed[rim] = cKDTree(np.concatenate(others)).query(points[rim])[0]<1e-6
            at = points.astype(float)
            face = near(at,spots,radius) if len(spots) else np.zeros(len(at),bool)
            care = np.where(face,3.,1.)
            # Blend shapes: what moves a lot must keep its points.
            for t in m.doc["meshes"][m.mesh]["primitives"][0].get("targets",[]):
                move = np.zeros(len(points))
                np.maximum.at(move,weld,np.linalg.norm(m.read(t["POSITION"],"VEC3"),axis=1))
                care = np.where(move>.0005,np.maximum(care,3.),care)
            left = simplify(at,weld[m.faces],m.faces,limit,care.copy(),fixed)
            require(len(left)>0,n+" vanished")
            ids,idx = np.unique(left,return_inverse=True)
            idx = idx.reshape(-1,3)
            attrs = {k:out.append_array(m.read(r,m.doc["accessors"][r]["type"],(5126,5121,5123))[ids],m.doc["accessors"][r]["type"],m.doc["accessors"][r]["componentType"],34962)
                     for k,r in m.attrs.items()}
            prim = dict(attributes=attrs,indices=out.append_array(idx.ravel().astype("<u4"),"SCALAR",5125,34963),material=m.prim["material"])
            old = m.doc["meshes"][m.mesh]
            if "targets" in m.prim:
                prim["targets"] = [{k:out.append_array(m.read(r,"VEC3")[ids],"VEC3",5126,34962) for k,r in t.items()} for t in m.prim["targets"]]
            doc["meshes"].append(dict({k:v for k,v in old.items() if k in ("weights","extras")},name=n+"_"+suffix,primitives=[prim]))
            home = next(i for i,x in enumerate(doc["nodes"]) if x.get("name")==n)
            node = doc["nodes"][home]
            doc["nodes"].append(dict({k:v for k,v in node.items() if k in ("skin","translation","rotation","scale")},name=n+"_"+suffix,mesh=len(doc["meshes"])-1))
            here = home
            # A blink or an open mouth goes on in the distance.
            for clip in doc.get("animations",[]):
                clip["channels"] += [dict(c,target=dict(c["target"],node=len(doc["nodes"])-1)) for c in clip["channels"]
                                     if c["target"].get("node")==home and c["target"]["path"]=="weights"]
            parent, = [x["children"] for x in doc["nodes"] if here in x.get("children",[])] or [s["nodes"] for s in doc["scenes"] if here in s["nodes"]]
            parent.append(len(doc["nodes"])-1)
            f = weld[m.faces]                    # a triangle that is only a line shows nothing
            solid = m.faces[(f[:,0]!=f[:,1])&(f[:,1]!=f[:,2])&(f[:,2]!=f[:,0])]
            a,da = distance(m.xyz,solid,m.xyz,left)
            b,db = distance(m.xyz,left,m.xyz,solid)
            p,d = np.concatenate((a,b)),np.concatenate((da,db))
            close = near(p,spots,radius) if len(spots) else np.zeros(len(p),bool)
            entry["parts"][n] = dict(triangles=len(left),kept_points=int(fixed.sum()),p99_mm=float(1000*np.quantile(d,.99)),worst_mm=float(1000*d.max()))
            errors[n] = (d,close)
        everything = np.concatenate([d for d,_ in errors.values()])
        eyes = np.concatenate([d[c] for d,c in errors.values()])
        entry["triangles"] = sum(p["triangles"] for p in entry["parts"].values())
        entry["p99_mm"] = float(1000*np.quantile(everything,.99))
        entry["eyes_and_mouth_p99_mm"] = float(1000*np.quantile(eyes,.99)) if len(eyes) else None
        # One pixel for the body, half a pixel for eyes and mouth.
        need = max(np.quantile(everything,.99)*PIXELS,2*np.quantile(eyes,.99)*PIXELS if len(eyes) else 0)
        entry["from_metres"] = float(np.ceil(10*need)/10)
        report["levels"][suffix] = entry
    order = [e["triangles"] for e in report["levels"].values()]
    require(all(a>1.15*b for a,b in zip([sum(report["full"].values())]+order,order)),"A level saves too little; the model is already light")
    for node in doc["nodes"]:
        part,_,level = node.get("name","").rpartition("_")
        if part in parts and level in report["levels"]:
            node["extras"] = dict(from_metres=report["levels"][level]["from_metres"])
    return out.encode(),report


def json_name(blob, mesh):
    n = int.from_bytes(blob[12:16],"little")
    return next(x["name"] for x in json.loads(blob[20:20+n])["nodes"] if x.get("mesh")==mesh)


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--levels-mm",type=float,nargs="+",default=[2.5,8],help="Allowed average error of each level; smooth characters made of separate pieces want about 0.5 1.5 5")
    args = parser.parse_args()
    try:
        require(not args.output.exists(),"Use a new output folder")
        blob = args.source.read_bytes()
        require(args.levels_mm==sorted(set(args.levels_mm)) and args.levels_mm[0]>0,"Give the levels from fine to coarse")
        out,report = build(blob,tuple((mm/1000,f"LOD{i}") for i,mm in enumerate(args.levels_mm,1)))
        report.update(source=hashlib.sha256(blob).hexdigest(),candidate=hashlib.sha256(out).hexdigest())
        args.output.mkdir(mode=0o700)
        (args.output/"lod-preview.glb").write_bytes(out)
        (args.output/"report.json").write_text(json.dumps(report,indent=2))
        print(json.dumps(report,indent=2))
    except (ValueError, KeyError, OSError, ImportError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
