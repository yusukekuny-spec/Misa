"""Scalp under split hair, and another hairstyle on the same head. Works on copies made by tools/compose.py.

python3 tools/hairstyle.py scalp COMBINED.glb NEW_DIRECTORY
python3 tools/hairstyle.py swap WITH_SCALP.glb OTHER_COMBINED.glb NEW_DIRECTORY

The scalp is a guess: nobody has seen it. It joins what is visible of the head, stays under the hair, and is new geometry
with its own material. A swap checks everything first and writes a new file; the old style is the file you started from.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import refine, hair_sway
    from .live_eyes import add_mesh, add_material, vertex_normals
else:
    import refine
    import hair_sway
    from live_eyes import add_mesh, add_material, vertex_normals

require = refine.require


def ball(levels=5):
    """Points and triangles of an even unit sphere, outside facing out."""
    g = (1+5**.5)/2
    v = np.array([[-1,g,0],[1,g,0],[-1,-g,0],[1,-g,0],[0,-1,g],[0,1,g],[0,-1,-g],[0,1,-g],[g,0,-1],[g,0,1],[-g,0,-1],[-g,0,1]])
    f = np.array([[0,11,5],[0,5,1],[0,1,7],[0,7,10],[0,10,11],[1,5,9],[5,11,4],[11,10,2],[10,7,6],[7,1,8],
                  [3,9,4],[3,4,2],[3,2,6],[3,6,8],[3,8,9],[4,9,5],[2,4,11],[6,2,10],[8,6,7],[9,8,1]])
    v = v/np.linalg.norm(v[0])
    for _ in range(levels):
        e = np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1)
        e,back = np.unique(e,axis=0,return_inverse=True)
        a,b,c = (back.ravel().reshape(3,-1)+len(v))
        mid = v[e].mean(1)
        v = np.concatenate((v,mid/np.linalg.norm(mid,axis=1,keepdims=True)))
        f = np.concatenate([np.column_stack(t) for t in ((f[:,0],a,c),(f[:,1],b,a),(f[:,2],c,b),(a,b,c))])
    return v,f


def nearest_along(directions, points, centre, angle, inner=True):
    """Distance from the centre to the surface seen in each direction: the closest or furthest point in a narrow cone."""
    from scipy.spatial import cKDTree
    d = points-centre
    r = np.linalg.norm(d,axis=1)
    near = cKDTree(d/r[:,None]).query_ball_point(directions,2*np.sin(angle/2),workers=-1)
    pick = np.min if inner else np.max
    return np.array([pick(r[n]) if n else np.nan for n in near])


def samples(xyz, faces):
    p = xyz[faces].astype(float)
    return np.concatenate((p.reshape(-1,3),p.mean(1),*[(p[:,i]+p[:,(i+1)%3])/2 for i in range(3)]))


def binds(model):
    d = model.doc
    skin, = d["skins"]
    names = [d["nodes"][j].get("name") for j in skin["joints"]]
    inverse = model.read(skin["inverseBindMatrices"],"MAT4").reshape(-1,4,4).transpose(0,2,1).astype(float)
    return names,np.linalg.inv(inverse)


def skinning(model):
    j = model.read(model.attrs["JOINTS_0"],"VEC4",(5121,5123)).astype(int)
    w = model.read(model.attrs["WEIGHTS_0"],"VEC4").astype(float)
    return j,w/w.sum(1,keepdims=True)


def size_of(links, chosen):
    """For every chosen direction, the number of directions in its patch."""
    from scipy.sparse.csgraph import connected_components
    ids = np.flatnonzero(chosen)
    out = np.zeros(len(chosen),int)
    if len(ids):
        label = connected_components(links[ids][:,ids],directed=False)[1]
        out[ids] = np.bincount(label)[label]
    return out


def largest(links, chosen):
    size = size_of(links,chosen)
    return chosen&(size==size.max())


def nearest_filled(v, values, holes):
    from scipy.spatial import cKDTree
    ok = np.flatnonzero(np.isfinite(values))
    return values[ok[cKDTree(v[ok]).query(v[holes])[1]]]


def middle(skin, joint, tall):
    """Middle of the skull, measured from the face: the head joint can sit well in front or behind, and a tail is heavy."""
    band = skin[(skin[:,1]>joint[1]+.25*tall)&(skin[:,1]<joint[1]+.5*tall)&(np.linalg.norm(skin-joint,axis=1)<.8*tall)]
    require(len(band)>50,"No face found")
    front = np.quantile(band[:,2],.9)
    face = band[band[:,2]>front-.12*tall]
    return np.array([np.median(face[:,0]),joint[1]+.47*tall,front-.33*tall])


def body_of(blob):
    n = int.from_bytes(blob[12:16],"little")
    d = json.loads(blob[20:20+n])
    return next(x["name"] for x in d["nodes"] if x.get("mesh")==0)


def scalp(blob, hair="Hair"):
    """(new bytes, report)"""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import spsolve
    from scipy.spatial import cKDTree
    body,part = refine.Model(blob,body_of(blob)),refine.Model(blob,hair)
    require(not any(n.get("name")=="Scalp" for n in body.doc["nodes"]),"This character already has a scalp")
    names,bind = binds(body)
    head = names.index("Head")
    joint = bind[head][:3,3]
    _,tall = hair_sway.skull(part.xyz.astype(float),joint)
    centre = middle(body.xyz.astype(float),joint,tall)
    others = [refine.Model(blob,x["name"]) for x in body.doc["nodes"] if "mesh" in x and x["name"]!=hair]
    skin = np.concatenate([samples(m.xyz,m.faces) for m in others])      # eyes and lids fill the holes in the face
    skin = skin[(skin[:,1]>joint[1]-.02)&(np.linalg.norm(skin-centre,axis=1)<.8*tall)]
    over = samples(part.xyz,part.faces)
    over = over[np.linalg.norm(over-centre,axis=1)<1.1*tall]
    require(len(skin)>500 and len(over)>500,"No head found")
    v,f = ball()
    cone = np.deg2rad(2.2)
    n = len(v)
    e = np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
    links = coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(n,n)).tocsr()
    links = ((links+links.T)>0).astype(float)
    known = nearest_along(v,skin,centre,cone,inner=False)
    # Crumbs of skin between hair are not the head, and small gaps in the face are not hair.
    seen = np.isfinite(known)
    seen &= largest(links,seen)|(size_of(links,seen)>n//100)
    seen |= ~largest(links,~seen)
    known[~seen] = np.nan
    holes = seen&~np.isfinite(known)
    known[holes] = nearest_filled(v,known,holes)
    require(.1<seen.mean()<.95,"Too little or too much of the head is visible")
    lid = nearest_along(v,over,centre,cone)
    # Smooth continuation of the visible head, drawn weakly towards an ellipsoid through it.
    a = v[seen]**2
    fit = np.linalg.lstsq(np.concatenate((a,np.eye(3)*30)),np.concatenate((1/known[seen]**2,np.full(3,30/np.median(known[seen])**2))),rcond=None)[0]
    prior = 1/np.sqrt((v**2@fit).clip(1/(.75*tall)**2,1/(.3*tall)**2))
    lap = diags(1/np.asarray(links.sum(1)).ravel())@links-diags(np.ones(n))
    deep = np.where(np.isfinite(lid),np.minimum(lid-.02,np.nanmedian(lid[~seen])-.01),0)      # a skull does not lie far below close hair
    limit = np.where(np.isfinite(lid),lid-.004,np.inf)
    hold,goal = np.where(seen,10.,1e-4),np.where(seen,known,prior)
    for _ in range(6):
        r = spsolve((lap.T@lap+diags(hold)).tocsc(),hold*goal)
        push,lift = ~seen&(r>limit),~seen&(r<deep)
        if not (push&(r>limit+2e-4)).any() and not (lift&(r<deep-2e-4)).any():
            break
        # Where it would come through the hair, hold it just below.
        hold,goal = np.where(push|lift,1.,hold),np.where(push,limit,np.where(lift,deep,goal))
    r = np.where(seen,known,np.minimum(r,limit))
    require((r>.2*tall).all(),"The hair leaves no room for a head")
    at = centre+v*r[:,None]
    # Everything unseen above the neck, and a rim that slips under the skin.
    hidden = ~seen&(at[:,1]>joint[1]-.005)
    grown = hidden.copy()
    for _ in range(2):
        grown |= np.asarray(links@grown.astype(float)).ravel()>0
    at[seen] = centre+v[seen]*(r[seen,None]-.0025)
    use = grown[f].all(1)&hidden[f].any(1)
    ids,idx = np.unique(f[use],return_inverse=True)
    idx = idx.reshape(-1,3)
    p = at[ids]
    j,w = skinning(body)
    gap,near = cKDTree(body.xyz.astype(float)).query(p)
    follow = np.exp(-(gap/.012)**2)
    dense = np.zeros((len(p),max(4,len(names))))
    for k in range(4):
        np.add.at(dense,(np.arange(len(p)),j[near,k]),w[near,k]*follow)
    dense[:,head] += 1-follow
    order = np.argsort(-dense,axis=1)[:,:4]
    ww = np.take_along_axis(dense,order,axis=1)
    pixels,uv = refine.texture(part)
    tone = np.median(pixels[(uv[:,1]*len(pixels)).astype(int).clip(0,len(pixels)-1),(uv[:,0]*pixels.shape[1]).astype(int).clip(0,pixels.shape[1]-1)][:,:3],axis=0)
    linear = ((tone/255*.8)**2.2).tolist()
    d = body.doc
    d["materials"].append(dict(name="Scalp",pbrMetallicRoughness=dict(baseColorFactor=[*linear,1.],metallicFactor=0.,roughnessFactor=.9),doubleSided=True))
    add_mesh(body,"Scalp",(p,vertex_normals(p,idx),np.zeros((len(p),2)),idx),len(d["materials"])-1,order,ww/ww.sum(1,keepdims=True))
    # How far the visible rim of the head is from the new surface.
    edge = np.sort(np.concatenate([body.faces[:,[0,1]],body.faces[:,[1,2]],body.faces[:,[2,0]]]),axis=1)
    _,weld = np.unique(body.xyz,axis=0,return_inverse=True)
    pairs,first,count = np.unique(np.sort(weld.ravel()[edge],axis=1),axis=0,return_index=True,return_counts=True)
    rim = body.xyz[edge[first[count==1]]].astype(float).mean(1)
    rim = rim[(rim[:,1]>joint[1]+.01)&(np.linalg.norm(rim-centre,axis=1)<.8*tall)]
    beside = [samples(m.xyz,m.faces) for m in others[1:]]
    if beside and len(rim):
        rim = rim[cKDTree(np.concatenate(beside)).query(rim)[0]>.012]
    away = cKDTree(samples(p,idx)).query(rim)[0] if len(rim) else np.zeros(1)
    clear = lid[ids]-np.linalg.norm(p-centre,axis=1)
    report = dict(points=len(p),triangles=len(idx),covered_share=float(hidden.mean()),through_the_hair=int((clear[np.isfinite(clear)]<0).sum()),
                  rim_gap_mm=dict(median=float(1000*np.median(away)),p95=float(1000*np.quantile(away,.95)),worst=float(1000*away.max())),
                  guessed=True,visual_approval=False)
    return body.encode(),report


def register(source, target, start, trim=.8):
    """Lay one face on the other: (scale, turn, shift, error in metres), so that target = scale*source@turn.T+shift."""
    from scipy.spatial import cKDTree
    tree = cKDTree(target)
    best = None
    for yaw in np.deg2rad((-25,0,25)):       # the heads may have been made looking slightly aside
        turn = np.array([[np.cos(yaw),0,np.sin(yaw)],[0,1,0],[-np.sin(yaw),0,np.cos(yaw)]])
        s,t = 1.,start[1]-turn@start[0]
        for _ in range(80):
            d,i = tree.query(s*source@turn.T+t)
            ok = d<=np.quantile(d,trim)
            a,b = source[ok],target[i[ok]]
            ma,mb = a.mean(0),b.mean(0)
            u,_,vt = np.linalg.svd((a-ma).T@(b-mb))
            turn = vt.T@np.diag([1,1,np.sign(np.linalg.det(vt.T@u.T))])@u.T
            s = float((((a-ma)@turn.T*(b-mb)).sum()/((a-ma)**2).sum()).clip(.9,1.1))
            t = mb-s*turn@ma
        error = float(np.quantile(tree.query(s*source@turn.T+t)[0],trim))
        if best is None or error<best[3]:
            best = s,turn,t,error
    return best


def face_points(blob):
    """(points of the face, middle of the skull)"""
    m = refine.Model(blob,body_of(blob))
    names,bind = binds(m)
    joint = bind[names.index("Head")][:3,3]
    x = m.xyz.astype(float)
    tall = hair_sway.skull(refine.Model(blob,"Hair").xyz.astype(float),joint)[1]
    centre = middle(x,joint,tall)
    keep = (x[:,1]>joint[1]+.1*tall)&(x[:,1]<joint[1]+.6*tall)&(x[:,2]>centre[2]+.12*tall)&(np.linalg.norm(x-centre,axis=1)<.6*tall)
    require(keep.sum()>200,"No face found")
    return x[keep],centre


def swap(blob, other, hair="Hair"):
    """The hair of `other` on the character of `blob`: (new bytes, report)."""
    from scipy.sparse import coo_matrix
    ours,theirs = refine.Model(blob,hair),refine.Model(other,hair)
    require(any(n.get("name")=="Scalp" for n in ours.doc["nodes"]),"Make a scalp first, or the head shows holes")
    names,bind = binds(ours)
    donor_names,donor_bind = binds(theirs)
    require(not any(n and n.startswith(hair+"_") for n in names+donor_names),"Swap first, then add swinging bones")
    (a,middle_a),(b,middle_b) = face_points(other),face_points(blob)
    scale,turn,shift,error = register(a,b,(middle_a,middle_b))
    angle = float(np.degrees(np.arccos(((np.trace(turn)-1)/2).clip(-1,1))))
    require(error<.006,f"The two faces differ by {1000*error:.1f} mm. This hair was made for another head")
    require(angle<35,f"The faces only match after turning {angle:.0f} degrees")
    j,w = skinning(theirs)
    used = {donor_names[k] for k in np.unique(j[w>0])}
    require(used<=set(names),"The skeletons differ: "+", ".join(sorted(used-set(names))))
    # A colour selection may have taken dark clothes along. Keep what sits on the skull and the loose tail.
    head = donor_names.index("Head")
    joint = donor_bind[head][:3,3]
    points,weld = np.unique(theirs.xyz,axis=0,return_inverse=True)
    weld,points = weld.ravel(),points.astype(float)
    centre,tall = hair_sway.skull(points,joint)
    keep = np.linalg.norm(points-middle_a,axis=1)<.75*tall
    try:
        keep |= hair_sway.tail(points,weld[theirs.faces],centre,.47*tall,joint[1])[0]
    except ValueError:
        pass                      # short hair has no tail
    # A patch left between the two belongs to the hair as well, unless it hangs below the neck.
    w3 = weld[theirs.faces]
    around = coo_matrix((np.ones(w3.size),(w3.ravel(),np.roll(w3,-1,axis=1).ravel())),shape=(len(points),)*2).tocsr()
    around = around+around.T
    left = ~keep
    low = left&(points[:,1]<joint[1]-.1*tall)
    for _ in range(len(points)):
        more = left&(low|(around@low.astype(float)>0))
        if (more==low).all():
            break
        low = more
    keep |= left&~low&(np.linalg.norm(points-middle_a,axis=1)<1.5*tall)
    faces = theirs.faces[keep[weld[theirs.faces]].all(1)]
    ids,idx = np.unique(faces,return_inverse=True)
    require(len(faces)>200,"No hair found on the other character")
    where = np.array([names.index(n) if n in names else 0 for n in donor_names])
    d = ours.doc
    prim = d["meshes"][ours.mesh]["primitives"][0]
    source = theirs.doc
    # Material with its pictures, copied byte for byte.
    material = copy.deepcopy(source["materials"][theirs.prim["material"]])
    def bring(value):
        if isinstance(value,dict):
            for k,v in value.items():
                if k.endswith("Texture") and isinstance(v,dict) and "index" in v:
                    image = source["images"][source["textures"][v["index"]]["source"]]
                    view = source["bufferViews"][image["bufferView"]]
                    data = bytes(theirs.bin[view.get("byteOffset",0):view.get("byteOffset",0)+view["byteLength"]])
                    ours.bin = ours.bin+bytes(-len(ours.bin)%4)
                    d["bufferViews"].append(dict(buffer=0,byteOffset=len(ours.bin),byteLength=len(data)))
                    ours.bin.extend(data)
                    d["images"].append(dict(mimeType=image["mimeType"],bufferView=len(d["bufferViews"])-1))
                    d["textures"].append(dict(source=len(d["images"])-1))
                    v["index"] = len(d["textures"])-1
                else:
                    bring(v)
    bring(material)
    material["name"] = "Hair from "+hashlib.sha256(other).hexdigest()[:8]
    d["materials"].append(material)
    attrs = {}
    for k,ref in theirs.attrs.items():
        a = source["accessors"][ref]
        data = theirs.read(ref,a["type"],(5126,5121,5123))[ids]
        if k=="POSITION":
            data = (scale*data@turn.T+shift).astype("<f4")
        if k in ("NORMAL","TANGENT"):
            data = np.column_stack((data[:,:3]@turn.T,data[:,3:])).astype("<f4")
        if k=="JOINTS_0":
            data = where[data].astype("u1" if a["componentType"]==5121 else "<u2")
            data[theirs.read(theirs.attrs["WEIGHTS_0"],"VEC4")[ids]==0] = 0
        attrs[k] = ours.append_array(data,a["type"],a["componentType"],34962)
    prim.clear()
    prim.update(attributes=attrs,indices=ours.append_array(idx.ravel().astype("<u4"),"SCALAR",5125,34963),material=len(d["materials"])-1)
    d["meshes"][ours.mesh].pop("weights",None)
    d["meshes"][ours.mesh].pop("extras",None)
    # The scalp was fitted under the old hair. Draw it in where the new hair lies closer.
    cap = refine.Model(blob,"Scalp")
    middle_of = middle_b
    new = samples(theirs.xyz[ids].astype(float)*scale@turn.T+shift,idx.reshape(-1,3))
    away = cap.xyz-middle_of
    r = np.linalg.norm(away,axis=1)
    lid = nearest_along(away/r[:,None],new[np.linalg.norm(new-middle_of,axis=1)<1.5*r.max()],middle_of,np.deg2rad(2.2))
    pull = np.where(np.isfinite(lid),(r-lid+.004).clip(0,.03),0)
    links = coo_matrix((np.ones(cap.faces.size),(cap.faces.ravel(),np.roll(cap.faces,-1,axis=1).ravel())),shape=(len(r),)*2).tocsr()
    links = links+links.T
    soft = pull
    for _ in range(12):
        soft = np.maximum(pull,links@soft/np.asarray(links.sum(1)).ravel().clip(1))
    at = middle_of+away*(1-soft/r)[:,None]
    under = ours.doc["meshes"][cap.mesh]["primitives"][0]["attributes"]
    under["POSITION"] = ours.append_array(at.astype("<f4"),"VEC3",5126,34962)
    under["NORMAL"] = ours.append_array(vertex_normals(at,cap.faces).astype("<f4"),"VEC3",5126,34962)
    out = ours.encode()
    # The rest of the character must be what it was.
    for name in [n["name"] for n in d["nodes"] if "mesh" in n and n["name"] not in (hair,"Scalp")]:
        a,b = refine.Model(blob,name),refine.Model(out,name)
        require(np.array_equal(a.faces,b.faces) and all(np.array_equal(*(m.read(m.attrs[k],m.doc["accessors"][m.attrs[k]]["type"],(5126,5121,5123)) for m in (a,b))) for k in a.attrs),
                name+" changed")
    report = dict(scale=scale,turned_degrees=angle,shift_m=shift.tolist(),faces_apart_mm=1000*error,triangles=len(idx)//3,scalp_drawn_in_mm=float(1000*soft.max()),scalp_uncovered=float((~np.isfinite(lid)).mean()),left_out=int(len(theirs.faces)-len(faces)),
                  recipient=hashlib.sha256(blob).hexdigest(),donor=hashlib.sha256(other).hexdigest(),visual_approval=False)
    return out,report


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode",required=True)
    for name,files in (("scalp",("source",)),("swap",("source","other"))):
        p = sub.add_parser(name)
        for f in (*files,"output"):
            p.add_argument(f,type=Path)
        p.add_argument("--part",default="Hair")
    args = parser.parse_args()
    try:
        require(not args.output.exists(),"Use a new output folder")
        blob = args.source.read_bytes()
        out,report = scalp(blob,args.part) if args.mode=="scalp" else swap(blob,args.other.read_bytes(),args.part)
        report.update(source=hashlib.sha256(blob).hexdigest(),candidate=hashlib.sha256(out).hexdigest())
        args.output.mkdir(mode=0o700)
        (args.output/f"{args.mode}-preview.glb").write_bytes(out)
        (args.output/"report.json").write_text(json.dumps(report,indent=2))
        print(json.dumps(report,indent=2))
    except (ValueError, KeyError, OSError, ImportError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
