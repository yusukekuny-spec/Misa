"""Change the clothes (or the hair) of a character made of separate pieces, and see which combinations work.

python3 tools/outfits.py list CHARACTER.glb
python3 tools/outfits.py wear CHARACTER.glb OTHER.glb NEW.glb [--take garment,body]
python3 tools/outfits.py table NEW.json --outfits A.glb B.glb --hair C.glb D.glb [--clips run-loop] [--limit-mm 6]
python3 tools/outfits.py fit OTHER_BODY.glb CHARACTER.glb NEW.glb

`wear` takes the clothes, and the skin below them, from OTHER.glb and leaves every other piece as it was, byte for byte.
Both must have the same skeleton. `table` puts every outfit together with every hairstyle and looks for places where hair
goes through clothes, also between frames. `fit` moves the clothes of CHARACTER.glb onto another body with the same points.
Pieces say what they are in their mesh's extras: {"misa": {"role": "garment"}}; tools/assemble.py writes this.
"""
import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path

import numpy as np

if __package__:
    from . import clipping, refine
    from .compose import body_name
    from .live_eyes import globals_of
    from .motion import Rig
else:
    import clipping
    import refine
    from compose import body_name
    from live_eyes import globals_of
    from motion import Rig

require = refine.require
ROLES = ("body","face","eye","mouth","hair","garment")


def pieces(blob):
    """Name -> role of every mesh, in file order."""
    d = refine.Model(blob,body_name(blob)).doc
    out = {}
    for n in d["nodes"]:
        if "mesh" in n:
            role = d["meshes"][n["mesh"]].get("extras",{}).get("misa",{}).get("role")
            require(role in ROLES,f"{n.get('name')} does not say what it is")
            require(n["name"] not in out,"Two pieces called "+n["name"])
            out[n["name"]] = role
    return out


def raw(model, index):
    a = model.doc["accessors"][index]
    size = {5121:1,5123:2,5125:4,5126:4}[a["componentType"]]*{"SCALAR":1,"VEC2":2,"VEC3":3,"VEC4":4,"MAT4":16}[a["type"]]*a["count"]
    require("sparse" not in a,"Unsupported accessor")
    v = model.doc["bufferViews"][a["bufferView"]]
    at = v.get("byteOffset",0)+a.get("byteOffset",0)
    return bytes(model.bin[at:at+size])


def material_images(material):
    """Every texture reference of a material, as the small dict that holds its index."""
    found = []
    def walk(x):
        if isinstance(x,dict):
            for k,v in x.items():
                if k.endswith("Texture") and isinstance(v,dict) and "index" in v:
                    found.append(v)
                walk(v)
    walk(material)
    return found


def fingerprint(blob):
    """A digest for each piece: shape, weights, face shapes, material and pictures. Independent of the file's order."""
    out = {}
    for name in pieces(blob):
        m = refine.Model(blob,name)
        d = m.doc
        h = hashlib.sha256()
        for k in sorted(m.attrs):
            h.update(k.encode()+raw(m,m.attrs[k]))
        h.update(raw(m,m.prim["indices"]))
        for t in m.prim.get("targets",[]):
            for k in sorted(t):
                h.update(k.encode()+raw(m,t[k]))
        mat = json.loads(json.dumps(d["materials"][m.prim["material"]]))
        for ref in material_images(mat):
            image = d["images"][d["textures"][ref.pop("index")]["source"]]
            v = d["bufferViews"][image["bufferView"]]
            h.update(bytes(m.bin[v.get("byteOffset",0):v.get("byteOffset",0)+v["byteLength"]]))
        h.update(json.dumps([mat,d["meshes"][m.mesh].get("extras")],sort_keys=True).encode())
        out[name] = h.hexdigest()
    return out


def skeleton(blob):
    """Bone names in skin order, parents, rest transforms and bind matrices."""
    m = refine.Model(blob,body_name(blob))
    d = m.doc
    skin, = d["skins"]
    names = [d["nodes"][j]["name"] for j in skin["joints"]]
    parent = {c:n.get("name") for n in d["nodes"] for c in n.get("children",[])}
    world = globals_of(d)
    return names,[parent.get(j) for j in skin["joints"]],np.stack([world[j] for j in skin["joints"]]),m.read(skin["inverseBindMatrices"],"MAT4").reshape(-1,4,4)


def same_skeleton(a, b, tolerance=1e-5):
    x,y = skeleton(a),skeleton(b)
    if x[0]!=y[0] or x[1]!=y[1]:
        only = sorted(set(x[0])^set(y[0]))
        return "different bones"+(": "+", ".join(only[:6]) if only else " in another order")
    for i,what in ((2,"rest pose"),(3,"bind pose")):
        gap = np.abs(x[i]-y[i]).max((1,2))
        if gap.max()>tolerance:
            return f"different {what} at {x[0][int(gap.argmax())]}"
    return None


def compact(model):
    """Drop data that nothing refers to, and write the rest in one order."""
    d = model.doc
    used,views = [],[]
    def keep(index):
        if index not in used:
            used.append(index)
        return used.index(index)
    for mesh in d["meshes"]:
        for p in mesh["primitives"]:
            p["attributes"] = {k:keep(v) for k,v in p["attributes"].items()}
            p["indices"] = keep(p["indices"])
            for t in p.get("targets",[]):
                t.update({k:keep(v) for k,v in t.items()})
    for s in d.get("skins",[]):
        s["inverseBindMatrices"] = keep(s["inverseBindMatrices"])
    for a in d.get("animations",[]):
        for s in a["samplers"]:
            s["input"],s["output"] = keep(s["input"]),keep(s["output"])
    # Materials, textures and images in the order of the meshes that use them.
    order = {k:[] for k in ("materials","textures","images")}
    def take(kind, index):
        if index not in order[kind]:
            order[kind].append(index)
        return order[kind].index(index)
    materials = d["materials"]
    for mesh in d["meshes"]:
        for p in mesh["primitives"]:
            fresh = p["material"] not in order["materials"]
            old = p["material"]
            p["material"] = take("materials",old)
            if fresh:
                for ref in material_images(materials[old]):
                    ref["index"] = take("textures",ref["index"])
    for t in order["textures"]:
        take("images",d["textures"][t]["source"])
    d["textures"] = [dict(d["textures"][t],source=order["images"].index(d["textures"][t]["source"])) for t in order["textures"]]
    d["materials"] = [materials[i] for i in order["materials"]]
    blob = bytearray()
    def store(view):
        blob.extend(bytes(-len(blob)%4))
        at = view.get("byteOffset",0)
        views.append(dict(view,byteOffset=len(blob)))
        blob.extend(model.bin[at:at+view["byteLength"]])
        return len(views)-1
    # Each accessor and picture gets a view of its own, as every Misa tool writes them.
    accessors = []
    for i in used:
        a = dict(d["accessors"][i])
        v = d["bufferViews"][a["bufferView"]]
        data = raw(model,i)
        blob.extend(bytes(-len(blob)%4))
        views.append(dict({k:x for k,x in v.items() if k=="target"},buffer=0,byteOffset=len(blob),byteLength=len(data)))
        blob.extend(data)
        a.pop("byteOffset",None)
        accessors.append(dict(a,bufferView=len(views)-1))
    d["images"] = [dict(d["images"][i],bufferView=store(d["bufferViews"][d["images"][i]["bufferView"]])) for i in order["images"]]
    d["accessors"],d["bufferViews"],model.bin = accessors,views,blob
    return refine.Model.encode(model)


def wear(character, other, take=("garment","body")):
    """The character with the pieces of these roles from another one. Returns the new file."""
    require(take and set(take)<=set(ROLES),"Roles are "+", ".join(ROLES))
    trouble = same_skeleton(character,other)
    require(trouble is None,f"These two do not share a skeleton: {trouble}")
    mine,theirs = pieces(character),pieces(other)
    m = refine.Model(character,body_name(character))
    s = refine.Model(other,body_name(other))
    d,e = m.doc,s.doc
    def bring(index):
        a = dict(e["accessors"][index])
        view = e["bufferViews"][a["bufferView"]]
        data = raw(s,index)
        m.bin = m.bin+bytes(-len(m.bin)%4)
        d["bufferViews"].append(dict({k:x for k,x in view.items() if k=="target"},buffer=0,byteOffset=len(m.bin),byteLength=len(data)))
        m.bin.extend(data)
        a.pop("byteOffset",None)
        d["accessors"].append(dict(a,bufferView=len(d["bufferViews"])-1))
        return len(d["accessors"])-1
    brought = {}
    def material(index):
        if index not in brought:
            mat = json.loads(json.dumps(e["materials"][index]))
            for ref in material_images(mat):
                t = dict(e["textures"][ref["index"]])
                image = dict(e["images"][t["source"]])
                v = e["bufferViews"][image["bufferView"]]
                m.bin = m.bin+bytes(-len(m.bin)%4)
                d["bufferViews"].append(dict(buffer=0,byteOffset=len(m.bin),byteLength=v["byteLength"]))
                m.bin.extend(s.bin[v.get("byteOffset",0):v.get("byteOffset",0)+v["byteLength"]])
                d["images"].append(dict(image,bufferView=len(d["bufferViews"])-1))
                d["textures"].append(dict(t,source=len(d["images"])-1))
                ref["index"] = len(d["textures"])-1
            d["materials"].append(mat)
            brought[index] = len(d["materials"])-1
        return brought[index]
    where = {n.get("name"):(i,n) for i,n in enumerate(e["nodes"])}
    coming = {}
    for name,role in theirs.items():
        if role in take:
            require(mine.get(name,role) in take,f"{name} is a {mine.get(name)} here and a {role} there")
            node = dict(where[name][1])
            mesh = json.loads(json.dumps(e["meshes"][node["mesh"]]))
            for p in mesh["primitives"]:
                p["attributes"] = {k:bring(v) for k,v in p["attributes"].items()}
                p["indices"] = bring(p["indices"])
                for t in p.get("targets",[]):
                    t.update({k:bring(v) for k,v in t.items()})
                p["material"] = material(p["material"])
            coming[name] = (node,mesh)
    # Same order as before by role, so that a swap there and back ends in the same file.
    old = {n["name"]:(i,n) for i,n in enumerate(d["nodes"]) if "mesh" in n}
    parent = next(n for n in d["nodes"] if m.node in n.get("children",[]))
    final = [(name,(dict(old[name][1]),d["meshes"][old[name][1]["mesh"]])) for name,role in mine.items() if role not in take]+list(coming.items())
    role = {**mine,**{n:theirs[n] for n in coming}}
    final.sort(key=lambda x:ROLES.index(role[x[0]]))
    gone = {i for i,_ in old.values()}
    keep = [i for i in range(len(d["nodes"])) if i not in gone]
    number = {i:k for k,i in enumerate(keep)}
    lost = {old[n][0]:n for n in old}
    place = {name:len(keep)+k for k,(name,_) in enumerate(final)}
    nodes = [dict(d["nodes"][i]) for i in keep]
    for n in nodes:
        if "children" in n:
            n["children"] = [number[c] for c in n["children"] if c in number]
    nodes[number[d["nodes"].index(parent)]]["children"] += list(place.values())
    meshes = []
    for name,(node,mesh) in final:
        meshes.append(mesh)
        nodes.append(dict(node,mesh=len(meshes)-1,skin=0))
    for clip in d.get("animations",[]):
        channels = []
        for c in clip["channels"]:
            i = c["target"]["node"]
            if i in number:
                channels.append(dict(c,target=dict(c["target"],node=number[i])))
            elif lost.get(i) in place and role[lost[i]] not in take:
                channels.append(dict(c,target=dict(c["target"],node=place[lost[i]])))
        clip["channels"] = channels
    for skin in d["skins"]:
        skin["joints"] = [number[j] for j in skin["joints"]]
        if "skeleton" in skin:
            skin["skeleton"] = number[skin["skeleton"]]
    for scene in d["scenes"]:
        scene["nodes"] = [number[i] for i in scene["nodes"] if i in number]
    d["nodes"],d["meshes"] = nodes,meshes
    return compact(m)


def untouched(before, after, take=("garment","body")):
    """What a swap changed although it should not have. Empty is good."""
    a,b,roles = fingerprint(before),fingerprint(after),pieces(before)
    bad = [n for n in a if roles[n] not in take and a[n]!=b.get(n)]
    if same_skeleton(before,after,0):
        bad.append("skeleton")
    return bad


def one_check(job):
    blob,h,g,clip,step,fps = job
    try:
        r = clipping.check(blob,h,g,clip,fps=fps,step=step)
    except ValueError as exc:
        if "Everything already" in str(exc):
            return dict(hair=h,garment=g,clip=clip,deepest_mm=None,note=str(exc))
        raise
    return dict(hair=h,garment=g,clip=clip,deepest_mm=round(r["worst_mm"],2),crossing_pairs=r["crossing_pairs"],
                only_between_frames=r["only_between_frames"],designed_pairs=r["designed_pairs"])


def hair_check(blob, clips, limit, step=.004, fps=15, run=map):
    """Hair through clothes, each garment against each hair piece, also between frames. `run` may be a pool's map."""
    roles = pieces(blob)
    rows = list(run(one_check,[(blob,h,g,c,step,fps) for g,r in roles.items() if r=="garment" for h,q in roles.items() if q=="hair" for c in clips]))
    worst = max((r["deepest_mm"] or 0 for r in rows),default=0)
    return dict(compatible=worst<=limit,worst_mm=worst,limit_mm=limit,checks=rows)


def table(outfits, hair, clips=None, limit=6., step=.004, fps=15, run=map):
    """Every outfit with every hairstyle. `outfits` and `hair` are {label: file bytes}."""
    rows = []
    for a,x in outfits.items():
        for b,y in hair.items():
            trouble = same_skeleton(x,y)
            if trouble:
                rows.append(dict(outfit=a,hair=b,compatible=False,reason=trouble))
                continue
            both = wear(y,x)
            back = wear(both,y)
            changed = untouched(y,both)+[n for n,v in fingerprint(y).items() if fingerprint(back).get(n)!=v]
            names = clips or [c["name"] for c in Rig(both).d["animations"] if not c["name"].startswith("face-")]
            row = hair_check(both,names,limit,step,fps,run)
            if changed:
                row.update(compatible=False,reason="the swap changed "+", ".join(sorted(set(changed))))
            elif not row["compatible"]:
                bad = max((r for r in row["checks"] if r["deepest_mm"]),key=lambda r:r["deepest_mm"])
                row["reason"] = f"{bad['hair']} goes {bad['deepest_mm']} mm into {bad['garment']} in {bad['clip']}"
            rows.append(dict(outfit=a,hair=b,**row))
    return rows


def attach(points, body, faces, near=16):
    """For each cloth point the closest place on the body: triangle, position in it, and the offset in its own frame."""
    from scipy.spatial import cKDTree
    k = cKDTree(body[faces].mean(1)).query(points,k=min(near,len(faces)))[1].reshape(len(points),-1)
    best = np.full(len(points),np.inf)
    tri = np.zeros(len(points),int)
    bary = np.zeros((len(points),3))
    for j in range(k.shape[1]):
        t = body[faces[k[:,j]]]
        a,e1,e2 = t[:,0],t[:,1]-t[:,0],t[:,2]-t[:,0]
        w = points-a
        d1,d2 = (e1*w).sum(1),(e2*w).sum(1)
        g,h,i = (e1*e1).sum(1),(e1*e2).sum(1),(e2*e2).sum(1)
        q = (g*i-h*h).clip(1e-20)
        y,z = ((i*d1-h*d2)/q).clip(0,1),((g*d2-h*d1)/q).clip(0,1)
        s = np.maximum(y+z,1)
        y,z = y/s,z/s
        gap = np.linalg.norm(w-y[:,None]*e1-z[:,None]*e2,axis=1)
        m = gap<best
        best[m],tri[m] = gap[m],k[m,j]
        bary[m] = np.column_stack((1-y-z,y,z))[m]
    return tri,bary


def frames(body, faces):
    """A smooth turning frame at every triangle corner: the averaged normal and two directions fixed to the triangle."""
    n = np.zeros(body.shape)
    c = np.cross(body[faces[:,1]]-body[faces[:,0]],body[faces[:,2]]-body[faces[:,0]])
    for i in range(3):
        np.add.at(n,faces[:,i],c)
    return n/np.linalg.norm(n,axis=1,keepdims=True).clip(1e-20)


def carry(points, body, faces, other):
    """Cloth points from one body to another one with the same points and triangles. Offsets keep their length."""
    require(body.shape==other.shape,"The two bodies do not have the same points")
    tri,bary = attach(points,body,faces)
    def frame(v):
        t = faces[tri]
        n = (frames(v,faces)[t]*bary[...,None]).sum(1)
        n /= np.linalg.norm(n,axis=1,keepdims=True)
        x = v[t[:,1]]-v[t[:,0]]
        x -= n*(x*n).sum(1)[:,None]
        x /= np.linalg.norm(x,axis=1,keepdims=True).clip(1e-12)
        return np.stack((x,np.cross(n,x),n),-1),(v[t]*bary[...,None]).sum(1)
    a,p = frame(body)
    b,q = frame(other)
    return q+np.einsum("nij,nj->ni",b,np.einsum("nji,nj->ni",a,points-p)),tri,bary


def fit_report(points, faces, moved, body, body_faces):
    """Ease (room between cloth and skin), points inside the skin, and how much the cloth was stretched."""
    tri,bary = attach(moved,body,body_faces)
    n = (frames(body,body_faces)[body_faces[tri]]*bary[...,None]).sum(1)
    away = ((moved-(body[body_faces[tri]]*bary[...,None]).sum(1))*n).sum(1)*1000
    e = np.unique(np.sort(np.concatenate((faces[:,:2],faces[:,1:],faces[:,[2,0]])),1),axis=0)
    was,now = (np.linalg.norm(x[e[:,0]]-x[e[:,1]],axis=1) for x in (points,moved))
    ok = was>1e-5
    ratio = now[ok]/was[ok]
    return dict(points=len(moved),ease_mm=dict(least=round(float(away.min()),2),median=round(float(np.median(away)),2),most=round(float(away.max()),2)),
                points_inside=int((away<-.05).sum()),stretch=dict(low=round(float(np.quantile(ratio,.01)),3),median=round(float(np.median(ratio)),3),high=round(float(np.quantile(ratio,.99)),3)))


def fit(target, source):
    """The source's clothes on the target's body. Both bodies need the same points; the target must be complete."""
    a,b = (refine.Model(x,body_name(x)) for x in (source,target))
    require(len(a.xyz)==len(b.xyz),"The two bodies do not have the same points")
    faces = b.faces if len(b.faces)>=len(a.faces) else a.faces
    old,new = a.xyz.astype(float),b.xyz.astype(float)
    # Points doubled at picture seams move as one.
    _,first,weld = np.unique(np.round(np.column_stack((old,new)),6),axis=0,return_index=True,return_inverse=True)
    f = weld.ravel()[faces]
    f = f[(f[:,0]!=f[:,1])&(f[:,1]!=f[:,2])&(f[:,0]!=f[:,2])]
    dressed = source
    out,report = None,{}
    for name in (n for n,r in pieces(source).items() if r=="garment"):
        g = refine.Model(dressed if out is None else out,name)
        x = g.xyz.astype(float)
        moved,_,_ = carry(x,old[first],f,new[first])
        report[name] = dict(fit_report(x,g.faces,moved,new[first],f),points_inside_before=fit_report(x,g.faces,x,old[first],f)["points_inside"])
        def swap(ref, array):
            g.doc["accessors"][ref] = dict(g.doc["accessors"][ref])
            return g.append_array(array.astype("<f4"),"VEC3",5126,34962)
        c = np.cross(moved[g.faces[:,1]]-moved[g.faces[:,0]],moved[g.faces[:,2]]-moved[g.faces[:,0]])
        _,same = np.unique(np.round(moved,6),axis=0,return_inverse=True)
        n = np.zeros((same.max()+1,3))
        for i in range(3):
            np.add.at(n,same.ravel()[g.faces[:,i]],c)
        n = n[same.ravel()]
        n /= np.linalg.norm(n,axis=1,keepdims=True).clip(1e-20)
        g.attrs["POSITION"],g.attrs["NORMAL"] = swap(g.attrs["POSITION"],moved),swap(g.attrs["NORMAL"],n)
        out = g.encode()
    require(out is not None,"No clothes to fit")
    # The clothes now sit where the target's skeleton is; give them its bind pose by wearing them there.
    m = refine.Model(out,body_name(out))
    t = refine.Model(target,body_name(target))
    s,q = m.doc["skins"][0],t.doc["skins"][0]
    require([m.doc["nodes"][j]["name"] for j in s["joints"]]==[t.doc["nodes"][j]["name"] for j in q["joints"]],"The two bodies do not have the same bones")
    where = {n["name"]:n for n in t.doc["nodes"]}
    for j in s["joints"]:
        node = m.doc["nodes"][j]
        for k in ("translation","rotation","scale"):
            node.pop(k,None)
            if k in where[node["name"]]:
                node[k] = where[node["name"]][k]
    s["inverseBindMatrices"] = m.append_array(t.read(q["inverseBindMatrices"],"MAT4"),"MAT4",5126)
    out = wear(target,m.encode(),take=("garment",))
    if len(a.faces)<len(b.faces):
        # The source leaves out skin that its clothes hide. The same skin goes here.
        m = refine.Model(out,body_name(out))
        m.prim["indices"] = m.append_array(a.faces.ravel().astype("<u4"),"SCALAR",5125,34963)
        out = compact(m)
    return out,report


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode",required=True)
    p = sub.add_parser("list")
    p.add_argument("character",type=Path)
    p = sub.add_parser("wear")
    for a in ("character","other","output"):
        p.add_argument(a,type=Path)
    p.add_argument("--take",default="garment,body",help="Roles that come from the other file; hair alone changes the hairstyle")
    p = sub.add_parser("table")
    p.add_argument("output",type=Path)
    p.add_argument("--outfits",nargs="+",type=Path,required=True)
    p.add_argument("--hair",nargs="+",type=Path,required=True)
    p.add_argument("--clips",nargs="+")
    p.add_argument("--limit-mm",type=float,default=6)
    p.add_argument("--step-mm",type=float,default=4)
    p = sub.add_parser("fit")
    for a in ("body","character","output"):
        p.add_argument(a,type=Path)
    args = parser.parse_args()
    try:
        if args.mode=="list":
            for n,r in pieces(args.character.read_bytes()).items():
                print(f"{r:8} {n}")
            return
        require(not args.output.exists(),"Choose a new file")
        if args.mode=="wear":
            before = args.character.read_bytes()
            take = tuple(args.take.split(","))
            after = wear(before,args.other.read_bytes(),take)
            bad = untouched(before,after,take)
            require(not bad,"The swap changed "+", ".join(bad))
            args.output.write_bytes(after)
            print("Unchanged: "+", ".join(n for n,r in pieces(before).items() if r not in take))
        elif args.mode=="table":
            with multiprocessing.Pool() as pool:
                rows = table({p.stem:p.read_bytes() for p in args.outfits},{p.stem:p.read_bytes() for p in args.hair},args.clips,args.limit_mm,args.step_mm/1000,run=pool.map)
            args.output.write_text(json.dumps(rows,indent=2))
            for r in rows:
                print(f"{'yes' if r['compatible'] else 'NO ':3} {r['outfit']} with {r['hair']}"+(": "+r["reason"] if "reason" in r else f": deepest {r['worst_mm']} mm"))
        else:
            out,report = fit(args.body.read_bytes(),args.character.read_bytes())
            args.output.write_bytes(out)
            print(json.dumps(report,indent=2))
    except (ValueError, KeyError, OSError, ImportError, StopIteration) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
