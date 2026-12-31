"""Put the reviewed face, eyes and hair layers on one copy of a character, and measure what happens where they meet.

python3 tools/compose.py ASSET NEW_DIRECTORY [--paint FACE_PAINT_DIR] [--eyes EYES_DIR] [--hair PROPOSAL.json]

Leaving a layer out is how it is taken back: every candidate is built again from the untouched rig, never by editing the
previous candidate. The original file is only read. Samples of poses cannot prove what happens between them.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from tools import refine
from tools.refine import Model, require

CORNERS = ("POSITION","NORMAL","TANGENT","TEXCOORD_0","JOINTS_0","WEIGHTS_0")
BALLS = ("LeftEye","RightEye")


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def body_name(blob):
    """The rig's own mesh is always the first one."""
    n, = struct.unpack_from("<I",blob,12)
    d = json.loads(blob[20:20+n])
    return next(node["name"] for node in d["nodes"] if node.get("mesh")==0)


def corners(model, faces=None):
    """Every attribute at every triangle corner, by name."""
    faces = model.faces if faces is None else faces
    out = {}
    for k in CORNERS:
        if k in model.attrs:
            a = model.doc["accessors"][model.attrs[k]]
            out[k] = model.read(model.attrs[k],a["type"],(5126,5121,5123))[faces]
    return out


def keys(faces):
    return np.ascontiguousarray(faces.astype("<u4")).view("V12").ravel()


def split(blob, original, plan):
    """Hair as its own mesh. The plan counts the original's triangles; the eyes may have cut some of them."""
    model = Model(blob,body_name(blob))
    require(plan["source_sha256"]==original.digest,"The hair plan belongs to another rig")
    require(np.array_equal(model.xyz,original.xyz),"The body's points changed")
    order = {k.tobytes():i for i,k in enumerate(keys(model.faces))}
    parts,lost = {},{}
    old = keys(original.faces)
    for name,ids in plan["parts"].items():
        ids = np.asarray(ids)
        require(ids.dtype.kind in "iu" and len(ids) and ids.min()>=0 and ids.max()<len(old),"Bad hair plan")
        found = [order.get(k.tobytes()) for k in old[ids]]
        parts[name] = [i for i in found if i is not None]
        lost[name] = found.count(None)
    report = refine.separate(model,dict(source_sha256=model.digest,parts=parts))["parts"]
    for name,n in lost.items():
        report[name]["cut_by_eyes"] = n
    return model.encode(),report


def carried_over(original, blob, hair):
    """Compare every surviving corner of the original with its copy. Order inside a part is kept, so nothing is matched by eye."""
    want = corners(original)
    parts = [Model(blob,name) for name in [body_name(blob),*hair]]
    got = [corners(m) for m in parts]
    require(all(set(g)>=set(want) for g in got),"A part lost an attribute")
    added = sorted(set(got[0])-set(want))
    joined = {k:np.concatenate([g[k] for g in got]) for k in want}
    def rows(c, names):
        return [r.tobytes() for r in np.concatenate([np.ascontiguousarray(c[k]).view("u1").reshape(len(c[k]),-1) for k in names],axis=1)]
    shape = [k for k in want if k not in ("JOINTS_0","WEIGHTS_0")]
    known = set(rows(want,shape))
    skin = set(rows(want,want))
    return dict(original_triangles=len(original.faces),kept=len(joined["POSITION"]),changed=sum(r not in known for r in rows(joined,shape)),
                other_weights=sum(r not in skin for r in rows(joined,want)),attributes=list(want),added=added)


def add_turns(model):
    """A copy of the skeleton with two more clips: the head turning 50 degrees and nodding 25, beyond what the clips do."""
    from scipy.spatial.transform import Rotation
    m = copy.copy(model)
    m.doc,m.bin = copy.deepcopy(model.doc),bytearray(model.bin)
    d = m.doc
    skin, = d["skins"]
    head = next(j for j in skin["joints"] if d["nodes"][j].get("name")=="Head")
    parent = {c:i for i,n in enumerate(d["nodes"]) for c in n.get("children",[])}
    up = Rotation.identity()
    i = head
    while i in parent:
        i = parent[i]
        up = Rotation.from_quat(d["nodes"][i].get("rotation",[0,0,0,1]))*up
    rest = Rotation.from_quat(d["nodes"][head].get("rotation",[0,0,0,1]))
    t = m.append_array(np.linspace(0,1,9).astype("<f4")[:,None],"SCALAR",5126)
    for name,axis,most in (("check-turn",[0,1,0],50),("check-nod",[1,0,0],25)):
        q = [(up.inv()*Rotation.from_rotvec(np.array(axis)*np.deg2rad(a))*up*rest).as_quat() for a in most*np.sin(np.linspace(0,2*np.pi,9))]
        out = m.append_array(np.array(q,"<f4"),"VEC4",5126)
        d.setdefault("animations",[]).append(dict(name=name,channels=[dict(sampler=0,target=dict(node=head,path="rotation"))],
                                                  samplers=[dict(input=t,output=out,interpolation="LINEAR")]))
    return m


class Skinned:
    def __init__(self, blob, name, morph=()):
        m = Model(blob,name)
        self.rest,self.faces = m.xyz.astype(float),m.faces
        self.joints = m.read(m.attrs["JOINTS_0"],"VEC4",(5121,5123)).astype(int)
        w = m.read(m.attrs["WEIGHTS_0"],"VEC4").astype(float)
        self.weights = w/w.sum(1,keepdims=True)
        self.targets = [m.read(t["POSITION"],"VEC3").astype(float) for t in m.prim.get("targets",[])]

    def at(self, bones, ids=slice(None), blink=0.):
        p = self.rest[ids]+(blink*sum(t[ids] for t in self.targets) if self.targets else 0)
        p = np.column_stack((p,np.ones(len(p))))
        return np.einsum("vj,vjab,vb->va",self.weights[ids],bones[self.joints[ids]],p,optimize=True)


def crossings(a, b):
    """How many triangles of `a` a triangle of `b` cuts (edge against face, both ways)."""
    from scipy.spatial import cKDTree
    if not len(a) or not len(b):
        return 0
    ca,cb = a.mean(1),b.mean(1)
    ra,rb = np.linalg.norm(a-ca[:,None],axis=2).max(1),np.linalg.norm(b-cb[:,None],axis=2).max(1)
    near = cKDTree(cb).query_ball_point(ca,ra+rb.max())
    i = np.repeat(np.arange(len(a)),[len(n) for n in near])
    if not len(i):
        return 0
    j = np.concatenate([np.array(n,int) for n in near if n])
    ok = np.linalg.norm(ca[i]-cb[j],axis=1)<=ra[i]+rb[j]
    i,j = i[ok],j[ok]
    def cuts(t, e):
        n = np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
        hit = np.zeros(len(t),bool)
        for k in range(3):
            p,q = e[:,k],e[:,(k+1)%3]
            u,v = ((p-t[:,0])*n).sum(1),((q-t[:,0])*n).sum(1)
            with np.errstate(divide="ignore",invalid="ignore"):
                x = p+(q-p)*(u/(u-v))[:,None]
            side = np.stack([(np.cross(t[:,(m+1)%3]-t[:,m],x-t[:,m])*n).sum(1) for m in range(3)])
            hit |= (u*v<0)&(side>0).all(0)
        return hit
    return len(np.unique(i[cuts(a[i],b[j])|cuts(b[j],a[i])]))


def worst(store, name, value, clip, time, **more):
    store = store.setdefault("head turned further" if clip.startswith("check-") else "the character's clips",{})
    if name not in store or value>store[name]["worst"]:
        store[name] = dict(worst=float(value),clip=clip,time=round(float(time),4),**more)


def motion(blob, hair, eyes, radius=None):
    """Worst sample of everything that could open, slide or touch, over all clips plus a turn and a nod of the head."""
    from scipy.spatial import cKDTree
    base = add_turns(Model(blob,body_name(blob)))
    d = base.doc
    names = [d["nodes"][j].get("name") for j in d["skins"][0]["joints"]]
    require("Head" in names,"No bone called Head")
    head = names.index("Head")
    inv = base.read(d["skins"][0]["inverseBindMatrices"],"MAT4").reshape(-1,4,4).transpose(0,2,1)
    bind = np.linalg.inv(inv)
    body = Skinned(blob,body_name(blob))
    bodies = cKDTree(body.rest)
    out,poses = {},0
    seams = {}
    for name in hair:
        part = Skinned(blob,name)
        gap,at = bodies.query(part.rest)
        ids = np.flatnonzero(gap==0)
        # A strand that grows from the head has to follow it; one that lies on a shoulder does not.
        top = part.rest[ids][:,1]>bind[head,1,3]
        seams[name] = (part,ids[top],at[ids[top]],ids,at[ids])
    neck = [i for i,n in enumerate(names) if n and n.lower().startswith("neck")]
    low = bind[neck[0],1,3] if neck else bind[head,1,3]-.06
    edges = np.unique(np.sort(np.concatenate([body.faces[:,[0,1]],body.faces[:,[1,2]],body.faces[:,[2,0]]]),axis=1),axis=0)
    y = body.rest[edges].mean(1)[:,1]
    edges = edges[(y>low-.02)&(y<bind[head,1,3]+.02)]
    length = refine.lengths(body.rest,edges)
    edges,length = edges[length>5e-4],length[length>5e-4]
    if eyes:
        lids = Skinned(blob,"Lids")
        rim_gap,rim_at = bodies.query(lids.rest)
        rim = np.flatnonzero(rim_gap<.003)
        balls = [Skinned(blob,b+"ball") for b in BALLS]
        centre = {b:bind[names.index(b)] for b in BALLS}
        side = {b:cKDTree(np.array([centre[c][:3,3] for c in BALLS])).query(lids.rest)[1]==i for i,b in enumerate(BALLS)}
        # The inner edge of a lid is tucked under the ball's surface on purpose and never seen.
        for b in BALLS:
            side[b] &= np.linalg.norm(lids.rest-centre[b][:3,3],axis=1)>radius[b]-1e-4
    for clip,times,matrices in refine.frames(base):
        for time,bones in zip(times,matrices):
            poses += 1
            back = np.linalg.inv(np.vstack((bones[head],[0,0,0,1])))
            for name,(part,ids,at,every,every_at) in seams.items():
                if len(every):
                    g = np.linalg.norm(part.at(bones,every)-body.at(bones,every_at),axis=1)
                    k = g.argmax()
                    worst(out,f"{name}: gap at the cut, mm",1000*g[k],clip,time,at=part.rest[every[k]].round(4).tolist())
                if len(ids):
                    p = part.at(bones,ids)
                    slide = np.linalg.norm(p@back[:3,:3].T+back[:3,3]-part.rest[ids],axis=1)
                    k = slide.argmax()
                    worst(out,f"{name}: roots sliding on the head, mm",1000*slide[k],clip,time,at=part.rest[ids[k]].round(4).tolist(),
                          p95=round(float(1000*np.percentile(slide,95)),3),bones=sorted({names[j] for j,w in zip(part.joints[ids[k]],part.weights[ids[k]]) if w>0}))
            if len(edges):
                p = body.at(bones,edges.ravel()).reshape(-1,2,3)
                r = np.linalg.norm(p[:,0]-p[:,1],axis=1)/length
                k = r.argmax()
                worst(out,"neck: longest edge stretch, times",r[k],clip,time,at=body.rest[edges[k,0]].round(4).tolist())
            if eyes:
                g = abs(np.linalg.norm(lids.at(bones,rim)-body.at(bones,rim_at[rim]),axis=1)-rim_gap[rim])
                worst(out,"lids: change of the distance to the skin under the rim, mm",1000*g.max(),clip,time)
                for b,ball in zip(BALLS,balls):
                    j = names.index(b)
                    into = np.linalg.inv(np.vstack((bones[j],[0,0,0,1])))
                    for blink in (0.,.5,1.):
                        ids = np.flatnonzero(side[b])
                        f = lids.faces[side[b][lids.faces].all(1)]
                        q = lids.at(bones,blink=blink)
                        q = np.concatenate((q[ids],q[f].mean(1)))@into[:3,:3].T+into[:3,3]-centre[b][:3,3]
                        depth = radius[b]-np.linalg.norm(q,axis=1)
                        # Only the part in front of the trimmed ball can touch it.
                        reach = np.linalg.norm(ball.rest-centre[b][:3,3],axis=1).max()
                        front = (ball.rest-centre[b][:3,3]).mean(0)
                        front /= np.linalg.norm(front)
                        edge = ((ball.rest-centre[b][:3,3])@front).min()
                        worst(out,f"{b}: how deep the lids enter the ball, mm",1000*(depth+reach-radius[b])[q@front>edge].max(initial=-radius[b]),clip,time,blink=blink)
    contact = {}
    if eyes and hair:
        still = np.tile(np.eye(4)[:3],(len(names),1,1))
        around = np.array([centre[b][:3,3] for b in BALLS])
        for name,(part,*_) in seams.items():
            tri = part.rest[part.faces]
            tri = tri[np.linalg.norm(tri.mean(1)[:,None]-around,axis=2).min(1)<.09]
            contact[name] = {str(b):crossings(lids.at(still,blink=b)[lids.faces],tri) for b in (0.,.5,1.)}
    return dict(poses=poses,worst=out,lid_triangles_cut_by_hair=contact)


def exposed(model, ids):
    """Open edges the body gets when the hair is hidden: what a replacement style would have to cover."""
    _,weld = np.unique(model.xyz,axis=0,return_inverse=True)
    tri = weld.ravel()[model.faces]
    def open_edges(f):
        e = np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1)
        _,n = np.unique(e,axis=0,return_counts=True)
        return int((n==1).sum())
    keep = np.ones(len(tri),bool)
    keep[ids] = False
    return dict(open_edges_before=open_edges(tri),open_edges_without_hair=open_edges(tri[keep]))


def assemble(original, paint=None, eyes=None, plan=None):
    """Bytes of the candidate and the parts of the split. `paint` and `eyes` are finished layer files as bytes."""
    require(not (eyes and not paint),"The eyes were made on a repainted face; pass its folder too")
    blob = eyes or paint or original
    parts = {}
    if plan:
        blob,parts = split(blob,Model(original),plan)
    return blob,parts


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("asset",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--paint",type=Path)
    parser.add_argument("--eyes",type=Path)
    parser.add_argument("--hair",type=Path)
    args = parser.parse_args()
    try:
        require(not args.output.exists(),"Use a new output folder")
        require(args.paint or args.eyes or args.hair,"Choose at least one layer")
        source, = (args.asset/"exports").glob("*_rigged.glb")
        original = source.read_bytes()
        digest = sha(original)
        paint = eyes = plan = radius = None
        if args.paint:
            detail = json.loads((args.paint/"detail.json").read_bytes())
            paint = (args.paint/"face-preview.glb").read_bytes()
            require(detail["original"]==digest and detail["candidate"]==sha(paint),"The face paint does not belong to this rig")
        if args.eyes:
            made = json.loads((args.eyes/"report.json").read_bytes())
            eyes = (args.eyes/"eyes-preview.glb").read_bytes()
            require(paint is not None,"The eyes were made on a repainted face; pass its folder too")
            require(made["source"]==sha(paint) and made["candidate"]==sha(eyes),"The eyes do not belong to this face paint")
            radius = {k:v["radius_mm"]/1000 for k,v in made["eyes"].items()}
        if args.hair:
            plan = json.loads(args.hair.read_bytes())
        blob,parts = assemble(original,paint,eyes,plan)
        hair = [k for k in parts if k!="Body"]
        model = Model(original)
        report = dict(original=digest,candidate=sha(blob),layers=[k for k,v in (("paint",paint),("eyes",eyes),("hair",plan)) if v],
                      parts=parts,carried_over=carried_over(model,blob,hair),motion=motion(blob,hair,eyes is not None,radius))
        if plan:
            report["under_the_hair"] = exposed(model,np.concatenate([np.asarray(v,int) for v in plan["parts"].values()]))
        # Taking a layer back must give exactly what there was without it.
        steps = {}
        for name,left in (("without hair",(paint,eyes,None)),("without eyes",(paint,None,plan)),("without eyes and paint",(None,None,plan)),("without anything",(None,None,None))):
            again,_ = assemble(original,*left)
            steps[name] = sha(again)
        require(steps["without anything"]==digest and sha(source.read_bytes())==digest,"The original changed")
        require(steps["without hair"]==sha(eyes or paint or original),"The hair cannot be taken back")
        require(sha(assemble(original,paint,eyes,plan)[0])==report["candidate"],"Building twice gives two results")
        report.update(taking_back=steps,visual_approval=False,code={n:sha((Path(__file__).parent/n).read_bytes()) for n in ("compose.py","refine.py")})
        args.output.mkdir(mode=0o700)
        (args.output/"combined-preview.glb").write_bytes(blob)
        (args.output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
        print(json.dumps(dict(parts=parts,carried_over=report["carried_over"],motion=report["motion"],under_the_hair=report.get("under_the_hair")),indent=2))
    except (ValueError, KeyError, OSError, ImportError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
