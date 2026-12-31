"""How a character's skin holds up when it moves: folded triangles, stretch, lost thickness at the joints and open seams.

python3 tools/deformation.py CHARACTER.glb REPORT.json [--fps 15] [--compare OLD_REPORT.json] [--clip NEW.glb]

Looks at every clip and at a fixed set of large turns (head over the shoulder, arms up, sitting ...). For each it names the
worst frame, the bone nearby and the numbers of the triangles, so that a repair can start at the right place. With
--compare it says what became better or worse, pose by pose. --clip writes a copy with a clip
called range-check that plays the turns one second each, for looking at them. Measured, not judged: the file is only read.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import refine
    from .motion import Rig
    from .hairstyle import skinning
else:
    import refine
    from motion import Rig
    from hairstyle import skinning

require = refine.require
X,Y,Z = np.eye(3)
TINY = 1e-9                     # m2: smaller triangles are invisible and their direction means nothing


def stress(rig):
    """{name: [(bone, axis, degrees)]}. She looks along +Z, her left is +X; turns are about her own upright axes."""
    out = {"head left":[("Neck",Y,30),("Head",Y,40)],"head right":[("Neck",Y,-30),("Head",Y,-40)],
           "head down":[("Neck",X,20),("Head",X,20)],"head up":[("Neck",X,-20),("Head",X,-25)],
           "head tilt":[("Neck",Z,15),("Head",Z,20)]}
    for side,s in (("Left",1),("Right",-1)):
        def limb(a, b):
            d = rig.rest[side+b][:3,3]-rig.rest[side+a][:3,3]
            return np.degrees(np.arctan2(d[1],abs(d[0]))),np.degrees(np.arctan2(d[2],-d[1]))
        low = limb("UpperArm","LowerArm")[0]
        out[side.lower()+" arm level"] = [(side+"Shoulder",Z,s*10),(side+"UpperArm",Z,s*(-low-10))]
        out[side.lower()+" arm up"] = [(side+"Shoulder",Z,s*30),(side+"UpperArm",Z,s*(-low+40))]
        out[side.lower()+" arm forward"] = [(side+"UpperArm",X,-80)]
        out[side.lower()+" elbow bent"] = [(side+"LowerArm",X,-110)]
        out[side.lower()+" leg lifted"] = [(side+"UpperLeg",X,-90),(side+"LowerLeg",X,90)]
        out[side.lower()+" knee bent"] = [(side+"LowerLeg",X,110)]
    return {k:[t for t in v if t[0] in rig.names] for k,v in out.items()}


def turned(rig, turns):
    """World pose of every bone after turning some about upright axes through their joint, parents first."""
    from scipy.spatial.transform import Rotation
    local = {n:np.linalg.inv(rig.rest[rig.parent[n]])@rig.rest[n] if rig.parent[n] else rig.rest[n] for n in rig.names}
    extra = {}
    for bone,axis,degrees in turns:
        extra[bone] = Rotation.from_rotvec(np.asarray(axis)*np.deg2rad(degrees)).as_matrix()@extra.get(bone,np.eye(3))
    world = {}
    for n in rig.order:
        up = rig.parent[n]
        world[n] = world[up]@local[n] if up else local[n].copy()
        if n in extra:
            # The axis goes along with what the parent already did.
            carried = world[up][:3,:3]@rig.rest[up][:3,:3].T if up else np.eye(3)
            world[n][:3,:3] = carried@extra[n]@carried.T@world[n][:3,:3]
    return world


class Skin:
    def __init__(self, rig, blob, name):
        m = self.model = refine.Model(blob,name)
        self.name = name
        self.j,self.w = skinning(m)
        self.x = m.xyz.astype(float)
        self.faces = m.faces
        e = np.sort(np.concatenate([m.faces[:,[k,(k+1)%3]] for k in range(3)]),axis=1)
        self.edges = np.unique(e,axis=0)
        self.long = np.linalg.norm(self.x[self.edges[:,0]]-self.x[self.edges[:,1]],axis=1)
        self.edges,self.long = self.edges[self.long>.001],self.long[self.long>.001]
        p = self.x[self.faces]
        self.normal = np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])/2
        self.area = np.linalg.norm(self.normal,axis=1)

    def move(self, matrices):
        full = np.einsum("nk,nkij->nij",self.w,matrices[self.j])
        return np.einsum("nij,nj->ni",full[:,:3,:3],self.x)+full[:,:3,3],full[:,:3,:3]


def rims(skins):
    """Points that two parts share at rest, as pairs of (part, ids, part, ids)."""
    from scipy.spatial import cKDTree
    out = []
    for i,a in enumerate(skins):
        tree = cKDTree(a.x)
        for b in skins[i+1:]:
            d,k = tree.query(b.x,distance_upper_bound=1e-5)
            hit = np.flatnonzero(np.isfinite(d))
            if len(hit)>=8:
                out.append((a,k[hit],b,hit))
    return out


def thick(rig, skin):
    """Rings of skin around the bending joints: ids and the bones before and after."""
    out = {}
    for n,(before,after) in {"Neck":("UpperChest","Head"),**{s+k:v for s in ("Left","Right") for k,v in
                             {"UpperArm":(s+"Shoulder",s+"LowerArm"),"LowerArm":(s+"UpperArm",s+"Hand"),"LowerLeg":(s+"UpperLeg",s+"Foot"),"Hand":(s+"LowerArm",s+"MiddleProximal")}.items()}}.items():
        if not {n,before,after}<=set(rig.names):
            continue
        at,end = rig.rest[n][:3,3],rig.rest[after][:3,3]
        d = (end-at)/np.linalg.norm(end-at)
        along = (skin.x-at)@d
        far = np.linalg.norm(skin.x-at-along[:,None]*d,axis=1)
        mine = [rig.names.index(b) for b in (n,rig.parent[n]) if b]
        share = (skin.w*np.isin(skin.j,mine)).sum(1)
        ids = np.flatnonzero((np.abs(along)<.02)&(far<.12)&(share>.6))
        if len(ids)>=12:
            out[n] = ids
    return out


def width(points):
    """Smallest width of a ring of points: it goes to nothing when a joint twists shut."""
    p = points-points.mean(0)
    axes = np.linalg.svd(p,full_matrices=False)[2][:2]
    turn = np.linspace(0,np.pi,24,endpoint=False)
    flat = (p@axes.T)@np.stack((np.cos(turn),np.sin(turn)))
    return float((flat.max(0)-flat.min(0)).min())


def look(rig, skins, seams, rings, world):
    back = np.stack([np.linalg.inv(rig.rest[n]) for n in rig.names])
    matrices = np.stack([world[n] for n in rig.names])@back
    spots = np.stack([world[n][:3,3] for n in rig.names])
    moved = {s.name:s.move(matrices) for s in skins}
    parts = {}
    for s in skins:
        x,turn = moved[s.name]
        p = x[s.faces]
        normal = np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])/2
        area = np.linalg.norm(normal,axis=1)
        # Where the bones carry it, a triangle should look the way its rest normal went.
        want = np.einsum("nij,nj->ni",turn[s.faces].mean(1),s.normal)
        solid = s.area>TINY
        folded = np.flatnonzero(solid&(area>TINY)&((normal*want).sum(1)<0))
        shut = np.flatnonzero(solid&(area<=np.minimum(TINY,.02*s.area)))
        stretch = np.linalg.norm(x[s.edges[:,0]]-x[s.edges[:,1]],axis=1)/s.long
        worst = int(np.argmax(stretch)) if len(stretch) else 0
        row = dict(folded=len(folded),folded_cm2=float(1e4*area[folded].sum()),shut=len(shut),
                   stretch_p999=float(np.quantile(stretch,.999)) if len(stretch) else 1.,stretch_worst=float(stretch[worst]) if len(stretch) else 1.,
                   squeeze_p001=float(np.quantile(stretch,.001)) if len(stretch) else 1.,small_reference_triangles=int((~solid).sum()))
        if len(folded):
            order = folded[np.argsort(-area[folded])][:8]
            row["folded_faces"] = order.tolist()
            row["folded_near"] = rig.names[int(np.linalg.norm(spots-p[order[0]].mean(0),axis=1).argmin())]
        if len(stretch):
            row["stretched_near"] = rig.names[int(np.linalg.norm(spots-x[s.edges[worst]].mean(0),axis=1).argmin())]
        parts[s.name] = row
    seam = {a.name+" - "+b.name:float(1000*np.linalg.norm(moved[a.name][0][i]-moved[b.name][0][k],axis=1).max()) for a,i,b,k in seams}
    body = skins[0]
    thickness = {n:width(moved[body.name][0][ids])/width(body.x[ids]) for n,ids in rings.items()}
    return dict(parts=parts,seams_mm=seam,joint_width=thickness)


def worst(rows):
    """One line per pose or clip."""
    out = {}
    for name,frames in rows.items():
        parts = {}
        for part in frames[0][1]["parts"]:
            by = lambda key,sign=1: max(frames,key=lambda f:sign*f[1]["parts"][part][key])
            f,s = by("folded_cm2"),by("stretch_p999")
            parts[part] = dict(folded=f[1]["parts"][part]["folded"],folded_cm2=f[1]["parts"][part]["folded_cm2"],folded_at=f[0],
                               folded_near=f[1]["parts"][part].get("folded_near"),folded_faces=f[1]["parts"][part].get("folded_faces",[]),
                               stretch_p999=s[1]["parts"][part]["stretch_p999"],stretch_at=s[0],stretched_near=s[1]["parts"][part].get("stretched_near"))
        joints = {n:min(f[1]["joint_width"][n] for f in frames) for n in frames[0][1]["joint_width"]}
        out[name] = dict(frames=len(frames),parts=parts,seams_mm={k:max(f[1]["seams_mm"][k] for f in frames) for k in frames[0][1]["seams_mm"]},joint_width=joints)
    return out


def check(blob, fps=15):
    rig = Rig(blob)
    skins = [Skin(rig,blob,n["name"]) for n in rig.d["nodes"] if "mesh" in n and "skin" in n and "_LOD" not in n["name"]]
    seams,rings = rims(skins),thick(rig,skins[0])
    rows = {"rest":[(0.,look(rig,skins,seams,rings,turned(rig,[])))]}
    for name,turns in stress(rig).items():
        if turns:
            # Halfway too: a repair that only fits the end of the movement shows up here.
            rows[name] = [(k,look(rig,skins,seams,rings,turned(rig,[(b,a,k*g) for b,a,g in turns]))) for k in (.5,1.)]
    for clip in rig.d.get("animations",[]):
        ends = [rig.model.read(clip["samplers"][c["sampler"]]["input"],"SCALAR").max() for c in clip["channels"] if c["target"]["path"]=="rotation"]
        if not ends:
            continue
        times = np.linspace(0,max(ends),max(2,int(round(max(ends)*fps))+1))
        world = rig.play(clip,times)
        rows["clip "+clip["name"]] = [(float(t),look(rig,skins,seams,rings,{n:m[i] for n,m in world.items()})) for i,t in enumerate(times)]
    return dict(poses=worst(rows),visual_approval=False)


def range_clip(blob):
    """The character with one more clip: rest, first turn, rest, second turn ... one second for each turn."""
    from scipy.spatial.transform import Rotation
    rig = Rig(blob)
    require(all(c["name"]!="range-check" for c in rig.d.get("animations",[])),"This file already has a range-check clip")
    poses = [turned(rig,[])]
    for turns in stress(rig).values():
        poses += [turned(rig,turns),poses[0]]
    times = np.arange(len(poses))/2
    ref = rig.model.append_array(times.astype("<f4")[:,None],"SCALAR",5126)
    clip = dict(name="range-check",channels=[],samplers=[])
    for n in sorted({b for v in stress(rig).values() for b,_,_ in v}):
        q = Rotation.from_matrix([p[rig.parent[n]][:3,:3].T@p[n][:3,:3] for p in poses]).as_quat()
        q[np.cumsum(np.r_[0,(q[1:]*q[:-1]).sum(1)<0])%2==1] *= -1
        clip["samplers"].append(dict(input=ref,output=rig.model.append_array(q.astype("<f4"),"VEC4",5126),interpolation="LINEAR"))
        clip["channels"].append(dict(sampler=len(clip["samplers"])-1,target=dict(node=rig.node[n],path="rotation")))
    rig.d.setdefault("animations",[]).append(clip)
    return rig.model.encode(),{name:i+.5 for i,name in enumerate(stress(rig))}


def compare(old, new):
    """What changed enough to matter, for the poses and parts both have."""
    out = dict(better=[],worse=[])
    for name in old["poses"].keys()&new["poses"].keys():
        a,b = old["poses"][name],new["poses"][name]
        for part in a["parts"].keys()&b["parts"].keys():
            for key,room in (("folded_cm2",.05),("stretch_p999",.03)):
                d = b["parts"][part][key]-a["parts"][part][key]
                if abs(d)>room:
                    out["worse" if d>0 else "better"].append([name,part,key,a["parts"][part][key],b["parts"][part][key]])
        for n in a["joint_width"].keys()&b["joint_width"].keys():
            d = b["joint_width"][n]-a["joint_width"][n]
            if abs(d)>.02:
                out["better" if d>0 else "worse"].append([name,n,"joint_width",a["joint_width"][n],b["joint_width"][n]])
    return {k:sorted(v) for k,v in out.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("character",type=Path)
    parser.add_argument("report",type=Path)
    parser.add_argument("--fps",type=float,default=15)
    parser.add_argument("--compare",type=Path)
    parser.add_argument("--clip",type=Path)
    args = parser.parse_args()
    try:
        require(not args.report.exists(),"Use a new report file")
        require(1<=args.fps<=240,"Use 1 to 240 frames per second")
        blob = args.character.read_bytes()
        if args.clip:
            require(not args.clip.exists(),"Use a new file for the clip")
            made,when = range_clip(blob)
            args.clip.write_bytes(made)
            print("range-check: "+", ".join(f"{t:g} s {n}" for n,t in when.items()))
        out = check(blob,args.fps)
        out["character"] = hashlib.sha256(blob).hexdigest()
        if args.compare:
            out["compared"] = compare(json.loads(args.compare.read_text()),out)
        args.report.write_text(json.dumps(out,indent=2))
        for name,row in out["poses"].items():
            part = max(row["parts"],key=lambda n:row["parts"][n]["folded_cm2"])
            p = row["parts"][part]
            thin = min(row["joint_width"],key=row["joint_width"].get,default=None)
            print(f"{name}: folded {p['folded_cm2']:.2f} cm2 ({part}, near {p['folded_near']}), widest seam {max(row['seams_mm'].values(),default=0):.2f} mm"
                  + (f", thinnest joint {thin} {row['joint_width'][thin]:.0%}" if thin else ""))
        if args.compare:
            print(f"Better: {len(out['compared']['better'])}, worse: {len(out['compared']['worse'])}")
    except (ValueError, KeyError, OSError, ImportError, StopIteration) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
