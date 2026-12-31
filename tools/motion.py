"""The same clips on another body.

python3 tools/motion.py check CHARACTER.glb
python3 tools/motion.py share SOURCE.glb TARGET.glb NEW_DIRECTORY

`check` compares the skeleton with a table of named roles: which bone hangs on which, no zero lengths, sound resting
poses, and weights that add up. `share` plays the clips of SOURCE on TARGET. Turns are taken relative to rest, in the
world, so the two may have differently rolled bones. Arms and legs point where the source's point; feet keep their own
sole. Only the hips travel, in proportion to the leg. The new clips are called shared-...; the old ones stay.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import refine
    from .hairstyle import binds, body_of
else:
    import refine
    from hairstyle import binds, body_of

require = refine.require
SIDES = ("Left","Right")
# role: (possible parents, the bone it points at, freedom)
ROLES = {"Hips":((None,),None,"turn and travel"),"Spine":(("Hips",),None,"turn"),"Chest":(("Spine",),None,"turn"),
         "UpperChest":(("Chest",),None,"turn"),"Neck":(("UpperChest","Chest"),None,"turn"),"Head":(("Neck",),None,"turn")}
for _s in SIDES:
    ROLES.update({_s+"Shoulder":(("UpperChest","Chest"),None,"turn"),_s+"UpperArm":((_s+"Shoulder",),_s+"LowerArm","turn"),
                  _s+"LowerArm":((_s+"UpperArm",),_s+"Hand","hinge"),_s+"Hand":((_s+"LowerArm",),None,"turn"),
                  _s+"UpperLeg":(("Hips",),_s+"LowerLeg","turn"),_s+"LowerLeg":((_s+"UpperLeg",),_s+"Foot","hinge"),
                  _s+"Foot":((_s+"LowerLeg",),None,"turn"),_s+"Toes":((_s+"Foot",),None,"hinge")})
OPTIONAL = {"UpperChest","LeftToes","RightToes"}
EXTRA = ("Hair_","Garment_")        # chains of hair and clothes go by these names and are never shared


def matrix(q):
    x,y,z,w = np.moveaxis(np.asarray(q,float)/np.linalg.norm(q,axis=-1,keepdims=True),-1,0)
    return np.stack((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
                     2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)),-1).reshape(*np.shape(x),3,3)


def quaternion(m):
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(m).as_quat()
    for i in range(1,len(q)):
        if (q[i]*q[i-1]).sum()<0:
            q[i] *= -1
    return q


def swing(a, b):
    """Shortest turn from direction a to direction b."""
    from scipy.spatial.transform import Rotation
    a,b = a/np.linalg.norm(a),b/np.linalg.norm(b)
    axis = np.cross(a,b)
    s = np.linalg.norm(axis)
    require(s>1e-9 or a@b>0,"A limb points the opposite way")
    return np.eye(3) if s<1e-9 else Rotation.from_rotvec(axis/s*np.arctan2(s,a@b)).as_matrix()


class Rig:
    def __init__(self, blob):
        self.model = refine.Model(blob,body_of(blob))
        d = self.d = self.model.doc
        self.names,self.bind = binds(self.model)
        self.node = {n:j for n,j in zip(self.names,d["skins"][0]["joints"])}
        by = {j:n for n,j in self.node.items()}
        self.parent = {n:None for n in self.names}
        self.above = {}
        for i,x in enumerate(d["nodes"]):
            for c in x.get("children",[]):
                if c in by:
                    self.parent[by[c]] = by.get(i)
                    if i not in by:
                        self.above[by[c]] = i
        for i in self.above.values():
            require(not set(d["nodes"][i])&{"rotation","matrix","scale"},"The skeleton hangs under a turned or scaled node")
        self.rest = {n:self.bind[i] for i,n in enumerate(self.names)}
        self.order = []
        while len(self.order)<len(self.names):
            more = [n for n in self.names if n not in self.order and (self.parent[n] is None or self.parent[n] in self.order)]
            require(more,"The skeleton loops")
            self.order += more

    def problems(self):
        out = []
        for role,(parents,_,_) in ROLES.items():
            if role not in self.names:
                if role not in OPTIONAL:
                    out.append(role+" is missing")
                continue
            if self.parent[role] not in parents and not (self.parent[role] in OPTIONAL):
                out.append(f"{role} hangs on {self.parent[role]}")
        for n in self.names:
            m = self.rest[n][:3,:3]
            if np.abs(m@m.T-np.eye(3)).max()>1e-3 or np.linalg.det(m)<.99:
                out.append(n+" is scaled or mirrored at rest")
            if self.parent[n] and np.linalg.norm(self.rest[n][:3,3]-self.rest[self.parent[n]][:3,3])<1e-5:
                out.append(n+" has no distance from its parent")
        if not out:
            left,right = (self.rest[s+"UpperArm"][0,3] for s in SIDES)
            if left<=right:
                out.append("Left and right are exchanged")
            for s in SIDES:
                if not self.rest[s+"Foot"][1,3]<self.rest[s+"LowerLeg"][1,3]<self.rest[s+"UpperLeg"][1,3]:
                    out.append(s+" leg does not point down at rest")
        # The nodes must rest where the skin was bound, or a shared turn starts from somewhere else.
        world = self.play(None,np.zeros(1))
        for n in self.names:
            if np.abs(world[n][0]-self.rest[n]).max()>2e-3:
                out.append(n+" does not rest where the skin was bound")
        return out

    def influences(self):
        out = {}
        for n in self.d["nodes"]:
            if "mesh" in n and "skin" in n:
                m = refine.Model(self.model.encode(),n["name"]) if n["name"]!=self.d["nodes"][self.model.node]["name"] else self.model
                w = m.read(m.attrs["WEIGHTS_0"],"VEC4").astype(float)
                out[n["name"]] = dict(worst_sum_error=float(np.abs(w.sum(1)-1).max()),negative=int((w<0).sum()))
        return out

    def clip(self, name):
        return next(a for a in self.d["animations"] if a["name"]==name)

    def play(self, clip, times):
        """World poses {bone: (times, 4, 4)}."""
        tracks = {}
        for c in (clip or {}).get("channels",[]):
            s = clip["samplers"][c["sampler"]]
            if c["target"]["path"]!="weights":
                kind = "VEC4" if c["target"]["path"]=="rotation" else "VEC3"
                tracks[c["target"]["node"],c["target"]["path"]] = (self.model.read(s["input"],"SCALAR")[:,0].astype(float),
                                                                  self.model.read(s["output"],kind).astype(float),s.get("interpolation","LINEAR"))
        world = {}
        for n in self.order:
            i = self.node[n]
            local = np.tile(np.eye(4),(len(times),1,1))
            x = self.d["nodes"][i]
            values = {}
            for path,rest in (("translation",[0,0,0]),("rotation",[0,0,0,1]),("scale",[1,1,1])):
                base = np.tile(np.asarray(x.get(path,rest),float),(len(times),1))
                if (i,path) in tracks:
                    base = sample(*tracks[i,path],times,path=="rotation")
                values[path] = base
            local[:,:3,:3] = matrix(values["rotation"])*values["scale"][:,None,:]
            local[:,:3,3] = values["translation"]
            up = self.parent[n]
            if up:
                world[n] = world[up]@local
            else:
                shift = np.eye(4)
                if n in self.above:
                    shift[:3,3] = self.d["nodes"][self.above[n]].get("translation",[0,0,0])
                world[n] = shift@local
        return world

    def leg(self):
        return np.mean([sum(np.linalg.norm(self.rest[s+a][:3,3]-self.rest[s+b][:3,3]) for a,b in (("UpperLeg","LowerLeg"),("LowerLeg","Foot"))) for s in SIDES])


def sample(at, values, how, times, turn):
    require(how in ("LINEAR","STEP"),"Unsupported interpolation")
    k = np.searchsorted(at,times,side="right").clip(1,max(1,len(at)-1))
    if len(at)==1:
        return np.tile(values[0],(len(times),1))
    a,b = values[k-1],values[k]
    f = ((times-at[k-1])/(at[k]-at[k-1])).clip(0,1)[:,None]
    if how=="STEP":
        return np.where(f>=1,b,a)
    if turn:
        b = np.where((a*b).sum(1,keepdims=True)<0,-b,b)
        cos = (a*b).sum(1,keepdims=True).clip(-1,1)
        angle = np.arccos(cos)
        small = angle<1e-4
        sin = np.where(small,1,np.sin(angle))
        out = np.where(small,a+(b-a)*f,(np.sin((1-f)*angle)*a+np.sin(f*angle)*b)/sin)
        return out/np.linalg.norm(out,axis=1,keepdims=True)
    return a+(b-a)*f


def transfer(source, target, clip, rate=30):
    """(times, local turns {bone: matrices}, places of the hips, world poses of the target)"""
    last = max(source.model.read(s["input"],"SCALAR").max() for s in clip["samplers"])
    # Every moment the source has a key for, so that no peak is cut off, and an even grid between.
    keys = np.concatenate([source.model.read(s["input"],"SCALAR")[:,0] for s in clip["samplers"]]+[np.linspace(0,last,max(2,int(round(last*rate))+1))])
    times = np.unique(keys.round(5))
    world = source.play(clip,times)
    ratio = target.leg()/source.leg()
    moved = world["Hips"][:,:3,3]-source.rest["Hips"][:3,3]
    pose,turns = {},{}
    for n in target.order:
        up = target.parent[n]
        rest = target.rest[n]
        m = np.tile(np.eye(4),(len(times),1,1))
        shared = n in source.names and not n.startswith(EXTRA) and n not in ("LeftEye","RightEye")
        base = pose[up]@np.linalg.inv(target.rest[up])@rest if up else np.tile(rest,(len(times),1,1))
        if shared:
            away = world[n][:,:3,:3]@np.linalg.inv(source.rest[n][:3,:3])
            tip = ROLES.get(n,(None,None))[1]
            line = np.eye(3)
            if tip:
                line = swing(target.rest[tip][:3,3]-rest[:3,3],source.rest[tip][:3,3]-source.rest[n][:3,3])
            elif n.endswith("Hand") or n.startswith(SIDES) and n not in ROLES:
                # Hands and fingers go with the lower arm.
                side = "Left" if n.startswith("Left") else "Right"
                a,b = side+"LowerArm",side+"Hand"
                line = swing(target.rest[b][:3,3]-target.rest[a][:3,3],source.rest[b][:3,3]-source.rest[a][:3,3])
            m[:,:3,:3] = away@line@rest[:3,:3]
        else:
            m[:,:3,:3] = base[:,:3,:3]
        m[:,:3,3] = base[:,:3,3]
        if n=="Hips":
            m[:,:3,3] = rest[:3,3]+moved*ratio
        pose[n] = m
        if shared:
            turns[n] = (np.linalg.inv(pose[up][:,:3,:3]) if up else np.eye(3))@m[:,:3,:3]
    return times,turns,pose["Hips"][:,:3,3],pose,world


def limbs(rig, pose):
    """Positions of hands and feet from their own roots, in leg and arm lengths."""
    out = {}
    for s in SIDES:
        for a,b,c in (("UpperArm","LowerArm","Hand"),("UpperLeg","LowerLeg","Foot")):
            long = sum(np.linalg.norm(rig.rest[s+x][:3,3]-rig.rest[s+y][:3,3]) for x,y in ((a,b),(b,c)))
            out[s+c] = (pose[s+c][:,:3,3]-pose[s+a][:,:3,3])/long
    return out


def share(source_blob, target_blob):
    source,target = Rig(source_blob),Rig(target_blob)
    for which,r in (("source",source),("target",target)):
        found = r.problems()
        require(not found,which+": "+"; ".join(found))
    d,model = target.d,target.model
    clips = [a for a in source.d.get("animations",[]) if not a["name"].startswith(("shared-","face-"))]
    require(clips,"The source has no clips")
    have = {a["name"] for a in d.get("animations",[])}
    report = dict(leg_ratio=float(target.leg()/source.leg()),clips={},visual_approval=False)
    for clip in clips:
        name = "shared-"+clip["name"]
        require(name not in have,name+" is already there")
        times,turns,hips,pose,world = transfer(source,target,clip)
        at = model.append_array(times.astype("<f4")[:,None],"SCALAR",5126)
        samplers,channels = [],[]
        for n,m in turns.items():
            samplers.append(dict(input=at,output=model.append_array(quaternion(m).astype("<f4"),"VEC4",5126),interpolation="LINEAR"))
            channels.append(dict(sampler=len(samplers)-1,target=dict(node=target.node[n],path="rotation")))
        shift = np.array(d["nodes"][target.above["Hips"]].get("translation",[0,0,0])) if "Hips" in target.above else 0
        samplers.append(dict(input=at,output=model.append_array((hips-shift).astype("<f4"),"VEC3",5126),interpolation="LINEAR"))
        channels.append(dict(sampler=len(samplers)-1,target=dict(node=target.node["Hips"],path="translation")))
        d.setdefault("animations",[]).append(dict(name=name,samplers=samplers,channels=channels))
        a,b = limbs(source,world),limbs(target,pose)
        # Height of the ankle over its rest, against the same for the source, in proportion.
        sole = {s:float(1000*np.abs((pose[s+"Foot"][:,1,3]-target.rest[s+"Foot"][1,3])-(world[s+"Foot"][:,1,3]-source.rest[s+"Foot"][1,3])*target.leg()/source.leg()).max()) for s in SIDES}
        ends = {n:float(np.degrees(np.arccos(((np.trace(pose[n][0,:3,:3].T@pose[n][-1,:3,:3])-1)/2).clip(-1,1)))) for n in turns}
        report["clips"][name] = dict(seconds=float(times[-1]),limb_error={k:float(np.linalg.norm(a[k]-b[k],axis=1).max()) for k in a},
                                     ankle_height_error_mm=sole,loop_gap_degrees=max(ends.values()) if name.endswith("-loop") else None,
                                     loop_gap_mm=float(1000*np.linalg.norm(hips[0]-hips[-1])))
    out = model.encode()
    # Read back what was written.
    again = Rig(out)
    for clip in clips:
        times,_,_,pose,_ = transfer(source,target,clip)
        back = again.play(again.clip("shared-"+clip["name"]),times)
        worst = max(np.linalg.norm(back[n][:,:3,3]-pose[n][:,:3,3],axis=1).max() for n in pose)
        require(worst<1e-4,f"The written clip differs by {1000*worst:.2f} mm")
    return out,report


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode",required=True)
    for name,args in (("check",("character",)),("share",("source","target","output"))):
        p = sub.add_parser(name)
        for a in args:
            p.add_argument(a,type=Path)
    a = parser.parse_args()
    try:
        if a.mode=="check":
            rig = Rig(a.character.read_bytes())
            found = rig.problems()
            print(json.dumps(dict(problems=found,weights=rig.influences(),leg_m=float(rig.leg()) if not found else None,
                                  clips=[c["name"] for c in rig.d.get("animations",[])]),indent=2))
            raise SystemExit(bool(found))
        require(not a.output.exists(),"Use a new output folder")
        source,target = a.source.read_bytes(),a.target.read_bytes()
        out,report = share(source,target)
        report.update(source=hashlib.sha256(source).hexdigest(),target=hashlib.sha256(target).hexdigest(),candidate=hashlib.sha256(out).hexdigest())
        a.output.mkdir(mode=0o700)
        (a.output/"motion-preview.glb").write_bytes(out)
        (a.output/"report.json").write_text(json.dumps(report,indent=2))
        print(json.dumps(report,indent=2))
    except (ValueError, KeyError, OSError, ImportError, StopIteration) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
