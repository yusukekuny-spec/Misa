"""Give the loose tail of a split hair part its own chain of bones, so that a game can let it swing.

python3 tools/hair_sway.py COMBINED.glb NEW_DIRECTORY [--part Hair] [--bones 5]

Takes the output of tools/compose.py with a hair layer. The longest piece of hair that leaves the skull becomes a chain
Hair_1, Hair_2, ... under Head. At rest nothing moves. tools/hair_sway.gd lets the chain swing in Godot 4.4 or later.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import refine
    from .live_eyes import globals_of
else:
    import refine
    from live_eyes import globals_of

require = refine.require


def graph(points, faces):
    from scipy.sparse import coo_matrix
    e = np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
    e = np.unique(np.sort(e[e[:,0]!=e[:,1]],axis=1),axis=0)
    w = np.linalg.norm(points[e[:,0]]-points[e[:,1]],axis=1).clip(1e-9)
    n = len(points)
    return coo_matrix((np.r_[w,w],(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),shape=(n,n)).tocsr()


def tail(points, faces, centre, radius, neck):
    """On welded points: mask of the loose tail, distance along its length, distance over the surface from the skull."""
    from scipy.sparse.csgraph import connected_components, dijkstra
    g = graph(points,faces)
    out = np.linalg.norm(points-centre,axis=1)>radius
    # Hair in front of the face stays: strands there are short and would swing into the eyes.
    out &= points[:,2]<centre[2]
    n,part = connected_components(g[out][:,out],directed=False)
    ids = np.flatnonzero(out)
    best,mask = 0,None
    for k in range(n):
        mine = ids[part==k]
        if len(mine)<60:
            continue
        # It has to leave the head above the neck. Dark clothes in a careless selection do not.
        if points[mine,1].max()<neck+.02:
            continue
        reach = np.linalg.norm(points[mine]-centre,axis=1).max()-radius
        if reach>best:
            best,mask = reach,mine
    require(mask is not None and best>.08,"No loose tail longer than 8 cm")
    chosen = np.zeros(len(points),bool)
    chosen[mask] = True
    root = np.flatnonzero(~chosen&(np.asarray((g[:,chosen]>0).sum(1)).ravel()>0))
    require(len(root)>0,"The tail does not hang on the head")
    # From where it leaves the skull. Several strands may start at once.
    over = dijkstra(g,indices=root,min_only=True)
    over[~chosen|~np.isfinite(over)] = 0
    # Straight slices across the tail: a tail hangs on the skull by one side, so surface distance alone would slant them.
    p = points[chosen]
    axis = np.linalg.svd(p-p.mean(0),full_matrices=False)[2][0]
    axis *= np.sign(axis@(p[over[chosen]>np.quantile(over[chosen],.8)].mean(0)-points[root].mean(0)))
    along = points@axis
    along = np.where(chosen,along-np.quantile(along[chosen],.02),0).clip(0)
    return chosen,along,over


def chain(points, dist, chosen, bones):
    """Joints along the middle of the tail, root first, one more than there are bones."""
    end = np.quantile(dist[chosen],.985)
    marks = np.linspace(0,end,bones+1)
    half = end/bones/2
    joints = np.array([points[chosen&(np.abs(dist-m)<=half*(1.2 if 0<i<bones else .8))].mean(0) for i,m in enumerate(marks)])
    require((np.linalg.norm(np.diff(joints,axis=0),axis=1)>.01).all(),"The tail folds back on itself")
    return joints,marks


def weights(dist, over, chosen, marks):
    """Share of each bone at each point: head at the root, then from bone to bone with a soft change."""
    n = len(marks)-1
    step = marks[1]
    x = (dist/step).clip(0,n-1e-6)                    # which bone, and how far along it
    out = np.zeros((len(dist),n+1))                   # column 0 is the head
    k = x.astype(int)
    f = x-k
    rows = np.flatnonzero(chosen)
    for i in rows:
        # Centre of a bone: its own alone. Near a joint: half of the neighbour.
        a,b = k[i]+1,f[i]
        if b<.5:
            out[i,a],out[i,a-1] = .5+b,.5-b
        elif a<n:
            out[i,a],out[i,a+1] = 1.5-b,b-.5
        else:
            out[i,a] = 1
    # The very root stays with the head completely.
    soft = np.clip(over/(.8*step),0,1)
    out[rows] = out[rows]*soft[rows,None]
    out[rows,0] += 1-soft[rows]
    return out


def skull(points, joint):
    """Middle and size of the head from the hair around it and the head joint: (centre, height of the head)."""
    tall = float(points[:,1].max())-joint[1]
    # Half way between the head joint and the crown.
    return np.array([joint[0],joint[1]+.52*tall,np.median(points[points[:,1]>joint[1]+.4*tall,2])]),tall


def build(model, part, bones):
    """Change the GLB in `model` (a view of one mesh of it). Returns a report."""
    d = model.doc
    skin, = d["skins"]
    names = [d["nodes"][j].get("name") for j in skin["joints"]]
    require("Head" in names,"No bone called Head")
    require(not any(n and n.startswith(part+"_") for n in names),"This hair already has bones")
    head = names.index("Head")
    inverse = model.read(skin["inverseBindMatrices"],"MAT4").reshape(-1,4,4).transpose(0,2,1).astype(float)
    bind = np.linalg.inv(inverse[head])
    points,weld = np.unique(model.xyz,axis=0,return_inverse=True)
    weld = weld.ravel()
    points = points.astype(float)
    centre,tall = skull(points,bind[:3,3])
    radius = .47*tall
    chosen,dist,over = tail(points,weld[model.faces],centre,radius,bind[1,3])
    joints,marks = chain(points,dist,chosen,bones)
    share = weights(dist,over,chosen,marks)
    # Bones: each one's Y axis points to the next joint.
    globe = globals_of(d)
    from scipy.spatial.transform import Rotation
    parent,parent_bind = skin["joints"][head],bind
    index,new = [head],[]
    for i in range(bones):
        y = joints[i+1]-joints[i]
        y /= np.linalg.norm(y)
        x = np.cross(y,[0,0,1] if abs(y[2])<.9 else [1,0,0])
        x /= np.linalg.norm(x)
        m = np.eye(4)
        m[:3,:3],m[:3,3] = np.column_stack((x,y,np.cross(x,y))),joints[i]
        local = np.linalg.inv(parent_bind)@m
        d["nodes"].append(dict(name=f"{part}_{i+1}",translation=local[:3,3].tolist(),rotation=Rotation.from_matrix(local[:3,:3]).as_quat().tolist()))
        node = len(d["nodes"])-1
        d["nodes"][parent].setdefault("children",[]).append(node)
        index.append(len(skin["joints"]))
        skin["joints"].append(node)
        new.append(np.linalg.inv(m))
        parent,parent_bind = node,m
    require(np.allclose(np.linalg.det(globe[skin["joints"][head]][:3,:3]),1,atol=1e-3),"Scaled head bone")
    skin["inverseBindMatrices"] = model.append_array(np.concatenate((inverse,new)).transpose(0,2,1).reshape(-1,16).astype("<f4"),"MAT4",5126)
    ref = model.attrs["JOINTS_0"]
    j = model.read(ref,"VEC4",(5121,5123)).copy()
    w = model.read(model.attrs["WEIGHTS_0"],"VEC4").copy()
    mine = chosen[weld]
    order = np.argsort(-share[weld][mine],axis=1)[:,:3]
    j[mine],w[mine] = 0,0
    j[np.flatnonzero(mine)[:,None],[0,1,2]] = np.array(index)[order]
    w[np.flatnonzero(mine)[:,None],[0,1,2]] = np.take_along_axis(share[weld][mine],order,axis=1)
    w[mine] /= w[mine].sum(1,keepdims=True)
    model.attrs["JOINTS_0"] = model.append_array(j,"VEC4",d["accessors"][ref]["componentType"],34962)
    model.attrs["WEIGHTS_0"] = model.append_array(w,"VEC4",5126,34962)
    # At rest every bone does what the head does.
    new_globe = globals_of(d)
    all_inverse = np.concatenate((inverse,new))
    rest = [new_globe[n]@all_inverse[i] for i,n in enumerate(skin["joints"])]
    still = max(float(np.abs(rest[i]-rest[head]).max()) for i in index)
    require(still<1e-4,"The new bones would move the hair at rest")
    wide = [float(np.quantile(np.linalg.norm(points[chosen&(np.abs(dist-(a+b)/2)<(b-a)/2)]-(joints[i]+joints[i+1])/2,axis=1),.5)) for i,(a,b) in enumerate(zip(marks,marks[1:]))]
    return dict(bones=[f"{part}_{i+1}" for i in range(bones)],length_m=float(marks[-1]),points=int(mine.sum()),joints=joints.round(5).tolist(),
                half_width_m=[round(float(v),4) for v in wide],skull=dict(centre=centre.round(5).tolist(),radius=round(float(radius),5)),rest_error=still,visual_approval=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--part",default="Hair")
    parser.add_argument("--bones",type=int,default=5)
    args = parser.parse_args()
    try:
        require(not args.output.exists(),"Use a new output folder")
        require(2<=args.bones<=12,"Use 2 to 12 bones")
        blob = args.source.read_bytes()
        model = refine.Model(blob,args.part)
        report = build(model,args.part,args.bones)
        out = model.encode()
        report.update(source=hashlib.sha256(blob).hexdigest(),candidate=hashlib.sha256(out).hexdigest())
        args.output.mkdir(mode=0o700)
        (args.output/"sway-preview.glb").write_bytes(out)
        (args.output/"report.json").write_text(json.dumps(report,indent=2))
        print(json.dumps(report,indent=2))
    except (ValueError, KeyError, OSError, ImportError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
