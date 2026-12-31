"""Find where one part of a moving character goes through another, also between two frames.

python3 tools/clipping.py CHARACTER.glb PART OTHER_PART REPORT.json [--clip run-loop] [--step-mm 2] [--poses POSES.json]

PART is, for example, Hair or a garment, OTHER_PART the body. Triangles that already cross at rest are the design (a collar
in the neck, a hair root in the skin) and are left out. Between frames the time is cut so finely that no point moves
further than --step-mm. Touching without crossing does not count. --poses takes what tools/record_motion.gd wrote, so that
hair is judged where the game's physics put it.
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


def pierce(p, q, t, slack):
    """Segments p-q against triangles t, pairwise: how far the shorter end sticks through, 0 if it does not cross."""
    a,b,c = t[:,0],t[:,1],t[:,2]
    n = np.cross(b-a,c-a)
    size = np.linalg.norm(n,axis=1)
    n = n/np.maximum(size,1e-20)[:,None]
    dp,dq = ((p-a)*n).sum(1),((q-a)*n).sum(1)
    ok = (size>1e-14)&(np.minimum(np.abs(dp),np.abs(dq))>slack)&(dp*dq<0)
    x = p+(q-p)*(dp/np.where(ok,dp-dq,1))[:,None]
    for u,v in ((a,b),(b,c),(c,a)):
        e = v-u
        ok &= (np.cross(e,x-u)*n).sum(1)>slack*np.linalg.norm(e,axis=1)
    return np.where(ok,np.minimum(np.abs(dp),np.abs(dq)),0)


def crossing(s, t, slack=1e-5):
    """Depth in metres for pairs of triangles, 0 where they do not cross. Works when all corners are clear."""
    depth = np.zeros(len(s))
    for k in range(3):
        depth = np.maximum(depth,pierce(s[:,k],s[:,(k+1)%3],t,slack))
        depth = np.maximum(depth,pierce(t[:,k],t[:,(k+1)%3],s,slack))
    return depth


def pairs(lo, hi, low, high):
    """Overlapping boxes, by a sweep over a grid of cells."""
    from scipy.spatial import cKDTree
    # Most of two parts is nowhere near the other: keep only what reaches into the other's box.
    near_a = np.flatnonzero(((lo<=high.max(0))&(hi>=low.min(0))).all(1))
    near_b = np.flatnonzero(((low<=hi.max(0))&(high>=lo.min(0))).all(1))
    if not len(near_a) or not len(near_b):
        return np.zeros((0,2),int)
    lo,hi,low,high = lo[near_a],hi[near_a],low[near_b],high[near_b]
    a,b = (lo+hi)/2,(low+high)/2
    ra,rb = np.linalg.norm(hi-lo,axis=1)/2,np.linalg.norm(high-low,axis=1)/2
    out = []
    # Large and small triangles apart, or one large one makes every search wide.
    cuts = np.quantile(rb,[0,.5,.9,.99,1])
    tree_of = [np.flatnonzero((rb>=x)&(rb<=y) if i==0 else (rb>x)&(rb<=y)) for i,(x,y) in enumerate(zip(cuts,cuts[1:]))]
    for ids in tree_of:
        if not len(ids):
            continue
        found = cKDTree(b[ids]).query_ball_point(a,ra+rb[ids].max(),workers=-1)
        n = np.fromiter(map(len,found),int,len(found))
        if n.sum():
            i = np.repeat(np.arange(len(a)),n)
            j = ids[np.concatenate([f for f in found if len(f)]).astype(int)]
            ok = ((lo[i]<=high[j])&(hi[i]>=low[j])).all(1)
            out.append(np.column_stack((i[ok],j[ok])))
    if not out:
        return np.zeros((0,2),int)
    out = np.concatenate(out)
    return np.column_stack((near_a[out[:,0]],near_b[out[:,1]]))


def sweep(first, second, faces, others, times, *, step=.002, allowed=(), slack=1e-5):
    """first(t) and second(t) give points at a time. Checks every time in `times` and all between.

    Returns rows (time, on a frame, depth, crossing pairs), one for each moment looked at, and the pairs ever crossed."""
    ban = {tuple(p) for p in allowed}
    rows,ever = [],{}
    now = (first(times[0]),second(times[0]))
    def look(at, a, b, cand, frame):
        depth = crossing(a[faces[cand[:,0]]],b[others[cand[:,1]]],slack) if len(cand) else np.zeros(0)
        hit = np.flatnonzero(depth)
        hit = [h for h in hit if tuple(cand[h]) not in ban]
        for h in hit:
            key = tuple(map(int,cand[h]))
            ever[key] = max(ever.get(key,0),float(depth[h]))
        rows.append((float(at),frame,float(max((depth[h] for h in hit),default=0)),len(hit)))
    def boxes(a, f):
        p = a[f]
        return p.min(1),p.max(1)
    (lo,hi),(low,high) = boxes(now[0],faces),boxes(now[1],others)
    look(times[0],*now,pairs(lo,hi,low,high),True)
    for t0,t1 in zip(times,times[1:]):
        # Points move on arcs, not lines: halve the time until the path between two looks is short.
        todo = [(t0,now,t1,(first(t1),second(t1)),True)]
        end = todo[0][3]
        while todo:
            a,pa,b,pb,last = todo.pop()
            move = [np.linalg.norm(y-x,axis=1) for x,y in zip(pa,pb)]
            (l0,h0),(l1,h1) = boxes(pa[0],faces),boxes(pb[0],faces)
            (m0,k0),(m1,k1) = boxes(pa[1],others),boxes(pb[1],others)
            # Room for the bend of the arc: never more than half the way moved, for turns below 90 degrees.
            ga,gb = move[0][faces].max(1)[:,None]/2,move[1][others].max(1)[:,None]/2
            cand = pairs(np.minimum(l0,l1)-ga,np.maximum(h0,h1)+ga,np.minimum(m0,m1)-gb,np.maximum(k0,k1)+gb)
            relative = (move[0][faces[cand[:,0]]].max(1)+move[1][others[cand[:,1]]].max(1)).max() if len(cand) else 0
            if relative>step and b-a>1e-5:
                mid = (a+b)/2
                pm = (first(mid),second(mid))
                todo += [(mid,pm,b,pb,last),(a,pa,mid,pm,False)]
                continue
            look(b,*pb,cand,last)
        now = end
    return rows,ever


def summary(rows, ever, faces, areas=None):
    deep = max(rows,key=lambda r:r[2])
    start = longest = None
    for t,_,d,_ in rows:
        if d>0:
            start = t if start is None else start
            longest = max(longest or 0,t-start)
        else:
            start = None
    on = [r for r in rows if r[1] and r[2]>0]
    hits = [r for r in rows if r[2]>0]
    out = dict(moments=len(rows),frames=sum(r[1] for r in rows),frames_crossing=len(on),first_seconds=hits[0][0] if hits else None,
               worst_mm=1000*deep[2],worst_seconds=deep[0] if hits else None,longest_seconds=longest,
               only_between_frames=bool(hits) and not on,crossing_pairs=len(ever))
    if areas is not None:
        out["touched_cm2"] = float(1e4*areas[sorted({i for i,_ in ever})].sum()) if ever else 0.
    return out


def skinned(rig, blob, name, clip):

    m = refine.Model(blob,name)
    j,w = skinning(m)
    x = np.column_stack((m.xyz.astype(float),np.ones(len(m.xyz))))
    back = np.stack([np.linalg.inv(rig.rest[n]) for n in rig.names])
    def at(t):
        world = rig.play(clip,np.array([t]))
        full = np.stack([world[n][0] for n in rig.names])@back
        return np.einsum("nk,nkij,nj->ni",w,full[j],x)[:,:3]
    return m,at


def recorded(rig, blob, name, poses):
    """Like skinned, from bone positions frame by frame; between two frames bones turn the short way."""
    from scipy.spatial.transform import Rotation
    m = refine.Model(blob,name)
    j,w = skinning(m)
    x = np.column_stack((m.xyz.astype(float),np.ones(len(m.xyz))))
    back = np.stack([np.linalg.inv(rig.rest[n]) for n in rig.names])
    missing = set(rig.names)-set(poses["bones"])
    require(not missing and len(poses["frames"])>1 and poses["fps"]>0,"These poses belong to another skeleton")
    at = [poses["bones"].index(n) for n in rig.names]
    data = np.array(poses["frames"],float).reshape(len(poses["frames"]),-1,4,3)[:,at]
    require(np.isfinite(data).all(),"Broken poses")
    turn = data[:,:,:3].transpose(0,1,3,2)
    def pose(t):
        k = min(max(t*poses["fps"],0),len(data)-1)
        i = min(int(k),len(data)-2)
        full = np.tile(np.eye(4),(len(at),1,1))
        if k==i or k==i+1:
            full[:,:3,:3] = turn[int(k)]
        else:
            full[:,:3,:3] = (Rotation.from_matrix(turn[i])*Rotation.from_rotvec((k-i)*(Rotation.from_matrix(turn[i]).inv()*Rotation.from_matrix(turn[i+1])).as_rotvec())).as_matrix()
        full[:,:3,3] = data[i,:,3]*(1-(k-i))+data[i+1,:,3]*(k-i)
        return np.einsum("nk,nkij,nj->ni",w,(full@back)[j],x)[:,:3]
    return m,pose


def check(blob, part, other, clip_name, *, fps=30, step=.002, poses=None):
    rig = Rig(blob)
    if poses:
        clip_name = "recorded "+str(poses.get("clip"))
        (a,pose_a),(b,pose_b) = (recorded(rig,blob,n,poses) for n in (part,other))
    else:
        clip = rig.clip(clip_name)
        a,pose_a = skinned(rig,blob,part,clip)
        b,pose_b = skinned(rig,blob,other,clip)
    rest_a,rest_b = a.xyz.astype(float),b.xyz.astype(float)
    p,q = rest_a[a.faces],rest_b[b.faces]
    cand = pairs(p.min(1),p.max(1),q.min(1),q.max(1))
    designed = cand[crossing(p[cand[:,0]],q[cand[:,1]])>0] if len(cand) else cand
    # Neighbours of a designed crossing shift by a triangle as soon as anything moves; they belong to it.
    def near(model, ids):
        _,weld = np.unique(model.xyz,axis=0,return_inverse=True)
        f = weld.ravel()[model.faces]
        mark = np.zeros(f.max()+1,bool)
        mark[f[ids]] = True
        return mark[f].any(1)
    root_a,root_b = (near(m,ids) for m,ids in ((a,designed[:,0]),(b,designed[:,1])))
    last = (len(poses["frames"])-1)/poses["fps"] if poses else max(rig.model.read(s["input"],"SCALAR").max() for s in clip["samplers"])
    fps = poses["fps"] if poses else fps       # every recorded frame counts as one
    times = np.linspace(0,last,int(round(last*fps))+1)
    keep_a,keep_b = np.flatnonzero(~root_a),np.flatnonzero(~root_b)
    require(len(keep_a) and len(keep_b),"Everything already crosses at rest")
    # At the seam the two parts share their edge; that is no crossing.
    rows,ever = sweep(pose_a,pose_b,a.faces[keep_a],b.faces[keep_b],times,step=step)
    area = np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)/2
    return dict(summary(rows,ever,a.faces[keep_a],area[keep_a]),part=part,other=other,clip=clip_name,designed_pairs=len(designed),
                left_out_triangles=int(root_a.sum()+root_b.sum()),worst_pairs=sorted(([int(keep_a[i]),int(keep_b[j]),round(1000*d,3)] for (i,j),d in ever.items()),key=lambda r:-r[2])[:10])


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("character",type=Path)
    parser.add_argument("part")
    parser.add_argument("other")
    parser.add_argument("report",type=Path)
    parser.add_argument("--clip")
    parser.add_argument("--step-mm",type=float,default=2)
    parser.add_argument("--poses",type=Path,help="Recorded bone positions from tools/record_motion.gd")
    args = parser.parse_args()
    try:
        require(.1<=args.step_mm<=50,"Use a step of 0.1 to 50 mm")
        blob = args.character.read_bytes()
        names = [args.clip] if args.clip else [c["name"] for c in Rig(blob).d["animations"] if not c["name"].startswith("face-")]
        poses = json.loads(args.poses.read_text()) if args.poses else None
        names = names[:1] if poses else names
        out = dict(source=hashlib.sha256(blob).hexdigest(),step_mm=args.step_mm,clips=[check(blob,args.part,args.other,n,step=args.step_mm/1000,poses=poses) for n in names])
        with open(args.report,"x") as f:
            json.dump(out,f,indent=2)
        print(json.dumps(out,indent=2))
    except (ValueError, KeyError, OSError, ImportError, StopIteration) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
