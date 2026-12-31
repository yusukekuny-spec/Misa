"""How well tools/calibrate_views.py finds a camera, tried where the right answer is known. Needs NumPy, SciPy and Pillow.

python3 tools/camera_proof.py CHARACTER.glb REPORT.json [--quick] [--fine]

Outlines of the character are drawn with cameras between the steps of the search: turned, further away, larger, shifted,
one at a time and all together. The search gets only the outline. Reported is how far points of the real surface then
land from where they belong, for the whole figure and for the head alone, and whether the head can be trusted at all.
Then two traps: the shape used for the search is wrong (a wider jaw), and a view the search never saw.
The same cameras must be used for both sides of every comparison; this measures how much a refitted one would hide.
"""
import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path

import numpy as np

if __package__:
    from . import calibrate_views as cal, refine
else:
    import calibrate_views as cal
    import refine

GRID = (512,512)
VIEWS = {"front":0,"left":90,"back":180,"right":270}


def surface(blob):
    """All parts of a character at rest as one mesh."""
    names = [n["name"] for n in json.loads(blob[20:20+int.from_bytes(blob[12:16],"little")])["nodes"] if "mesh" in n and "_LOD" not in n["name"]]
    points,faces,start = [],[],0
    for n in names:
        m = refine.Model(blob,n)
        points.append(m.xyz.astype(float))
        faces.append(m.faces+start)
        start += len(m.xyz)
    points,back = np.unique(np.concatenate(points),axis=0,return_inverse=True)
    return points,back.ravel()[np.concatenate(faces)]


def truth(points, view, turn=0., fov=20., size=1., dx=0., dy=0., grid=GRID):
    """A camera nobody tells the search about: 3x4 matrix in grid pixels."""
    p = cal.projection(points,VIEWS.get(view,view)+turn,fov)
    uv = cal.project(points,p)
    factor = .8*grid[0]*size/np.ptp(uv[:,1])
    shift = np.array(grid[::-1])/2+[dx,dy]-factor*(uv.max(0)+uv.min(0))/2
    p[:2] = p[:2]*factor+shift[:,None]*p[2]
    return p


def error(points, head, a, b):
    """Distances on the picture between the same surface points under two cameras, in 1/1000 of the figure's height."""
    u,v = cal.project(points,a),cal.project(points,b)
    tall = np.ptp(u[:,1])
    d = np.linalg.norm(u-v,axis=1)/tall*1000
    # What is left when the head alone is laid over the head: this is what a face comparison would see.
    inner = (u-v)[head]-(u-v)[head].mean(0)
    return dict(figure_median=float(np.median(d)),figure_worst=float(d.max()),head_median=float(np.median(d[head])),
                head_worst=float(d[head].max()),inside_head_worst=float((np.linalg.norm(inner,axis=1)/tall*1000).max()))


def trial(points, faces, head, view, model=None, fine=False, **camera):
    real = truth(points,view,**camera)
    target = cal.silhouette(cal.project(points,real),faces,GRID)
    row,_ = cal.fit(points if model is None else model,faces,target,view,GRID[::-1],fine=fine)
    out = dict(view=view,camera=camera,found_turn=row["azimuth_deg"]-VIEWS[view],found_fov=row["equivalent_fov_deg"],
               overlap=row["fitted_iou"],flags=row["flags"])
    return dict(out,**error(points,head,real,np.array(row["projection"]))),np.array(row["projection"])


def wide_jaw(points, top, tall):
    """The same head with cheeks and jaw 8 % wider."""
    low,high = top-.115*tall,top-.05*tall
    y = points[:,1]
    k = np.interp(y,[low,low+.02*tall,high-.02*tall,high],[0,1,1,0])*(np.abs(points[:,0])<.07*tall)
    out = points.copy()
    out[:,0] *= 1+.08*k
    return out


def one(job):
    return trial(*job[:-1],**job[-1])


def prove(blob, quick=False, fine=False, run=map):
    points,faces = surface(blob)
    tall,top = np.ptp(points[:,1]),points[:,1].max()
    head = points[:,1]>top-.13*tall
    sweeps = dict(turn=(-4.5,-1.5,1.5,4.5),fov=(5.,15.,25.,35.),size=(.9,1.1),dx=(-7.3,7.3),dy=(-5.4,5.4))
    if quick:
        sweeps = dict(turn=(-4.5,1.5),fov=(25.,))
    jobs = []
    for view in ("front","left") if quick else VIEWS:
        jobs += [(view,{})]+[(view,{name:v}) for name,values in sweeps.items() for v in values]+[(view,dict(turn=2.3,fov=27.,size=.95,dx=5.,dy=-4.))]
    rows = [r[0] for r in run(one,[(points,faces,head,view,None,fine,camera) for view,camera in jobs])]
    alone = {name:{k:float(max(r[k] for r in rows if set(r["camera"])=={name})) for k in ("figure_worst","head_worst","inside_head_worst")} for name in sweeps}
    # An unseen view: camera distance and turn learned at the four sides, used half way between them.
    learned = [r for r in rows if len(r["camera"])>1]
    turn,fov = np.mean([r["found_turn"] for r in learned]),np.mean([r["found_fov"] for r in learned])
    real,guess = (truth(points,45,turn=a,fov=b) for a,b in ((2.3,27.),(turn,fov)))
    unseen = dict(learned_turn=float(turn),learned_fov=float(fov),**error(points,head,real,guess))
    # A wrong head: does the camera move to hide it?
    wrong = wide_jaw(points,top,tall)
    trap = {}
    for view in ("front",) if quick else ("front","left"):
        _,own = trial(points,faces,head,view,fine=fine,model=wrong,turn=1.)
        _,good = trial(points,faces,head,view,fine=fine,turn=1.)
        u = lambda p,c: cal.project(p,c)[head]
        size = np.ptp(cal.project(points,good)[:,1])
        real = np.linalg.norm(u(wrong,good)-u(points,good),axis=1)/size*1000
        seen = np.linalg.norm(u(wrong,own)-u(points,good),axis=1)/size*1000
        trap[view] = dict(defect_with_common_camera=float(real.max()),defect_with_its_own_camera=float(seen.max()))
    return dict(unit="1/1000 of the figure's height on the picture; for 1.8 m that is 1.8 mm",fine=fine,grid=list(GRID),trials=len(rows),
                worst_figure=max(r["figure_worst"] for r in rows),worst_head=max(r["head_worst"] for r in rows),
                worst_inside_head=max(r["inside_head_worst"] for r in rows),
                worst_turn_error=max(abs(r["found_turn"]-r["camera"].get("turn",0)) for r in rows),
                boundary_hits=sum("search boundary reached" in r["flags"] for r in rows),alone=alone,unseen_view=unseen,wrong_shape=trap,rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("character",type=Path)
    parser.add_argument("report",type=Path)
    parser.add_argument("--quick",action="store_true")
    parser.add_argument("--fine",action="store_true",help="Try the search that goes on between its steps")
    args = parser.parse_args()
    try:
        refine.require(not args.report.exists(),"Use a new report file")
        blob = args.character.read_bytes()
        with multiprocessing.Pool() as pool:
            out = prove(blob,args.quick,args.fine,pool.map)
        out["character"] = hashlib.sha256(blob).hexdigest()
        args.report.write_text(json.dumps(out,indent=2))
        print(json.dumps({k:v for k,v in out.items() if k!="rows"},indent=2))
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
