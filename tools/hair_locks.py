"""Find the separate locks of a split hair part, say where each one grows and which way it hangs, and make each its own mesh.

python3 tools/hair_locks.py CHARACTER.glb NEW_DIRECTORY [--part Hair]     find and split
python3 tools/hair_locks.py --check locks.json CHARACTER.glb              check an edited locks.json against the hair

Works on the last file of the chain (after --compose, --hairstyle, --hair-sway). A lock is a piece that hangs together only
through its root and is longer than it is thick around. `locks.json` has for each lock a name that stays the same when the
file is written again, the triangles, the root, the centre line from root to tip, length and width. Edit it, check it, and
pass it back with --locks. --without NAME leaves a lock out.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import refine
    from .hair_regions import Surface
    from .hair_sway import graph, skull, tail
    from .hairstyle import binds
else:
    import refine
    from hair_regions import Surface
    from hair_sway import graph, skull, tail
    from hairstyle import binds

require = refine.require
SHORTEST = .05      # metres
SLIM = .9           # length over girth from which a piece counts as a lock
STEP = .004


def distance_from_crown(s, centre, tall):
    """Way over the hair from the top of the head, per point. Islands start at their point nearest to the skull."""
    from scipy.sparse.csgraph import connected_components, dijkstra
    g = graph(s.points,s.tri)
    used = np.unique(s.tri)
    top = centre+[0,.45*tall,0]
    near = np.linalg.norm(s.points-top,axis=1)
    piece = connected_components(g,directed=False)[1]
    seeds = []
    for k in np.unique(piece[used]):
        mine = used[piece[used]==k]
        seeds.append(mine[near[mine].argmin()] if near[mine].min()>.03 else mine[near[mine]<near[mine].min()+.012])
    d = np.full(len(s.points),np.inf)
    for seed in seeds:
        d = np.minimum(d,dijkstra(g,indices=np.atleast_1d(seed),min_only=True))
    d[~np.isfinite(d)] = 0
    return d


def ponytail(s, centre, tall, neck):
    """Triangles of the one big tail that --hair-sway finds too, from the hair tie down. None without one."""
    try:
        chosen = tail(s.points,s.tri,centre,.47*tall,neck)[0]
    except ValueError:
        return None
    ids = np.flatnonzero(chosen[s.tri].all(1))
    return ids if len(ids) and len(ids)<len(s.tri) else None


def below(s, big, other, neck):
    """The tail with the loose hair under the head that hangs on it: --hair-sway leaves out what lies in front of the ears."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    may = s.centre[:,1]<neck
    may[big] = True
    may[other] = False
    link = may[s.a]&may[s.b]
    n = len(s.tri)
    part = connected_components(coo_matrix((np.ones(link.sum()),(s.a[link],s.b[link])),shape=(n,n)),directed=False)[1]
    share = np.bincount(part[big],minlength=part.max()+1)
    return np.flatnonzero(may&(part==share.argmax()))


def find(s, far):
    """Triangles of each lock. far: way from the crown per point."""
    value = far[s.tri].mean(1)
    level = np.floor(value/STEP).astype(int)
    order = np.argsort(-level,kind="stable")
    n = len(value)
    links = [[] for _ in range(n)]
    for a,b in zip(s.a.tolist(),s.b.tolist()):
        links[a].append(b)
        links[b].append(a)
    group = np.full(n,-1)
    members,girth,best,tips,kids = {},{},{},{},{}
    fresh = 0
    def judge(k, lev):
        """Longest compared with its thickest place so far?"""
        around = max(sum(girth[k][i:i+3])/3 for i in range(max(0,len(girth[k])-2)))/STEP if len(girth[k])>2 else 0
        length = (tips[k]-lev)*STEP
        if length>=SHORTEST and around>0 and length/around>=SLIM:
            best[k] = (length/around,len(members[k]),length)
    def settle(k):
        """A piece as one lock, or the locks inside it if it is hardly longer than they are."""
        slim,count,length = best[k]
        inner = kids[k]
        if slim and length>=1.5*max([v[1] for v in inner],default=0):
            return [(members[k][:count],length)]
        return inner
    i = 0
    while i<n:
        lev = level[order[i]]
        j = i
        while j<n and level[order[j]]==lev:
            j += 1
        band = {}
        # Join this slice to the pieces above it.
        for f in order[i:j].tolist():
            near = {group[x] for x in links[f] if group[x]>=0}
            if not near:
                k = fresh
                fresh += 1
                members[k],girth[k],best[k],tips[k],kids[k] = [],[],(0,0,0),lev+1,[]
            else:
                k = max(near,key=lambda q:(tips[q],-q))
                for q in near-{k}:
                    # Two pieces meet. If both are locks, what follows is their common root, and may be a longer lock.
                    other = settle(q)
                    if other:
                        kids[k] = settle(k)+other
                        best[k] = (0,0,0)
                    for x in members[q]:
                        group[x] = k
                    members[k] += members[q]
                    band[k] = band.get(k,0)+band.pop(q,0)
                    for t in (members,girth,best,tips,kids):
                        t.pop(q)
            group[f] = k
            members[k].append(f)
            band[k] = band.get(k,0)+s.area[f]
        for k in band:
            girth[k].append(band[k])
            judge(k,lev)
        i = j
    out = []
    for k in members:
        for ids,length in settle(k):
            if s.area[ids].sum()>=1e-4:
                out.append(np.array(sorted(ids)))
    return out


def line(s, far, ids, parts=8):
    """Centre line from root to tip and half widths."""
    v = far[s.tri[ids]].mean(1)
    lo,hi = v.min(),v.max()
    marks = np.linspace(lo,hi,parts+1)
    c,w,points,wide = s.centre[ids],s.area[ids],[],[]
    for m in marks:
        near = np.exp(-((v-m)/((hi-lo)/parts/1.6))**2)*w+1e-15
        p = (c*near[:,None]).sum(0)/near.sum()
        points.append(p)
        wide.append(float(np.sqrt((((c-p)**2).sum(1)*near).sum()/near.sum())))
    return np.array(points),wide


def border(s, inside):
    """Middle of the edge where these triangles meet other hair, or None."""
    cutting = inside[s.a]!=inside[s.b]
    if not cutting.any():
        # Touching at corners only.
        both = np.intersect1d(s.tri[inside],s.tri[~inside])
        return s.points[both].mean(0) if len(both) else None
    mid = (s.centre[s.a[cutting]]+s.centre[s.b[cutting]])/2
    return np.average(mid,axis=0,weights=s.length[cutting])


def region(root, tip, centre, tall):
    side = "L" if tip[0]>centre[0] else "R"
    if tip[2]<centre[2]-.1*tall and np.linalg.norm(tip-centre)>.75*tall:
        return "Tail"
    if tip[2]>centre[2]+.2*tall and abs(tip[0]-centre[0])<.25*tall:
        return "Fringe"
    return "Side"+side if tip[2]>centre[2]-.1*tall else "Back"+side


def describe(model, s, far, sets, centre, tall):
    rows = []
    for ids in sets:
        inside = np.zeros(len(s.tri),bool)
        inside[ids] = True
        points,wide = line(s,far,ids)
        root = border(s,inside)
        length = float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum())
        rows.append(dict(region=region(points[0],points[-1],centre,tall),root=(points[0] if root is None else root).round(5).tolist(),
                         line=points.round(5).tolist(),direction=((points[1]-points[0])/np.linalg.norm(points[1]-points[0])).round(4).tolist(),
                         length_m=round(length,4),half_width_m=[round(v,4) for v in wide],attached=root is not None,
                         motion="rigid",triangles=ids.tolist()))
    # Names go by place and length, not by the order of triangles in the file.
    rows.sort(key=lambda r:(r["region"],-r["length_m"],r["root"]))
    count = {}
    for r in rows:
        count[r["region"]] = count.get(r["region"],0)+1
        r["name"] = f"Hair{r['region']}{count[r['region']]}"
    return rows


def locate(model):
    names,bind = binds(model)
    require("Head" in names,"No bone called Head")
    s = Surface(model)
    joint = bind[names.index("Head")][:3,3]
    return s,*skull(s.points,joint),joint[1]


def locks(model):
    s,centre,tall,neck = locate(model)
    far = distance_from_crown(s,centre,tall)
    sets,big = find(s,far),ponytail(s,centre,tall,neck)
    # A tail that touches the head further down has no slim root of its own. It is cut where it leaves the skull.
    if big is not None and not any(s.area[np.intersect1d(ids,big)].sum()>.5*s.area[big].sum() for ids in sets):
        sets = [big]+[ids for ids in sets if len(np.intersect1d(ids,big))<.1*len(ids)]
        sets[1:] = [np.setdiff1d(ids,big) for ids in sets[1:]]
        sets[0] = below(s,big,np.concatenate(sets[1:]) if sets[1:] else np.array([],int),neck)
    require(sets,"No separate locks found")
    return describe(model,s,far,sets,centre,tall)


def check(model, rows):
    """Problems of a (possibly edited) list of locks, as sentences."""
    s,*_ = locate(model)
    out,taken,names = [],np.zeros(len(s.tri),int),set()
    for r in rows:
        name,ids = r["name"],np.asarray(r["triangles"])
        if name in names:
            out.append(f"{name}: the name is used twice")
        names.add(name)
        if ids.ndim!=1 or ids.dtype.kind not in "iu" or not len(ids) or ids.min()<0 or ids.max()>=len(taken) or len(np.unique(ids))!=len(ids):
            out.append(f"{name}: invalid triangles")
            continue
        if taken[ids].any():
            out.append(f"{name}: shares triangles with another lock")
        taken[ids] += 1
        inside = np.zeros(len(taken),bool)
        inside[ids] = True
        points = np.asarray(r["line"],float)
        if points.ndim!=2 or points.shape[1:]!=(3,) or len(points)<2 or not np.isfinite(points).all():
            out.append(f"{name}: invalid centre line")
            continue
        at = border(s,inside)
        if at is None:
            if r.get("attached",True):
                out.append(f"{name}: hangs on nothing")
            continue
        first,last = np.linalg.norm(points[0]-at),np.linalg.norm(points[-1]-at)
        if first>last:
            out.append(f"{name}: the centre line runs from tip to root")
        elif first>.5*np.linalg.norm(np.diff(points,axis=0),axis=1).sum():
            out.append(f"{name}: the centre line does not start at the root")
        if np.linalg.norm(np.asarray(r["root"],float)-at)>.02:
            out.append(f"{name}: the root is {1000*np.linalg.norm(np.asarray(r['root'],float)-at):.0f} mm from where the lock is attached")
    return out


def split(model, rows, part):
    """Every lock its own mesh and node. Points, weights and pictures are copied, not changed."""
    bad = check(model,rows)
    require(not bad,"; ".join(bad))
    report = refine.separate(model,dict(source_sha256=model.digest,parts={r["name"]:r["triangles"] for r in rows}))["parts"]
    model.doc["meshes"][model.mesh]["name"] = part
    for r in rows:
        node = next(n for n in model.doc["nodes"] if n.get("name")==r["name"])
        node["extras"] = dict(hair_lock={k:v for k,v in r.items() if k not in ("triangles","name")})
    report[part] = report.pop("Body")
    return report


def without(model, names):
    """Take these locks out of the scene. Everything else stays byte for byte, and so do the locks' own data."""
    d = model.doc
    for name in names:
        at = [i for i,n in enumerate(d["nodes"]) if n.get("name")==name and "hair_lock" in n.get("extras",{})]
        require(len(at)==1,f"No lock called {name}")
        for holder,key in [(n,"children") for n in d["nodes"]]+[(n,"nodes") for n in d.get("scenes",[])]:
            if at[0] in holder.get(key,[]):
                holder[key].remove(at[0])
                if not holder[key]:
                    del holder[key]


def picture(model, rows, path):
    from PIL import Image, ImageDraw
    import colorsys
    if __package__:
        from . import face_probe
    else:
        import face_probe
    s = Surface(model)
    x = model.xyz.astype(float)
    colour = np.tile(np.array([150,150,155.]),(len(model.faces),1))
    for i,r in enumerate(rows):
        colour[r["triangles"]] = np.array(colorsys.hsv_to_rgb((i*.382)%1,.75,.95))*255
    mid,span = (x.min(0)+x.max(0))/2,1.1*np.ptp(x,axis=0).max()
    tiles = []
    for right,near in (((1,0,0),(0,0,1)),((-1,0,0),(0,0,-1)),((0,0,-1),(1,0,0)),((0,0,1),(-1,0,0))):
        flat = lambda p:np.column_stack(((p-mid)@np.array(right),mid[1]-p[:,1]))*600/span+300
        tri,_,_ = face_probe.rasterize(flat(x),-(x@np.array(near,float)),model.faces,(600,600))
        a = np.full((600,600,3),45,np.uint8)
        hit = tri>=0
        a[hit] = colour[tri[hit]]*(.4+.6*np.abs(s.normal[tri[hit]]@np.array(near)))[:,None]
        im = Image.fromarray(a)
        d = ImageDraw.Draw(im)
        for r in rows:
            p = flat(np.array(r["line"]))
            d.line([tuple(v) for v in p],fill=(255,255,255),width=2)
            d.ellipse([*(p[0]-4),*(p[0]+4)],fill=(255,255,255))
            d.text(tuple(p[-1]+[4,-4]),r["name"][4:],fill=(255,255,255))
        tiles.append(np.asarray(im))
    Image.fromarray(np.concatenate(tiles,1)).save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path,nargs="?")
    p.add_argument("--part",default="Hair")
    p.add_argument("--locks",type=Path,help="Reviewed locks.json to split by")
    p.add_argument("--without",nargs="+",default=[],metavar="NAME",help="Leave these locks out, such as HairSideL1")
    p.add_argument("--check",type=Path,help="Only check this locks.json")
    args = p.parse_args()
    try:
        blob = args.source.read_bytes()
        digest = hashlib.sha256(blob).hexdigest()
        model = refine.Model(blob,args.part)
        given = args.check or args.locks
        rows = None
        if given:
            plan = json.loads(given.read_text())
            require(plan["source_sha256"]==digest,"These locks belong to another file")
            rows = plan["locks"]
        if args.check:
            bad = check(model,rows)
            print("\n".join(bad) or f"{len(rows)} locks are fine")
            raise SystemExit(bool(bad))
        require(args.output is not None and not args.output.exists(),"Name a new output folder")
        rows = rows or locks(model)
        sheet = refine.Model(blob,args.part)
        report = split(model,rows,args.part)
        without(model,args.without)
        out = model.encode()
        args.output.mkdir(mode=0o700)
        picture(sheet,rows,args.output/"locks.png")
        (args.output/"locks.json").write_text(json.dumps(dict(schema=1,source_sha256=digest,part=args.part,locks=rows)))
        (args.output/"locks-preview.glb").write_bytes(out)
        (args.output/"report.json").write_text(json.dumps(dict(source=digest,candidate=hashlib.sha256(out).hexdigest(),parts=report,left_out=args.without,visual_approval=False),indent=2))
    except (ValueError,KeyError,TypeError,OSError,ImportError) as exc:
        raise SystemExit("Hair locks stopped: "+str(exc))
    for r in rows:
        print(f"{r['name']:14} {1000*r['length_m']:5.0f} mm  {len(r['triangles'])} triangles")


if __name__=="__main__":
    main()
