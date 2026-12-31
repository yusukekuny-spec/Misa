"""Bring a head closer to pictures from several sides with a few smooth movements. Opt-in; the input file stays as it is.

python3 tools/fit_views.py CHARACTER.glb JOB.json NEW_DIRECTORY

JOB.json: {"views": {"front": {"picture": "front.png", "projection": [[..],[..],[..]], "use": "fit"},
                     "left": {..., "use": "fit"}, "right": {..., "use": "judge"}}}
`projection` is a 3x4 matrix from tools/calibrate_views.py, or known: it is never changed here, so a camera cannot hide
what is wrong with the shape. Pictures marked "judge" are not looked at while fitting; the result has to be better there
too, or nothing is written.

Only the outline is used, and only where bare skin makes it: rows where hair or clothes stand in front are left out and
counted. Eight movements exist, the same on both sides of the face: jaw and cheek width, chin forward and down, nose
forward and up, lips and brow forward. Both eyes, the line between the lips and the neck are held.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import calibrate_views as cal, refine
    from .assemble import normals
    from .motion import Rig
    from .outfits import pieces
    from .suggest_landmarks import lab
else:
    import calibrate_views as cal
    import refine
    from assemble import normals
    from motion import Rig
    from outfits import pieces
    from suggest_landmarks import lab

require = refine.require
NAMES = ("jaw width","cheek width","chin forward","chin down","nose forward","nose up","lips forward","brow forward")
FINE = 3                            # pictures and drawn outlines are enlarged this much, for steps below one pixel
LIMIT = .15                         # of the eye distance: how far any movement may reach
BANDS = {"brow":(.35,-.25),"nose":(-.25,-.85),"lips":(-.85,-1.22),"chin":(-1.22,-1.9)}      # heights in eye distances from the eyes


def fields(x, left, right):
    """Displacement of every point for each movement at strength 1 m, from smooth bumps placed by the eyes."""
    mid,d = (left+right)/2,np.linalg.norm(left-right)
    q = (x-mid)/d                                   # right-left, up, forward in eye distances
    side = np.sign(q[:,0])*(1-np.exp(-(q[:,0]/.35)**2))
    bump = lambda at,size: np.exp(-(((q-at)/size)**2).sum(1))
    wide = lambda at,size: np.exp(-(((np.abs(q[:,0])-at[0])/size[0])**2+((q[:,1]-at[1])/size[1])**2+((q[:,2]-at[2])/size[2])**2))
    X,Y,Z = np.eye(3)
    out = [(side*wide((.75,-1.25,-.1),(.55,.45,.9)))[:,None]*X,(side*wide((.95,-.7,-.1),(.5,.45,.9)))[:,None]*X,
           bump((0,-1.45,.3),(.6,.22,.8))[:,None]*Z,bump((0,-1.6,.2),(.8,.35,.9))[:,None]*-Y,
           bump((0,-.6,.75),(.3,.35,.45))[:,None]*Z,bump((0,-.6,.75),(.3,.35,.45))[:,None]*Y,
           bump((0,-1.04,.5),(.55,.24,.6))[:,None]*Z,bump((0,.45,.35),(.9,.4,.6))[:,None]*Z]
    # Held: round each eye, and everything below the jaw.
    keep = np.ones(len(x))
    for e in (left,right):
        r = np.linalg.norm(x-e,axis=1)/d
        keep *= 1-np.exp(-(r/.38)**4)
    drop = np.clip((q[:,1]+2.25)/.35,0,1)
    keep *= drop*drop*(3-2*drop)
    return np.stack(out)*keep[None,:,None]


def edges(mask):
    """First and last filled pixel border of every row, nan for empty rows."""
    any_ = mask.any(1)
    first = np.where(any_,mask.argmax(1),np.nan).astype(float)
    last = np.where(any_,mask.shape[1]-mask[:,::-1].argmax(1),np.nan)
    return np.stack((first,last),1).astype(float)


class View:
    def __init__(self, name, picture, projection, use, head):
        from PIL import Image
        self.name,self.use = name,use
        self.camera = np.array(projection,float)
        require(self.camera.shape==(3,4) and np.isfinite(self.camera).all(),"Expected a 3x4 projection for "+name)
        uv = cal.project(head,self.camera)
        pad = .15*np.ptp(uv[:,1])
        lo,hi = np.floor(uv.min(0)-pad).astype(int),np.ceil(uv.max(0)+pad).astype(int)
        image = Image.open(io.BytesIO(picture)).convert("RGBA")
        lo,hi = np.maximum(lo,0),np.minimum(hi,image.size)
        require((hi-lo).min()>=64,"The head is too small in the picture from the "+name)
        crop = image.crop((*lo,*hi))
        crop = crop.resize((crop.width*FINE,crop.height*FINE),Image.Resampling.BICUBIC)
        self.shape = (crop.height,crop.width)
        self.camera = np.array([[FINE,0,-FINE*lo[0]],[0,FINE,-FINE*lo[1]],[0,0,1.]])@self.camera
        a = np.asarray(crop)
        colour = lab(crop)
        if a[...,3].min()>250:
            back = np.median(np.asarray(lab(image.crop((0,0,image.width,max(2,image.height//60))))).reshape(-1,3),0)
            mask = np.linalg.norm(colour-back,axis=2)>9
        else:
            mask = a[...,3]>127
        self.target = edges(mask)
        # Whose outline is it? The colour a little behind it decides.
        r = np.arange(self.shape[0])
        self.colour = np.full((*self.target.shape,3),np.nan)
        for k,sign in ((0,1),(1,-1)):
            for step in (3,5,7):
                c = np.nan_to_num(self.target[:,k]).astype(int)+sign*step*FINE//2-(k==1)
                ok = np.isfinite(self.target[:,k])&(c>=0)&(c<self.shape[1])
                self.colour[ok,k] = colour[r[ok],c[ok]] if step==3 else np.minimum(self.colour[ok,k],colour[r[ok],c[ok]])
        # Rows measure sideways. Where the outline lies flat, as under the jaw, the real distance is much shorter.
        t = np.nan_to_num(self.target)
        slope = np.stack([np.gradient(np.convolve(np.pad(t[:,k],FINE*2,"edge"),np.ones(4*FINE+1)/(4*FINE+1),"valid")) for k in (0,1)],1)
        self.across = 1/np.sqrt(1+slope**2)
        self.pixel = np.linalg.norm(cal.project(head[:1]+[0,.001,0],self.camera)-cal.project(head[:1],self.camera))      # per mm

    def choose(self, tone, points, faces, skin, left, right):
        """Rows that count: skin on the picture, and skin on the model too."""
        hue = lambda c: np.arctan2(c[...,2],c[...,1])
        near = (np.abs(np.angle(np.exp(1j*(hue(self.colour)-hue(tone)))))<.7)&(np.hypot(self.colour[...,1],self.colour[...,2])>.45*np.hypot(*tone[1:]))
        whole,bare = self.draw(points,faces),self.draw(points,faces[skin])
        own = np.abs(whole-bare)<1.5
        mid,d = (left+right)/2,np.linalg.norm(left-right)
        heights = cal.project(mid+np.outer([.35,-1.9],[0,d,0]),self.camera)[:,1]
        r = np.arange(self.shape[0])
        inside = (r>heights.min())&(r<heights.max())
        facing = np.array([True,True])
        nose = cal.project(np.stack((mid,mid+[0,0,d])),self.camera)
        if abs(nose[1,0]-nose[0,0])>.5*d*1000*self.pixel:
            facing = np.array([nose[1,0]<nose[0,0],nose[1,0]>nose[0,0]])          # from the side only the face, not the back of the head
        top,low = np.sort(cal.project(mid-np.outer([1.4,2.],[0,d,0]),self.camera)[:,1]).astype(int)
        for k in (0,1) if not facing.all() else ():              # under the jaw the neck begins, which stays as it is
            turn = top+int(np.argmin(self.across[top:low,k]))
            near[turn-2*FINE:,k] = False
        self.use_rows = near&own&inside[:,None]&facing&np.isfinite(self.target)&(self.across>.35)
        self.left_out = int((inside[:,None]&facing&np.isfinite(self.target)&~self.use_rows).sum())
        y = cal.project(mid+np.outer([v for b in BANDS.values() for v in b],[0,d,0]),self.camera)[:,1].reshape(-1,2)
        self.band = {n:(r>a)&(r<=b) for n,(a,b) in zip(BANDS,y)}

    def draw(self, points, faces):
        return edges(cal.silhouette(cal.project(points,self.camera),faces,self.shape))

    def gap(self, points, faces):
        """Millimetres between both outlines, one number for each counted row."""
        e = self.draw(points,faces)-self.target
        e[~np.isfinite(e)] = 20*self.pixel
        return e*self.across/self.pixel

    def bands(self, points, faces):
        e = self.gap(points,faces)
        return {n:float(np.sqrt((e[self.use_rows&m[:,None]]**2).mean())) for n,m in self.band.items() if (self.use_rows&m[:,None]).sum()>=6*FINE}


def optimise(points, faces, move, views, limit, rounds=8):
    """Gauss-Newton with a robust weight for each row and a pull back to the start. Every accepted step is kept in the log."""
    p = np.zeros(len(move))
    step = .0015
    log = []
    at = lambda p: points+np.tensordot(p,move,1)
    def residual(p):
        x = at(p)
        parts = [v.gap(x,faces)[v.use_rows]/np.sqrt(max(1,v.use_rows.sum())) for v in views]
        return np.concatenate(parts)
    def cost(e, p):
        n = np.concatenate([np.full(v.use_rows.sum(),np.sqrt(max(1,v.use_rows.sum()))) for v in views])
        s = np.abs(e*n)
        return float((np.where(s<2,s**2,4*s-4)/n**2).sum()),float(.02*(p*1000)@(p*1000))
    e = residual(p)
    fit,pull = cost(e,p)
    log.append(dict(outline=fit,pull=pull))
    damp = .05
    for _ in range(rounds):
        n = np.concatenate([np.full(v.use_rows.sum(),np.sqrt(max(1,v.use_rows.sum()))) for v in views])
        w = 1/np.maximum(1,np.abs(e*n)/2)
        J = np.stack([(residual(p+step*u)-residual(p-step*u))/(2*step*1000) for u in np.eye(len(p))],1)
        done = True
        for _ in range(4):
            A = J.T@(w[:,None]*J)+np.eye(len(p))*(.02+damp)
            new = np.clip(p*1000-np.linalg.solve(A,J.T@(w*e)+.02*p*1000),-limit*1000,limit*1000)/1000
            trial = residual(new)
            a,b = cost(trial,new)
            if a+b<fit+pull-1e-4:
                better = fit+pull-a-b
                p,e,fit,pull,damp = new,trial,a,b,damp/3
                log.append(dict(outline=fit,pull=pull))
                done = better<1e-3
                break
            damp *= 4
        if done:
            break
    return p,log


def broken(old, new, faces):
    """Triangles that turned over or nearly vanished."""
    a,b = (np.cross(x[faces[:,1]]-x[faces[:,0]],x[faces[:,2]]-x[faces[:,0]]) for x in (old,new))
    la,lb = np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1)
    return int(((la>1e-12)&(((a*b).sum(1)<.3*la*lb)|(lb<.2*la))).sum())


def head_parts(blob):
    roles = pieces(blob)
    require("face" in roles.values(),"This needs a character made of separate pieces, with a face")
    return [n for n,r in roles.items() if r in ("face","mouth")],[n for n,r in roles.items() if r not in ("face","mouth") and "_LOD" not in n]


def run(blob, views, tone=None, tolerance=.35):
    """(new file or None, report). `views`: [(name, picture bytes, projection, "fit" or "judge")]."""
    rig = Rig(blob)
    left,right = (rig.rest[n][:3,3] for n in ("LeftEye","RightEye"))
    d = np.linalg.norm(left-right)
    parts,others = head_parts(blob)
    models = {n:refine.Model(blob,n) for n in parts+others}
    points = np.concatenate([m.xyz for m in models.values()]).astype(float)
    start = np.cumsum([0]+[len(m.xyz) for m in models.values()])
    where = {n:slice(a,b) for n,a,b in zip(models,start,start[1:])}
    faces = np.concatenate([m.faces+a for m,a in zip(models.values(),start)])
    skin = np.concatenate([np.full(len(m.faces),n in parts or pieces(blob)[n]=="body") for n,m in models.items()])
    near = points[(points[:,1]>(left+right)[1]/2-2.6*d)&(np.linalg.norm(points-(left+right)/2,axis=1)<3.5*d)]
    looks = [View(n,p,c,u,near) for n,p,c,u in views]
    require(len({hashlib.sha256(p).hexdigest() for _,p,_,_ in views})==len(views),"The same picture is used twice")
    fitting,judges = [v for v in looks if v.use=="fit"],[v for v in looks if v.use=="judge"]
    require(fitting and judges and len(fitting)+len(judges)==len(looks),'Mark the pictures "fit" or "judge", at least one of each')
    if tone is None:
        front = next((v for v in fitting if v.name=="front"),None)
        require(front is not None,"Give the skin colour, or fit the front view")
        # Below the eyes, seen from the front.
        tone = np.median([cheek(p,c,e,d) for n,p,c,_ in views if n=="front" for e in (left,right)],axis=0)
    tone = np.asarray(tone,float)
    for v in looks:
        v.choose(tone,points,faces,skin,left,right)
        require(v.use_rows.sum()>=20*FINE,"Too little bare skin along the outline from the "+v.name)
    move = np.zeros((len(NAMES),len(points),3))
    for n in parts:
        move[:,where[n]] = fields(points[where[n]],left,right)
    limit = LIMIT*d
    p,log = optimise(points,faces,move,fitting,limit)
    report = dict(movements_mm={n:float(1000*x) for n,x in zip(NAMES,p)},steps=log,tolerance_mm=tolerance,views={},visual_approval=False)
    problems = []
    for share in (1.,.6,.3):
        new = points+np.tensordot(share*p,move,1)
        problems = []
        if any(broken(points[where[n]],new[where[n]],models[n].faces) for n in parts):
            problems.append("triangles turn over")
        for v in looks:
            a,b = v.bands(points,faces),v.bands(new,faces)
            report["views"][v.name] = dict(use=v.use,rows=int(v.use_rows.sum()),rows_left_out=v.left_out,before_mm=a,after_mm=b)
            problems += [f"{k} gets worse from the {v.name}" for k in a if b[k]>a[k]+tolerance]
        total = lambda key: np.mean([np.mean(list(r[key].values())) for r in report["views"].values() if r["use"]=="judge"])
        if total("after_mm")>total("before_mm")-.05:
            problems.append("no gain in the pictures that were kept back")
        if not problems:
            break
    report.update(share=share,problems=problems,accepted=not problems)
    if problems:
        return None,report
    out = refine.Model(blob,parts[0])
    for n in parts:
        m = refine.Model(out.encode(),n)
        x = new[where[n]]
        # Shading turns with the surface, across texture seams too.
        first,weld = np.unique(m.xyz,axis=0,return_index=True,return_inverse=True)[1:]
        weld = weld.ravel()
        change = normals(x[first],weld[m.faces])[weld]-normals(m.xyz[first].astype(float),weld[m.faces])[weld]
        old = m.read(m.attrs["NORMAL"],"VEC3").astype(float)+change
        m.attrs["POSITION"] = m.append_array(x.astype("<f4"),"VEC3",5126,34962)
        m.doc["accessors"][m.attrs["POSITION"]].update(min=x.astype("f4").min(0).tolist(),max=x.astype("f4").max(0).tolist())
        m.attrs["NORMAL"] = m.append_array((old/np.linalg.norm(old,axis=1,keepdims=True).clip(1e-9)).astype("<f4"),"VEC3",5126,34962)
        m.prim["attributes"] = m.attrs
        out = m
    return out.encode(),report


def cheek(picture, camera, eye, d):
    from PIL import Image
    image = Image.open(io.BytesIO(picture)).convert("RGBA")
    x,y = cal.project(np.array([eye-[0,.42*d,0]]),np.array(camera,float))[0]
    r = max(1,int(.07*d*np.linalg.norm(np.array(camera)[1,:3])))
    return np.median(lab(image)[int(y)-r:int(y)+r+1,int(x)-r:int(x)+r+1].reshape(-1,3),axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("character",type=Path)
    parser.add_argument("job",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    try:
        require(not args.output.exists(),"Use a new output folder")
        blob = args.character.read_bytes()
        job = json.loads(args.job.read_text())
        views = [(n,(args.job.parent/v["picture"]).read_bytes(),v["projection"],v["use"]) for n,v in job["views"].items()]
        out,report = run(blob,views)
        report.update(source=hashlib.sha256(blob).hexdigest(),candidate=hashlib.sha256(out).hexdigest() if out else None)
        args.output.mkdir(mode=0o700)
        (args.output/"report.json").write_text(json.dumps(report,indent=2))
        if out:
            (args.output/"fitted-preview.glb").write_bytes(out)
        print(json.dumps(report,indent=2))
        print("Accepted" if out else "Kept the old shape: "+"; ".join(report["problems"]))
    except (ValueError, KeyError, OSError, ImportError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
