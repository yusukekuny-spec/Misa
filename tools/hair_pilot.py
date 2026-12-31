"""A small, complete rehearsal of training: find hair in a picture, learned against a fixed rule. Nothing is downloaded.

python3 tools/hair_pilot.py plan NEW_DIRECTORY [--people 120] [--views 6] [--epochs 14] [--seed 0]
python3 tools/hair_pilot.py render DIRECTORY                  pictures, masks and depth, or goes on where it stopped
python3 tools/hair_pilot.py train DIRECTORY [--minutes 20]    needs PyTorch; Misa's own Python has it
python3 tools/hair_pilot.py judge DIRECTORY [--outside FOLDER] [--name NAME]
python3 tools/hair_pilot.py cost RATES.json                   what an accepted picture costs, low, usual and high

Every person in it is drawn by this file from random numbers, so there are no rights to clear. That also limits what it
shows: it is a rehearsal of splits, frozen plans and honest comparison, not a model for real use.

`plan` writes who belongs to training, validation and test, the measures and the rule for the decision before the first
picture exists; later steps refuse a plan that was edited. One person is in one part only, with all views and the version
without hair. --outside judges pictures made elsewhere: FOLDER/index.json as written by tools/paired_views.py. They are
only read, never trained on.
"""
import argparse
import hashlib
import json
import os
import resource
import time
from pathlib import Path

import numpy as np

if __package__:
    from .dataset_manifest import split_for
    from .face_probe import rasterize
    from .paired_views import verify
    from .refine import require
    from .suggest_landmarks import lab
else:
    from dataset_manifest import split_for
    from face_probe import rasterize
    from paired_views import verify
    from refine import require
    from suggest_landmarks import lab

SIZE = 128
PARTS = dict(empty=0,skin=1,hair=2,clothes=3,eyes=4)
RULE = dict(margin=.03,note="The learned way is only worth keeping if its mean overlap on people it never saw is higher than the fixed rule's by "
            "more than this margin, its worst tenth is not lower, and the same holds on pictures made elsewhere.")
VERSION = 1


def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------- drawn people
def egg(centre, radius, n=26, tilt=0.):
    a,b = np.meshgrid(np.linspace(0,2*np.pi,n+1),np.linspace(0,np.pi,n//2+1))
    unit = np.stack((np.sin(b)*np.sin(a),np.cos(b),np.sin(b)*np.cos(a)),-1).reshape(-1,3)
    g = np.arange(len(unit)).reshape(n//2+1,n+1)
    q = np.stack((g[:-1,:-1],g[1:,:-1],g[1:,1:],g[:-1,1:]),-1).reshape(-1,4)
    c,s = np.cos(tilt),np.sin(tilt)
    spin = np.array([[c,-s,0],[s,c,0],[0,0,1]])
    nrm = unit/np.asarray(radius)
    return (unit*radius)@spin.T+centre,(nrm/np.linalg.norm(nrm,axis=1,keepdims=True))@spin.T,np.r_[q[:,[0,1,2]],q[:,[0,2,3]]],unit


def lock(points, width, r, n=7):
    """A tapering strand along points."""
    p = np.asarray(points,float)
    t = np.gradient(p,axis=0)
    t /= np.linalg.norm(t,axis=1,keepdims=True)
    side = np.cross(t,[0,0,1.])
    side /= np.linalg.norm(side,axis=1,keepdims=True).clip(1e-6)
    out = np.cross(side,t)
    a = np.linspace(0,2*np.pi,n+1)
    k = width*np.sqrt(np.linspace(1,.02,len(p)))
    ring = side[:,None]*np.cos(a)[None,:,None]+.5*out[:,None]*np.sin(a)[None,:,None]
    v = p[:,None]+ring*k[:,None,None]
    g = np.arange(len(p)*(n+1)).reshape(len(p),n+1)
    q = np.stack((g[:-1,:-1],g[:-1,1:],g[1:,1:],g[1:,:-1]),-1).reshape(-1,4)
    nrm = ring/np.linalg.norm(ring,axis=2,keepdims=True).clip(1e-6)
    return v.reshape(-1,3),nrm.reshape(-1,3),np.r_[q[:,[0,1,2]],q[:,[0,2,3]]],np.column_stack((np.repeat(np.linspace(0,1,len(p)),n+1),np.tile(a,len(p)),np.zeros(len(p)*(n+1))))


def person(seed):
    """[(part, points, normals, faces, pattern)] and the colours of one made-up person. The same number gives the same person."""
    r = np.random.default_rng([VERSION,seed])
    w,h,d = r.uniform(.8,1.05),r.uniform(1.05,1.35),r.uniform(.95,1.15)
    skin = np.array([[247,214,190],[236,190,158],[214,160,122],[172,118,84],[120,78,56],[84,54,40]][r.integers(6)])+r.normal(0,6,3)
    hair = np.array([[34,28,30],[74,48,36],[128,82,48],[206,168,104],[158,60,36],[92,84,132],[60,96,104],[196,120,150],[214,214,210]][r.integers(9)])+r.normal(0,8,3)
    # Clothes may look like skin or hair: colour alone must not be enough.
    cloth = [r.uniform(20,235,3),skin*.95,hair*1.05][r.choice(3,p=[.7,.12,.18])]
    parts = [("skin",*egg((0,0,0),(w,h,d))),("skin",*egg((0,-1.35*h,-.1),(.42*w,.8,.42))),("clothes",*egg((0,-2.75*h,-.1),(1.9*w,1.0,.85))),
             ("skin",*egg((0,-.15*h,d*.98),(.12,.2,.16)))]
    for s in (1,-1):
        parts += [("skin",*egg((s*w*.98,-.05,-.05),(.1,.24,.16))),("eyes",*egg((s*.38*w,.08*h,d*.84),(.17,.1,.12))),("eyes",*egg((s*.38*w,.3*h,d*.86),(.22,.04,.08)))]
    style = r.choice(["short","bob","long","tail","bun","tails"])
    line = r.uniform(.25,.5)
    cap = egg((0,.13*h,-.09*d),(w*1.09,h*1.03,d*1.07),n=34)
    # Cut the face out of the cap.
    v,n,f,u = cap
    open_ = (v[:,2]>.18*d)&(v[:,1]<line*h+.16*h*np.cos(3*v[:,0]+r.uniform(-1,1)))
    low = v[:,1]<(-.35 if style in ("short","tail","bun","tails") else -.75)*h
    f = f[~(open_|low)[f].any(1)]
    parts.append(("hair",v,n,f,u))
    for _ in range(r.integers(3,9)):                          # fringe
        x = r.uniform(-.7,.7)*w
        end = r.uniform(-.05,.35)*h
        z = lambda x,y: d*1.07*np.sqrt(max(.05,1-(x/w/1.1)**2-(y/h/1.2)**2))
        pts = [(x*.7,.95*h,z(x*.7,.9*h)),(x,.62*h,z(x,.62*h)+.03),(x+r.uniform(-.2,.2),end,z(x,end)+.04)]
        parts.append(("hair",*lock(curve(pts),r.uniform(.1,.22),r)))
    for s in (1,-1):
        for _ in range(r.integers(0,3)):                      # thin locks beside the face
            y = r.uniform(-1.4,-.4)*h
            parts.append(("hair",*lock(curve([(s*w*.8,.6*h,.5*d),(s*w*1.06,0,.45*d),(s*w*r.uniform(.75,1.1),y,.45*d)]),r.uniform(.05,.14),r)))
    if style in ("bob","long"):
        drop = -1.0*h if style=="bob" else -r.uniform(1.8,3.)*h
        for x in np.linspace(-1,1,9):
            parts.append(("hair",*lock(curve([(x*w,.3*h,-.55*d),(x*w*1.12,-.5*h,-.65*d),(x*w*r.uniform(.8,1.2),drop+r.uniform(-.2,.2),-.7*d)]),.3,r)))
    if style=="tail":
        x = r.uniform(-.8,.8)
        parts.append(("hair",*lock(curve([(0,.9*h,-.8*d),(x*.5,1.25*h,-1.2*d),(x,.2*h,-1.5*d),(x*1.3,-r.uniform(.8,2)*h,-1.3*d)]),r.uniform(.26,.42),r)))
    if style=="bun":
        parts.append(("hair",*egg((0,r.uniform(.7,1.25)*h,-.7*d),(.42,.4,.42))))
    if style=="tails":
        for s in (1,-1):
            parts.append(("hair",*lock(curve([(s*w,.5*h,-.3*d),(s*w*1.6,.4*h,-.3*d),(s*w*1.7,-r.uniform(.6,1.8)*h,-.2*d)]),.27,r)))
    return parts,dict(skin=skin,hair=hair,clothes=cloth,eyes=hair*.35)


def curve(pts, n=14):
    p = np.asarray(pts,float)
    t = np.linspace(0,1,len(p))
    s = np.linspace(0,1,n)
    from scipy.interpolate import PchipInterpolator
    return np.column_stack([PchipInterpolator(t,p[:,k])(s) for k in range(3)])


def draw(seed, view, *, hair=True):
    """(picture, part numbers, depth) of one person. `hair=False` is the same picture with the hair taken off."""
    parts,colours = person(seed)
    r = np.random.default_rng([VERSION,seed,view])
    yaw,pitch = np.deg2rad(r.uniform(-100,100) if view else 0),np.deg2rad(r.uniform(-12,12))
    light = np.array([r.uniform(-.7,.7),r.uniform(.2,.9),1.])
    light /= np.linalg.norm(light)
    low = r.uniform(.45,.75)
    zoom,shift = r.uniform(18,27)*SIZE/128,r.uniform(-5,5,2)*SIZE/128
    ground = [np.array([210.,210,210]),r.uniform(30,235,3)][r.integers(2)]
    wave,phase = r.uniform(18,40),r.uniform(0,6)
    parts = [p for p in parts if hair or p[0]!="hair"]
    k = 2                                                    # drawn double, so that edges are soft as in a picture
    n = SIZE*k
    cy,sy,cp,sp = np.cos(yaw),np.sin(yaw),np.cos(pitch),np.sin(pitch)
    turn = np.array([[1,0,0],[0,cp,-sp],[0,sp,cp]])@np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
    start = np.cumsum([0]+[len(p[1]) for p in parts])
    v = np.concatenate([p[1] for p in parts])@turn.T
    nrm = np.concatenate([p[2] for p in parts])@turn.T
    f = np.concatenate([p[3]+a for p,a in zip(parts,start)])
    pattern = np.concatenate([p[4] for p in parts])
    kind = np.concatenate([np.full(len(p[3]),PARTS[p[0]]) for p in parts])
    xy = np.column_stack((n/2+(v[:,0]*zoom+shift[0])*k,n*.46-(v[:,1]*zoom+shift[1])*k))
    tri,bary,depth = (np.asarray(a) for a in rasterize(xy,-v[:,2],f,(n,n)))
    tri,bary,depth = tri.reshape(n,n),bary.reshape(n,n,3),depth.reshape(n,n)
    image = np.tile(ground+0.,(n,n,1))
    hit = tri>=0
    t,b = f[tri[hit]],bary[hit][...,None]
    m = (nrm[t]*b).sum(1)
    m /= np.linalg.norm(m,axis=1,keepdims=True).clip(1e-9)
    u = (pattern[t]*b).sum(1)
    which = kind[tri[hit]]
    table = np.stack([np.zeros(3)]+[colours[x] for x in ("skin","hair","clothes","eyes")])
    shade = low+(1.15-low)*np.abs(m@light)
    strands = np.where(which==PARTS["hair"],1+.16*np.sin(wave*u[:,0]+7*u[:,1]+phase)*np.sin(9*u[:,1]),1)
    image[hit] = table[which]*(shade*strands)[:,None]
    part = np.zeros((n,n),"u1")
    part[hit] = which
    small = image.reshape(SIZE,k,SIZE,k,3).mean((1,3))+r.normal(0,r.uniform(0,4),(SIZE,SIZE,3))
    # The mask is what most of a pixel shows; no in-between numbers.
    votes = np.stack([(part==i).reshape(SIZE,k,SIZE,k).sum((1,3)) for i in PARTS.values()],-1)
    return small.clip(0,255).astype("u1"),votes.argmax(-1).astype("u1"),np.where(hit,depth,np.inf)[::k,::k].astype("f4")


# ---------------------------------------------------------------- steps
def plan(folder, people, views, epochs, seed):
    require(8<=people<=5000 and 1<=views<=64 and 1<=epochs<=500,"Too few or too many")
    folder.mkdir(mode=0o700,parents=True,exist_ok=False)
    rows = {f"person-{i:04d}":split_for(f"person-{i:04d}",seed) for i in range(people)}
    require({"train","validation","test"}<=set(rows.values()),"Too few people: one part would be empty")
    body = dict(schema=1,version=VERSION,seed=seed,size=SIZE,views=views,people=rows,parts=PARTS,origin="drawn by tools/hair_pilot.py from random numbers; no other source",
                model=dict(kind="small U-Net",width=16,epochs=epochs,batch=16,rate=2e-3,choose="best validation overlap",augment="none beyond what is drawn"),
                measures=["overlap (intersection over union) of hair","edge: mean distance of the predicted from the true outline in pixels","thin: share of true hair narrower than 5 pixels that was found"],
                decision=RULE)
    body["plan_sha256"] = digest(body)
    (folder/"plan.json").write_text(json.dumps(body,indent=1))
    return body


def read_plan(folder):
    body = json.loads((folder/"plan.json").read_text())
    require(digest({k:v for k,v in body.items() if k!="plan_sha256"})==body["plan_sha256"],"The plan was changed after it was written. Make a new one")
    require(body["version"]==VERSION,"This plan belongs to another version of the tool")
    return body


def render(folder, run=map):
    p = read_plan(folder)
    (folder/"data").mkdir(exist_ok=True)
    t = time.time()
    todo = [(folder,n,p["views"]) for n in p["people"] if not (folder/"data"/(n+".npz")).exists()]
    for _ in run(render_one,todo):
        pass
    index = {n:hashlib.sha256((folder/"data"/(n+".npz")).read_bytes()).hexdigest() for n in p["people"]}
    old = json.loads((folder/"index.json").read_text()) if (folder/"index.json").exists() else None
    out = dict(plan=p["plan_sha256"],files=index,seconds=round(time.time()-t,1)+(old["seconds"] if old else 0),pictures=len(index)*(p["views"]+1))
    (folder/"index.json").write_text(json.dumps(out,indent=1))
    return out


def render_one(job):
    folder,name,views = job
    i = int(name.split("-")[1])
    rows = [draw(i,v) for v in range(views)]+[draw(i,0,hair=False)]
    path = folder/"data"/(name+".npz")
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,picture=np.stack([r[0] for r in rows]),part=np.stack([r[1] for r in rows]),depth=np.stack([r[2] for r in rows]))
    os.replace(tmp,path)


def gather(folder, p, split):
    index = json.loads((folder/"index.json").read_text())
    require(index["plan"]==p["plan_sha256"],"These pictures belong to another plan")
    x,y,who = [],[],[]
    for n,s in p["people"].items():
        if s==split:
            blob = (folder/"data"/(n+".npz")).read_bytes()
            require(hashlib.sha256(blob).hexdigest()==index["files"][n],n+" was changed")
            z = np.load(folder/"data"/(n+".npz"))
            x.append(z["picture"])
            y.append(z["part"]==PARTS["hair"])
            who += [n]*len(z["part"])
    return np.concatenate(x),np.concatenate(y),who


def network(width):
    import torch
    from torch import nn
    def block(a, b):
        return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU(),nn.Conv2d(b,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU())
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            w = width
            self.down = nn.ModuleList([block(3,w),block(w,2*w),block(2*w,3*w),block(3*w,4*w)])
            self.up = nn.ModuleList([block(7*w,3*w),block(5*w,2*w),block(3*w,w)])
            self.out = nn.Conv2d(w,1,1)
        def forward(self, x):
            seen = []
            for i,b in enumerate(self.down):
                x = b(x if i==0 else nn.functional.max_pool2d(x,2))
                seen.append(x)
            for b,s in zip(self.up,seen[-2::-1]):
                x = b(torch.cat((nn.functional.interpolate(x,scale_factor=2,mode="bilinear",align_corners=False),s),1))
            return self.out(x)[:,0]
    return Net()


def tensor(x):
    import torch
    return torch.from_numpy(x.astype("f4").transpose(0,3,1,2)/127.5-1)


def predict(net, x):
    import torch
    net.eval()
    with torch.no_grad():
        return np.concatenate([torch.sigmoid(net(tensor(x[i:i+32]))).numpy() for i in range(0,len(x),32)])


def train(folder, minutes):
    import torch
    p = read_plan(folder)
    m = p["model"]
    x,y,_ = gather(folder,p,"train")
    vx,vy,_ = gather(folder,p,"validation")
    torch.manual_seed(p["seed"])
    r = np.random.default_rng(p["seed"])
    net = network(m["width"])
    steps = m["epochs"]*(len(x)//m["batch"])
    best,log,t = None,[],time.time()
    opt = torch.optim.AdamW(net.parameters(),lr=m["rate"])
    plan_ = torch.optim.lr_scheduler.OneCycleLR(opt,m["rate"],total_steps=max(2,steps))
    for epoch in range(m["epochs"]):
        net.train()
        order = r.permutation(len(x))
        total = 0.
        for i in range(0,len(order)-m["batch"]+1,m["batch"]):
            ids = order[i:i+m["batch"]]
            a,b = tensor(x[ids]),torch.from_numpy(y[ids].astype("f4"))
            z = net(a)
            s = torch.sigmoid(z)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z,b)+1-(2*(s*b).sum()+1)/((s+b).sum()+1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            plan_.step()
            total += float(loss.detach())
        score = float(np.mean([overlap(a>.5,b) for a,b in zip(predict(net,vx),vy) if b.any()]))
        log.append(dict(epoch=epoch+1,loss=total/max(1,len(order)//m["batch"]),validation_overlap=score,seconds=round(time.time()-t,1)))
        print(json.dumps(log[-1]),flush=True)
        if best is None or score>best:
            best = score
            torch.save(net.state_dict(),folder/"model.pt")
        if time.time()-t>60*minutes:
            log[-1]["stopped"] = "out of time, before the planned end"
            break
    out = dict(plan=p["plan_sha256"],model_sha256=hashlib.sha256((folder/"model.pt").read_bytes()).hexdigest(),log=log,finished=len(log)==m["epochs"],seconds=round(time.time()-t,1),
               weights=sum(q.numel() for q in net.parameters()),peak_memory_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),torch=torch.__version__,threads=torch.get_num_threads())
    (folder/"training.json").write_text(json.dumps(out,indent=1))
    return out


# ---------------------------------------------------------------- judging
def overlap(a, b):
    return float((a&b).sum()/max(1,(a|b).sum()))


def measures(a, b):
    """Overlap, distance between the outlines, and how much of the thin hair was found."""
    from scipy.ndimage import binary_erosion,binary_opening,distance_transform_edt
    rim = lambda m: m&~binary_erosion(m,border_value=1)
    out = dict(overlap=overlap(a,b))
    if a.any() and b.any() and rim(a).any() and rim(b).any():
        out["edge"] = float((distance_transform_edt(~rim(b))[rim(a)].mean()+distance_transform_edt(~rim(a))[rim(b)].mean())/2)
    thin = b&~binary_opening(b,np.ones((5,5)))
    if thin.sum()>=12:
        out["thin"] = float(a[thin].mean())
    return out


def fixed_rule(image):
    """No learning: the colour at the top of the head, everything near it in colour that hangs together with it."""
    from scipy.ndimage import binary_closing,label
    c = lab_of(image)
    edge = np.median(np.concatenate((c[0],c[:,0],c[:,-1])),axis=0)
    solid = np.linalg.norm(c-edge,axis=2)>10
    if solid.sum()<50:
        return np.zeros(solid.shape,bool)
    rows = np.flatnonzero(solid.sum(1)>2)
    top = np.zeros_like(solid)
    top[rows[0]:rows[0]+max(3,len(rows)//12)] = True
    tone = np.median(c[top&solid],axis=0)
    near = solid&(np.linalg.norm((c-tone)*[.45,1,1],axis=2)<14)
    parts,_ = label(binary_closing(near)&solid)
    seen = np.unique(parts[top&near])
    return np.isin(parts,seen[seen>0])


def lab_of(image):
    from PIL import Image
    return lab(Image.fromarray(image))


def compare(x, y, who, net):
    methods = dict(learned=predict(net,x)>.5,fixed_rule=np.stack([fixed_rule(i) for i in x]))
    out = {}
    for name,masks in methods.items():
        rows = [measures(a,b) for a,b in zip(masks,y) if b.any()]
        person_ = {}
        for r,w in zip(rows,[w for w,b in zip(who,y) if b.any()]):
            person_.setdefault(w,[]).append(r["overlap"])
        per = np.array([np.mean(v) for v in person_.values()])
        out[name] = dict(pictures=len(rows),people=len(per),overlap=float(per.mean()),worst_tenth=float(np.quantile(per,.1)),
                         edge_pixels=float(np.mean([r["edge"] for r in rows if "edge" in r])) if any("edge" in r for r in rows) else None,
                         thin_found=float(np.mean([r["thin"] for r in rows if "thin" in r])) if any("thin" in r for r in rows) else None,
                         false_hair_without_hair=float(np.mean([a.mean() for a,b in zip(masks,y) if not b.any()])) if any(not b.any() for b in y) else None)
    return out,methods


def outside(folder):
    """Pictures with part masks written by tools/paired_views.py, brought to the size used here."""
    from PIL import Image
    index = verify(folder)
    parts = json.loads((folder/"plan.json").read_text())["parts"]
    hair = [int(k) for k,v in parts.items() if "hair" in v.lower()]
    require(hair,"No part of that model is called hair")
    x,y = [],[]
    for row in index["pictures"]:
        a,b = Image.open(folder/(row["name"]+"-colour.png")).convert("RGB"),np.asarray(Image.open(folder/(row["name"]+"-part.png")))
        solid = b>0
        if not np.isin(b,hair).any():
            continue
        # The head and shoulders, as in the drawn pictures.
        r = np.flatnonzero(np.isin(b,hair).any(1))
        c = np.flatnonzero(np.isin(b,hair).any(0))
        side = int(1.5*max(r[-1]-r[0],c[-1]-c[0]))
        box = (int((c[0]+c[-1]-side)/2),int(r[0]-.12*side))
        im = np.full((side,side,3),210,"u1")
        ma = np.zeros((side,side),"u1")
        flat = np.where(solid[...,None],np.asarray(a),210).astype("u1")
        yy,xx = np.mgrid[0:side,0:side]
        sy,sx = yy+box[1],xx+box[0]
        ok = (sy>=0)&(sx>=0)&(sy<b.shape[0])&(sx<b.shape[1])
        im[ok],ma[ok] = flat[sy[ok],sx[ok]],np.isin(b[sy[ok],sx[ok]],hair)
        x.append(np.asarray(Image.fromarray(im).resize((SIZE,SIZE),Image.Resampling.BOX)))
        y.append(np.asarray(Image.fromarray(ma*255).resize((SIZE,SIZE),Image.Resampling.BOX))>127)
    require(x,"No picture with hair in it")
    return np.stack(x),np.stack(y)


def judge(folder, other=None, name="outside"):
    import torch
    p = read_plan(folder)
    training = json.loads((folder/"training.json").read_text())
    blob = (folder/"model.pt").read_bytes()
    require(training["plan"]==p["plan_sha256"] and hashlib.sha256(blob).hexdigest()==training["model_sha256"],"The trained model does not belong to this plan")
    net = network(p["model"]["width"])
    net.load_state_dict(torch.load(folder/"model.pt",weights_only=True))
    x,y,who = gather(folder,p,"test")
    t = time.time()
    test,_ = compare(x,y,who,net)
    out = dict(plan=p["plan_sha256"],model=training["model_sha256"],complete=training["finished"],unseen_people=test,seconds_per_picture=(time.time()-t)/len(x))
    better = lambda r: r["learned"]["overlap"]>r["fixed_rule"]["overlap"]+RULE["margin"] and r["learned"]["worst_tenth"]>=r["fixed_rule"]["worst_tenth"]
    if other:
        ox,oy = outside(other)
        rows,masks = compare(ox,oy,[str(i) for i in range(len(ox))],net)
        for r in rows.values():   # one character from several sides: the worst tenth is over its pictures
            r["people"] = 1
        out[name] = rows
        np.savez_compressed(folder/(name+"-masks.npz"),picture=ox,truth=oy,**masks)
    passed = [better(test)]+([better(out[name])] if other else [])
    out["decision"] = ("keep the fixed rule: the learned way does not win on every count" if not all(passed) else
                       "the learned way wins here" if other else "the learned way wins on drawn people; pictures made elsewhere were not judged")
    out["for_real_use"] = "Not decided by this rehearsal. It needs pictures with training rights and the owner's approval."
    (folder/"judgement.json").write_text(json.dumps(out,indent=1))
    return out


# ---------------------------------------------------------------- cost
def cost(rates):
    """Money and hours for one accepted picture or model, from the owner's own numbers. Each value is one number or [low, usual, high]."""
    need = ("price_per_kwh","watts","hours_per_attempt","accepted_share","review_hours_per_attempt","your_hour_is_worth","equipment_price","equipment_years","busy_hours_per_year")
    require(all(k in rates for k in need),"Missing: "+", ".join(k for k in need if k not in rates))
    three = {k:(v if isinstance(v,list) else [v]*3) for k,v in rates.items() if k in need}
    require(all(len(v)==3 and all(type(x) in (int,float) and x>=0 for x in v) for v in three.values()),"Give one number or three: low, usual, high cost")
    out = {}
    for i,name in enumerate(("low","usual","high")):
        r = {k:v[i] for k,v in three.items()}
        require(0<r["accepted_share"]<=1 and r["equipment_years"]>0 and r["busy_hours_per_year"]>0,"The accepted share is between 0 and 1; years and hours are not zero")
        tries = 1/r["accepted_share"]
        power = tries*r["hours_per_attempt"]*r["watts"]/1000*r["price_per_kwh"]
        wear = tries*r["hours_per_attempt"]*r["equipment_price"]/(r["equipment_years"]*r["busy_hours_per_year"])
        people = tries*r["review_hours_per_attempt"]*r["your_hour_is_worth"]
        out[name] = dict(attempts=round(tries,2),power=round(power,3),equipment=round(wear,3),people=round(people,3),total=round(power+wear+people,3),
                         hours=round(tries*(r["hours_per_attempt"]+r["review_hours_per_attempt"]),2))
    usual = out["usual"]
    out["largest_part"] = max(("power","equipment","people"),key=usual.get)
    out["note"] = "The numbers are yours; this only multiplies them. No purchase follows from it."
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    todo = parser.add_subparsers(dest="what",required=True)
    for n in ("plan","render","train","judge"):
        a = todo.add_parser(n)
        a.add_argument("folder",type=Path)
        if n=="plan":
            for k,v in (("people",120),("views",6),("epochs",14),("seed",0)):
                a.add_argument("--"+k,type=int,default=v)
        if n=="train":
            a.add_argument("--minutes",type=float,default=20)
        if n=="judge":
            a.add_argument("--outside",type=Path)
            a.add_argument("--name",default="outside")
    todo.add_parser("cost").add_argument("rates",type=Path)
    args = parser.parse_args()
    try:
        if args.what=="plan":
            out = plan(args.folder,args.people,args.views,args.epochs,args.seed)
            out = {k:v for k,v in out.items() if k!="people"}
        elif args.what=="render":
            import multiprocessing
            with multiprocessing.Pool() as pool:
                out = render(args.folder,pool.imap_unordered)
            out.pop("files")
        elif args.what=="train":
            out = train(args.folder,args.minutes)
            out.pop("log")
        elif args.what=="judge":
            out = judge(args.folder,args.outside,args.name)
        else:
            out = cost(json.loads(args.rates.read_text()))
        print(json.dumps(out,indent=2))
    except (ValueError, KeyError, OSError, ImportError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
