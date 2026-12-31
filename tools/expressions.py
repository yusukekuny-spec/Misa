"""Blend shapes that push the existing skin: raised brows and a smile. Used by tools/live_eyes.py.

One smooth push is worked out per place on the face, so skin and new lids move together. The mouth stays closed: a
generated face has no inside of the mouth, and opening the lips needs new geometry.
"""
import numpy as np

if __package__:
    from . import face_paint as fp
else:
    import face_paint as fp

require = fp.require
NAMES = ("brows_up","smile_L","smile_R")


def lip_corners(rgb, mouth, d):
    """Ends of the lips on the picture, from their redness. `mouth` is the middle of the mouth line in pixels."""
    tone = fp.lab(rgb)[:,:,1]
    y,x = (int(round(v)) for v in mouth[::-1])
    r = int(.09*d)
    skin = np.median(tone[y-r:y+r+1,[x-int(.62*d),x+int(.62*d)]])
    row = tone[y-r:y+r+1].max(0)-skin
    top = np.quantile(row[x-int(.2*d):x+int(.2*d)],.5)
    require(top>4,"The lips cannot be told from the skin")
    out = []
    for step in (-1,1):
        k = x
        while abs(k-x)<.6*d and row[k]>.4*top:
            k += step
        out.append(k)
    half = [x-out[0],out[1]-x]
    require(min(half)>.07*d and max(half)<.58*d,"The ends of the mouth are unclear")
    return np.array([[out[0],y],[out[1],y]],float)


def bell(xy, centre, size):
    return np.exp(-(((xy-centre)/size)**2).sum(-1))


def push(frame, move, marks, corners, d):
    """{name: function of frame points} with shifts in metres. Left and right are the character's own."""
    m = d/frame.scale
    at = lambda p: frame.metres(move(np.asarray(p,float)[None]))[0]
    brows = [at(np.array(marks[k])-[0,.33*d]) for k in ("Right pupil","Left pupil")]
    middle = at(corners.mean(0))
    ends = [at(c) for c in corners]                  # picture's left first: the character's right
    def up(q):
        w = np.max([bell(q[:,:2],b+[0,.03*m],[.48*m,.13*m]) for b in brows],axis=0)
        return w[:,None]*np.array([0,.085,-.01])*m
    def smile(k):
        out = -1 if k==0 else 1
        def f(q):
            xy = q[:,:2]
            corner = bell(xy,ends[k],[.17*m,.15*m])
            cheek = bell(xy,ends[k]+[out*.18*m,.33*m],[.24*m,.20*m])
            lip = bell(xy,(middle+ends[k])/2,[.14*m,.12*m])*.4
            # The middle of the mouth stays, so that the two halves meet.
            own = fp.ramp(out*(xy[:,0]-middle[0])/m,-.02,.12)
            return ((corner+lip)[:,None]*np.array([out*.065,.075,-.03])+cheek[:,None]*np.array([out*.01,.03,.025]))*own[:,None]*m
        return f
    return dict(brows_up=up,smile_L=smile(1),smile_R=smile(0))


def smooth_normals(xyz, faces, weld):
    n = np.cross(xyz[faces[:,1]]-xyz[faces[:,0]],xyz[faces[:,2]]-xyz[faces[:,0]])
    out = np.zeros((weld.max()+1,3))
    for k in range(3):
        np.add.at(out,weld[faces[:,k]],n)
    return (out/np.linalg.norm(out,axis=1,keepdims=True).clip(1e-15))[weld]


def flips(xyz, moved, faces):
    """Triangles that turn over or collapse."""
    def area(p):
        return np.cross(p[faces[:,1]]-p[faces[:,0]],p[faces[:,2]]-p[faces[:,0]])
    a,b = area(xyz),area(moved)
    size = np.linalg.norm(a,axis=1)
    ok = size>1e-9
    turned = (a*b).sum(1)<.2*size*np.linalg.norm(b,axis=1)
    return int((ok&(turned|(np.linalg.norm(b,axis=1)<.1*size))).sum())


def shapes(q, faces, normals, fields, skin):
    """(targets, report) for one mesh in frame space. `skin` says which points may move."""
    _,weld = np.unique(q,axis=0,return_inverse=True)
    weld = weld.ravel()
    # A point is one point even where the texture is cut.
    free = np.ones(weld.max()+1,bool)
    np.logical_and.at(free,weld,skin)
    # The push fades towards what must stay, or the last row of triangles would fold.
    e = np.concatenate([weld[faces[:,[i,j]]] for i,j in ((0,1),(1,2),(2,0))])
    count = np.bincount(e.ravel(),minlength=len(free)).clip(1)
    share = free.astype(float)
    for _ in range(5):
        around = np.bincount(e[:,0],share[e[:,1]],len(free))+np.bincount(e[:,1],share[e[:,0]],len(free))
        share = np.minimum(share,around/count)
    base = smooth_normals(q,faces,weld)
    targets,report = [],{}
    for name in NAMES:
        shift = fields[name](q)*share[weld][:,None]
        shift[np.linalg.norm(shift,axis=1)<2e-5] = 0
        turn = smooth_normals(q+shift,faces,weld)-base
        near = np.zeros(weld.max()+1,bool)
        moving = np.linalg.norm(shift,axis=1)>0
        near[weld[faces[moving[faces].any(1)].ravel()]] = True
        turn[~near[weld]] = 0
        targets.append((name,shift,turn))
        report[name] = dict(points=int(moving.sum()),largest_mm=float(1000*np.linalg.norm(shift,axis=1).max()),flipped=flips(q,q+shift,faces))
    together = q+sum(t[1] for t in targets)
    report["all together"] = dict(flipped=flips(q,together,faces))
    return targets,report
