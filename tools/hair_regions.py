"""Which triangles of a character are hair: by colour, by how they hang together, and by where they are.

python3 tools/hair_regions.py CHARACTER_rigged.glb NEW_DIRECTORY

Colour alone takes a dark cape for hair. Here hair has to be joined to the top of the head. Where hair only touches a cape,
the join is short, and the cut goes there. A ribbon or hair tie that sits in the hair goes along with it. Unsure triangles
are listed. The result (proposal.json) is a proposal for tools/compose.py; look at regions.png before you use it.
"""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import refine, face_probe
    from .hairstyle import binds, middle
else:
    import refine
    import face_probe
    from hairstyle import binds, middle

require = refine.require
UNIT = 1000         # capacities are whole numbers
LOW = .05
SAMPLES = np.array([[1/3,1/3,1/3],[.6,.2,.2],[.2,.6,.2],[.2,.2,.6],[.45,.45,.1],[.45,.1,.45],[.1,.45,.45]])


def lab(rgb):
    from PIL import Image
    a = np.asarray(Image.fromarray(np.asarray(rgb,np.uint8).reshape(1,-1,3)).convert("LAB")).astype(float)[0]
    a[:,1:] = (a[:,1:]+128)%256-128
    return a


def tones(model):
    """Typical Lab colour of every triangle."""
    pixels,uv = refine.texture(model)
    at = SAMPLES@uv[model.faces].astype(float)
    rgb = face_probe.sample(pixels,at.reshape(-1,2))[:,:3]
    return np.median(lab(rgb).reshape(len(model.faces),len(SAMPLES),3),axis=1)


class Surface:
    """Triangles on welded points: areas, centres, and shared edges."""
    def __init__(self, model):
        self.points,weld = np.unique(model.xyz,axis=0,return_inverse=True)
        self.points = self.points.astype(float)
        self.tri = weld.ravel()[model.faces]
        p = self.points[self.tri]
        n = np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])
        self.area = np.linalg.norm(n,axis=1)/2
        self.normal = n/np.maximum(2*self.area,1e-20)[:,None]
        self.centre = p.mean(1)
        half = np.sort(np.concatenate([self.tri[:,[k,(k+1)%3]] for k in range(3)]),axis=1)
        owner = np.tile(np.arange(len(self.tri)),3)
        order = np.lexsort((half[:,1],half[:,0]))
        half,owner = half[order],owner[order]
        same = np.flatnonzero((half[1:]==half[:-1]).all(1))
        self.a,self.b = owner[same],owner[same+1]
        self.length = np.linalg.norm(self.points[half[same,0]]-self.points[half[same,1]],axis=1)
        # Below zero where the surface folds inwards: that is where one thing lies on another.
        across = self.centre[self.b]-self.centre[self.a]
        self.bend = ((self.normal[self.a]-self.normal[self.b])*across).sum(1)/np.maximum(np.linalg.norm(across,axis=1),1e-12)

    def pieces(self, chosen):
        """Number of the connected piece for each chosen triangle, -1 elsewhere."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        ok = chosen[self.a]&chosen[self.b]
        n = len(self.tri)
        label = connected_components(coo_matrix((np.ones(ok.sum()),(self.a[ok],self.b[ok])),shape=(n,n)),directed=False)[1]
        out = np.full(n,-1)
        out[chosen] = np.unique(label[chosen],return_inverse=True)[1]
        return out


def cut(surface, yes, no, bridge):
    """The cheapest border. yes and no: cost per triangle for being hair and for not being hair. True = hair."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import maximum_flow, breadth_first_order
    n = len(surface.tri)
    i = np.arange(n)
    rows = np.concatenate((np.full(n,n),i,surface.a,surface.b))
    cols = np.concatenate((i,np.full(n,n+1),surface.b,surface.a))
    # Leaving the source side costs `no`, staying costs `yes`.
    data = np.concatenate((no,yes,bridge,bridge))
    c = coo_matrix((np.round(data*UNIT).clip(0,2**30).astype(np.int32),(rows,cols)),shape=(n+2,n+2)).tocsr()
    c.sum_duplicates()
    flow = maximum_flow(c,n,n+1).flow
    left = (c-flow).tocsr()
    left.data[left.data<0] = 0
    left.eliminate_zeros()
    reach = np.zeros(n+2,bool)
    reach[breadth_first_order(left,n,return_predecessors=False)] = True
    return reach[:n]


def density(tone, area, chosen):
    """How common each triangle's colour is among the chosen ones (share per bin of a blurred Lab histogram)."""
    from scipy import ndimage as nd
    size = (32,64,64)
    at = tuple(np.clip((tone/[8,2.5,2.5]+[0,32,32]).astype(int),0,np.array(size)-1).T)
    box = np.zeros(size)
    np.add.at(box,tuple(v[chosen] for v in at),area[chosen]/area[chosen].sum())
    return nd.gaussian_filter(box,(1.2,1,1))[at]*30


def above(x, normal, rows, ground, reach):
    """How far each row lies in front of the surface through the ground triangles around it. inf without any."""
    from scipy.spatial import cKDTree
    out = np.full(len(rows),np.inf)
    if len(ground)<50:
        return out
    k = min(400,len(ground))
    d,i = cKDTree(x[ground][:,:2]).query(x[rows][:,:2],k=k,distance_upper_bound=reach)
    known = np.isfinite(d)
    i = np.where(known,i,0)
    # A curved surface z = f(x,y) fitted to the skin around, nearer skin counting more.
    xy = (x[ground][:,:2][i]-x[rows][:,None,:2])/reach
    a = np.stack((np.ones(d.shape),xy[...,0],xy[...,1],xy[...,0]**2+xy[...,1]**2),2)
    w = np.where(known,np.exp(-(np.where(known,d,0)/reach*1.6)**2),0)
    ata = np.einsum("nki,nk,nkj->nij",a,w,a)+np.diag([1e-6,1e-3,1e-3,1e-2])
    atb = np.einsum("nki,nk,nk->ni",a,w,x[ground][:,2][i])
    enough = known.sum(1)>=25
    out[enough] = x[rows][enough,2]-np.linalg.solve(ata[enough],atb[enough][:,:,None])[:,0,0]
    return out


def eyeball(x, normal, eyes, slack):
    """Triangles in the eye openings and lashes, as deep as the eyes themselves. A strand before an eye lies nearer."""
    view,right,left = (np.asarray(v,float) for v in eyes)
    at = x@view[:2,:3].T+view[:2,3]
    d = np.linalg.norm(left-right)
    out = np.zeros(len(x),bool)
    facing = normal[:,2]>0
    deep = [x[facing&(np.linalg.norm(at-p,axis=1)<.12*d)&(x[:,2]>np.median(x[:,2])),2] for p in (right,left)]
    if not all(len(v) for v in deep):
        return out
    # A strand may hide one of them.
    level = min(np.median(v) for v in deep)
    for p in (right,left):
        out |= (((at-p-[0,-.04*d])/[.42*d,.23*d])**2).sum(1)<1
    return out&(np.abs(x[:,2]-level)<slack)


def regions(model, eyes=None):
    """(hair, accessory, unsure): three masks over the triangles, and a report.

    eyes: (3x4 projection, right pupil, left pupil) in pixels, from a review folder. Without it lashes under a fringe
    may be taken for hair."""
    names,bind = binds(model)
    require("Head" in names,"No head bone")
    joint = bind[names.index("Head")][:3,3]
    s = Surface(model)
    x = s.centre
    # Height of the head from the length of the body, so that a high ponytail does not count.
    tall = .28*(joint[1]-s.points[:,1].min())/1.5
    mid = middle(s.points,joint,tall)
    tone = tones(model)
    away = np.linalg.norm(x-mid,axis=1)
    crown = (x[:,1]>mid[1]+.3*tall)&(away<.75*tall)
    require(s.area[crown].sum()>.002,"No top of the head found")
    k = np.flatnonzero(crown)
    centre = np.median(tone[k],axis=0)
    spread = np.maximum(1.4826*np.median(np.abs(tone[k]-centre),axis=0),[5,1.5,1.5])
    cheek = (np.abs(x[:,0]-mid[0])<.3*tall)&(x[:,2]>mid[2]+.15*tall)&(x[:,1]<mid[1])&(x[:,1]>joint[1])
    require(cheek.any(),"No face found under the hair")
    # Eyes and strands lie there as well. Skin is what differs most from the hair.
    other = np.linalg.norm((tone[cheek]-centre)*[.5,1,1],axis=1)
    light = np.median(tone[cheek][other>=.6*np.percentile(other,90)],axis=0)
    apart = np.linalg.norm((centre-light)*[.5,1,1])
    require(apart>14,"Hair and skin have nearly the same colour; select the hair by hand")
    # Hair varies more in brightness than in hue.
    gap = np.linalg.norm((tone-centre)/(spread*[3.,1.8,1.8]),axis=1)
    skin = np.linalg.norm((tone-light)*[.5,1,1],axis=1)/apart
    near_hair = np.linalg.norm((tone-centre)*[.5,1,1],axis=1)/apart
    # Near the head a triangle is hair if it is more like the crown than like the cheeks. Paint in the shade differs
    # from both, so colour has the last word only where it is clear.
    like = np.clip((skin-near_hair)*2,-1,1)
    strange = np.clip((np.linalg.norm((tone-centre)[:,1:],axis=1)/np.maximum(np.linalg.norm((light-centre)[1:]),12)-.45)*3,0,1)
    score = like-1.2*strange
    # Eyes, brows and lashes are as dark as hair but lie flat on the face. A strand stands off it.
    face = (x[:,2]>mid[2]+.12*tall)&(np.abs(x[:,1]-mid[1]+.05*tall)<.3*tall)&(np.abs(x[:,0]-mid[0])<.36*tall)&(s.normal[:,2]>0)
    rise = above(x,s.normal,np.flatnonzero(face),np.flatnonzero(face&(score<-.5)),.12*tall)
    flat = np.zeros(len(x))
    flat[face] = np.clip(1.5-rise/(.008*tall),0,1)
    score = np.where(score>0,score*(1-2*flat),score)
    seen = eyeball(x,s.normal,eyes,.035*tall) if eyes else np.zeros(len(x),bool)
    if seen.any():
        score = np.where(seen,np.minimum(score,-1.5),score)
    # Below the neck a strand is only what still hangs on the head. What lies in front of the trunk is likelier cloth.
    low = np.clip((joint[1]-.1*tall-x[:,1])/(.3*tall),0,1)
    spine = np.interp(x[:,1],*np.array(sorted((bind[names.index(n)][1,3],bind[names.index(n)][2,3]) for n in ("Hips","Spine","Chest","Neck","Head") if n in names)).T)
    front = np.clip((x[:,2]-spine)/(.15*tall),0,1)
    weight = s.area*1e4                         # square centimetres
    seed = crown&(gap<1.3)
    alike = np.exp(-(np.linalg.norm((tone[s.a]-tone[s.b])/(spread*[3.,1.8,1.8]),axis=1)/1.2)**2)
    fold = np.where(s.bend<-.35,.35,1.)
    bridge = s.length*1e2*(.08+1.3*alike*fold)
    def select(score):
        found = cut(s,np.clip(-score,0,None)*weight,np.clip(score,0,None)*weight+seed*1e4,bridge)
        # Only what hangs together with the top of the head.
        piece = s.pieces(found)
        return found&np.isin(piece,np.unique(piece[found&seed]))
    hair = select(score*(1-.7*low)-low*(LOW+.9*front))
    # Now the colours of this hair and of these clothes are known. Below the neck compare with both.
    ours,cloth = hair&(low==0),(low>.5)&(front>.3)&~hair
    told = np.zeros(len(x))
    if ours.sum()>200 and cloth.sum()>200:
        told = np.clip(np.log((density(tone,s.area,ours)+1e-4)/(density(tone,s.area,cloth)+1e-4))/2,-1,1)
        hair = select(score*(1-low)+low*(.8*told-.12-.35*front*(told<.5)))
    head = low==0
    report = dict(hair_colour=centre.round(1).tolist(),skin_colour=light.round(1).tolist(),clothes_compared=bool(told.any()))
    # What is left on the head falls into pieces. The face is the biggest. Others sit in the hair.
    accessory,unsure = np.zeros(len(x),bool),np.zeros(len(x),bool)
    # Paint in the shade between hair and skin is a mixture of the two. A ribbon has a colour of its own.
    line = (centre-light)*[.5,1,1]
    along = np.clip(((tone-light)*[.5,1,1])@line/(line@line),0,1)
    mixed = np.linalg.norm((tone-light)*[.5,1,1]-along[:,None]*line,axis=1)<.18*apart
    piece = s.pieces(~hair)
    size = np.bincount(piece[piece>=0],weights=s.area[piece>=0])
    unlike = np.linalg.norm((tone-light)*[.5,1,1],axis=1)/apart
    for i in np.flatnonzero(size<.25*size.max()):
        mine = piece==i
        if head[mine].mean()<=.5:
            continue
        if size[i]<4e-5*(tall/.28)**2:          # a speck of light paint
            hair |= mine
        elif (unlike[mine]*s.area[mine]).sum()/size[i]>.3:
            (unsure if np.average(mixed[mine],weights=s.area[mine])>.5 else accessory)[mine] = True
    # A ribbon may also touch the face. It is neither skin nor hair in colour, and borders mostly on hair.
    odd = head&~hair&~accessory&~seen&(unlike>.3)&(near_hair>.3)
    piece = s.pieces(odd)
    for i in range(piece.max()+1):
        mine = piece==i
        rim = mine[s.a]!=mine[s.b]
        far = np.where(mine[s.a],s.b,s.a)[rim]
        if s.area[mine].sum()>2e-5*(tall/.28)**2 and (s.length[rim]*(hair|accessory)[far]).sum()>.35*s.length[rim].sum():
            (unsure if np.average(mixed[mine],weights=s.area[mine])>.5 else accessory)[mine] = True
    return dict(hair=hair,accessory=accessory,unsure=unsure),report


def propose(model, eyes=None):
    """A plan for tools/compose.py. What sits in the hair moves with it and is also listed on its own."""
    found,report = regions(model,eyes)
    ids = {k:np.flatnonzero(v).tolist() for k,v in found.items()}
    plan = dict(source_sha256=model.digest,parts={"Hair":sorted(ids["hair"]+ids["accessory"])},
                accessory=ids["accessory"],unsure=ids["unsure"])
    return plan,dict(report,triangles={k:len(v) for k,v in ids.items()},eyes_known=bool(eyes))


def from_review(folder):
    """The eyes as a review folder of the same character has them, or None."""
    try:
        marks = json.loads((folder/"marks.json").read_text())
        view = json.loads((folder/"camera.json").read_text())["views"]["front"]["projection"]
        return view,marks["Right pupil"],marks["Left pupil"]
    except (OSError,KeyError,ValueError):
        return None


def picture(model, plan, path):
    """Front, back and both sides. Blue hair, orange accessory, green unsure."""
    from PIL import Image
    x = model.xyz.astype(float)
    colour = np.tile(np.array([225,205,190.]),(len(model.faces),1))
    for ids,c in ((plan["parts"]["Hair"],(70,90,235)),(plan["accessory"],(240,160,20)),(plan["unsure"],(20,180,90))):
        colour[ids] = c
    n = Surface(model).normal
    hair = x[model.faces[plan["parts"]["Hair"]]].reshape(-1,3)
    mid,span = (hair.min(0)+hair.max(0))/2,1.25*np.ptp(hair,axis=0).max()
    row = []
    for right,near in (((1,0,0),(0,0,1)),((-1,0,0),(0,0,-1)),((0,0,-1),(1,0,0)),((0,0,1),(-1,0,0))):
        xy = np.column_stack(((x-mid)@np.array(right),mid[1]-x[:,1]))*600/span+300
        tri,_,_ = face_probe.rasterize(xy,-(x@np.array(near,float)),model.faces,(600,600))
        hit = tri>=0
        tile = np.full((600,600,3),45,np.uint8)
        tile[hit] = colour[tri[hit]]*(.45+.55*np.abs(n[tri[hit]]@np.array(near)))[:,None]
        row.append(tile)
    Image.fromarray(np.concatenate(row,1)).save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--review",type=Path,help="Review folder of this character with marks.json and camera.json")
    args = p.parse_args()
    try:
        model = refine.Model(args.source.read_bytes())
        plan,report = propose(model,from_review(args.review) if args.review else None)
        args.output.mkdir(mode=0o700)
        (args.output/"proposal.json").write_text(json.dumps(plan))
        (args.output/"report.json").write_text(json.dumps(report,indent=2))
        picture(model,plan,args.output/"regions.png")
    except (KeyError,TypeError,ValueError,OSError,IndexError) as exc:
        raise SystemExit("Hair regions stopped: "+str(exc))
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
