"""Opt-in prototype: eyes that turn and lids that close, on a copy of a repainted character.

python3 tools/live_eyes.py ASSET FACE_PAINT_DIRECTORY NEW_DIRECTORY [--shapes EYES.json]

Generated characters have eyes painted on a closed skin. This cuts that skin open around each eye, sets a separate
ball behind it and closes the gap with new lids whose rim lies on the old skin.
- `LeftEye` and `RightEye` are bones under `Head` (names of Godot's humanoid profile). Turn them to change the gaze.
- `blink_L` and `blink_R` are blend shapes of the mesh `Lids`, 0 open to 1 closed. L and R are the character's sides.
The opening, iris and colours are measured on the front picture. Look at `eyes.png` first: if the measured shapes are
wrong, correct `eyes.json` and pass it with --shapes. The body keeps its weights, skeleton, clips and size; only the
triangles under the new lids go. Nothing here is approved: look at the result closed, half closed and from the side.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

if __package__:
    from . import refine, expressions, face_probe as probe, face_paint as fp
else:
    import refine
    import expressions
    import face_probe as probe
    import face_paint as fp

require = refine.require
SIDES = (("R","Right pupil","RightEye"),("L","Left pupil","LeftEye"))
RINGS = np.array([0,.10,.24,.42,.62,.82,1.])     # share of the way from the lid's edge to the old skin
BENDS = 5                                      # terms of a lid's curve
OVER = .0003                                   # metres the new skin lies above the old one
UPPER = 24                                     # edge points per lid, corners included


def unit(v):
    return v/np.linalg.norm(v,axis=-1,keepdims=True).clip(1e-12)


# ---------------------------------------------------------------- measuring the picture

def measure(rgb, pupil, d):
    """Eye opening and iris in picture pixels, from the white, the iris and the dark lashes around `pupil`."""
    from scipy import ndimage as nd
    k = 4
    r = int(round(.62*d))
    x0,y0 = int(round(pupil[0]))-r,int(round(pupil[1]))-r
    require(x0>=0 and y0>=0 and x0+2*r<rgb.shape[1] and y0+2*r<rgb.shape[0],"Eye too close to the picture's edge")
    crop = rgb[y0:y0+2*r+1,x0:x0+2*r+1]
    big = np.asarray(Image.fromarray(crop).resize((crop.shape[1]*k,crop.shape[0]*k),Image.Resampling.BICUBIC))
    tone = fp.lab(big)
    yy,xx = np.indices(tone.shape[:2])
    at = lambda px,py: ((px-x0+.5)*k-.5,(py-y0+.5)*k-.5)
    cx,cy = at(*pupil)
    chroma = np.hypot(tone[...,1],tone[...,2])
    corner = np.concatenate([tone[-4*k:,:].reshape(-1,3)])
    skin = np.median(corner,axis=0)
    near = ((xx-cx)/(.45*d*k))**2+((yy-cy)/(.24*d*k))**2<1
    # The white of the eye: paler than the skin and clearly less colourful than it.
    white = near&(tone[...,0]>.62*skin[0])&(chroma<.62*np.hypot(*skin[1:]))
    white = nd.binary_opening(white,iterations=k//2)
    # Towards the corners the white lies in shade. It may continue there, but not through the lashes.
    pale = near&(tone[...,0]>.5*skin[0])&(chroma<.8*np.hypot(*skin[1:]))
    pale = nd.binary_opening(pale,iterations=k//4)&nd.binary_dilation(white,iterations=round(.09*d*k))&(np.abs(xx-cx)>.15*d*k)
    white = nd.binary_propagation(white,mask=pale|white)
    part,n = nd.label(white)
    keep = [i for i in range(1,n+1) if (part==i).sum()>.0035*(d*k)**2]
    centre = {i:nd.center_of_mass(part==i) for i in keep}
    left = [i for i in keep if centre[i][1]<cx]
    right = [i for i in keep if centre[i][1]>cx]
    require(left and right,"Cannot find the white on both sides of an iris. Pass reviewed --shapes")
    a,b = (np.isin(part,s) for s in (left,right))
    row = slice(int(cy-.03*d*k),int(cy+.05*d*k)+1)
    inner = np.array([[np.nonzero(m[y])[0].max() if side else np.nonzero(m[y])[0].min() for y in range(row.start,row.stop) if m[y].any()]
                      for m,side in ((a,True),(b,False))],dtype=object)
    require(len(inner[0]) and len(inner[1]),"Cannot see both edges of an iris. Pass reviewed --shapes")
    x1,x2 = np.max(inner[0]),np.min(inner[1])
    radius,ix = (x2-x1)/2,(x1+x2)/2
    require(.05*d*k<radius<.25*d*k,"Implausible iris. Pass reviewed --shapes")
    # Inside of the opening: the white, and between its halves everything down to the iris's lower edge.
    ca,cb = np.nonzero(a.any(0))[0].min(),np.nonzero(b.any(0))[0].max()
    # Iris pixels: another colour than the skin's. Lashes and pupil are dark and stay out.
    tint = np.hypot(tone[...,1]-skin[1],tone[...,2]-skin[2])
    disc = np.hypot(xx-ix,(yy-cy)*.8)<1.05*radius
    iris = nd.binary_opening(near&disc&(tone[...,0]>.33*skin[0])&(tint>11),iterations=k//2)
    third = np.abs(xx-ix)<.35*radius
    require((iris&third).sum()>.05*radius**2,"Cannot see the iris's lower half. Pass reviewed --shapes")
    bottom = np.quantile([np.nonzero(c)[0].max() for c in (iris&third).T if c.any()],.5)
    eye = a|b|iris
    columns = [x for x in range(ca+k,cb-k+1) if eye[:,x].any()]
    top = np.array([np.nonzero(eye[:,x])[0].min() for x in columns])
    low = np.array([np.nonzero(eye[:,x])[0].max() for x in columns])
    # Where the dark pupil touches the lashes the picture shows no edge.
    inner_ = np.abs(np.array(columns)-ix)<.55*radius
    ca,cb = ca-.03*d*k,cb+.03*d*k                         # corners are in shadow and look like skin
    t = (np.array(columns)-ca)/(cb-ca)
    # Both lids meet in the corners, so all of it is fitted together: corner heights, height and lean of each lid.
    bend = 4*(t*(1-t))[:,None]*(2*t-1)[:,None]**np.arange(BENDS)
    rows = np.concatenate((np.column_stack((1-t,t,bend,0*bend)),np.column_stack((1-t,t,0*bend,bend))))
    goal = np.concatenate((top-.5,low+.5))
    # Without evidence lids are even arcs.
    lean = np.eye(2+2*BENDS)*np.r_[0,0,np.tile([0,.12,.12,.16,.16][:BENDS],2)]*np.sqrt(len(t))
    trust = np.concatenate((np.where(inner_,.2,1),np.ones(len(low))))
    weight = trust.copy()
    for _ in range(12):                                   # stray pixels must not bend a lid
        fit = np.linalg.lstsq(np.concatenate((rows*weight[:,None],lean)),np.append(goal*weight,np.zeros(len(lean))),rcond=None)[0]
        off = rows@fit-goal
        weight = trust/np.sqrt(1+(off/(.05*d*k))**2)
        # Eye pixels above the upper lid are proof against it; dark ones below it may be pupil or shadow.
        weight[:len(top)] *= np.where(off[:len(top)]>0,4,.5)
    ya,yb,up,down = fit[0],fit[1],fit[2:2+BENDS],fit[2+BENDS:]
    back = lambda x,y: [float((x+.5)/k-.5+x0),float((y+.5)/k-.5+y0)]
    size = lambda v: float(v/k)
    shape = dict(corner_a=back(ca,ya),corner_b=back(cb,yb),upper=[size(v) for v in up],lower=[size(v) for v in down],
                 iris=[*back(ix,bottom-radius*.97),size(radius)])
    check_shape(shape,d)
    return shape


def check_shape(s, d):
    a,b = np.array(s["corner_a"],float),np.array(s["corner_b"],float)
    x,y,r = map(float,s["iris"])
    values = np.concatenate((a,b,s["upper"],s["lower"],[x,y,r])).astype(float)
    require(np.isfinite(values).all() and all(1<=len(s[k])<=8 for k in ("upper","lower")),"Invalid eye shape")
    require(.25*d<b[0]-a[0]<.95*d and a[0]<x<b[0] and s["upper"][0]<s["lower"][0]-.05*d and 0<r<.3*d,
            "Implausible eye opening. Pass reviewed --shapes")
    t = np.linspace(.02,.98,40)
    require((edge(s,t,"upper")[:,1]<edge(s,t,"lower")[:,1]).all(),"The lids cross. Pass reviewed --shapes")


def edge(s, t, which):
    """Points along a lid's edge, t from corner a (picture left) to corner b."""
    t = np.asarray(t,float)
    a,b = np.array(s["corner_a"],float),np.array(s["corner_b"],float)
    p = a+(b-a)*t[:,None]
    p[:,1] += 4*t*(1-t)*sum(v*(2*t-1)**i for i,v in enumerate(s[which]))
    return p


def lashes(rgb, s, d):
    """Along the upper lid from corner a to b: is there a dark line right above the opening?"""
    from scipy import ndimage as nd
    tone = fp.lab(rgb)[...,0]
    line = edge(s,np.linspace(.04,.96,47),"upper")
    x,y = line.T
    dark = np.min([nd.map_coordinates(tone,[y-k*d,x],order=1,mode="nearest") for k in np.linspace(0,.07,6)],axis=0)
    box = tone[max(0,int(y.min()-.6*d)):int(y.max()+.6*d)]
    return dark<.45*np.median(box)


def whole(rgb, shapes, d, squeeze=1.):
    """Hair may hide an outer corner in the picture. The other eye, mirrored, says what is under it.

    squeeze below 1 draws that corner in, for heads with too little skin under the hair."""
    from scipy import ndimage as nd
    seen = {k:lashes(rgb,s,d) for k,s in shapes.items()}
    good,bad = sorted(seen,key=lambda k:-seen[k].mean())
    if seen[good].mean()<.9 or seen[bad].mean()>.85:
        return rgb,shapes,None
    g,b = shapes[good],shapes[bad]
    (gx,gy,gr),(bx,by,_) = g["iris"],b["iris"]
    turn = lambda p: [bx-(p[0]-gx),by+(p[1]-gy)]
    flip = lambda v: [x*(-1)**i for i,x in enumerate(v)]
    new = dict(corner_a=turn(g["corner_b"]),corner_b=turn(g["corner_a"]),upper=flip(g["upper"]),lower=flip(g["lower"]),iris=[bx,by,gr])
    side = 1 if bx>gx else -1
    far = abs(new["corner_b" if side>0 else "corner_a"][0]-bx)
    def draw_in(u):
        return u*(1-(1-squeeze)*np.clip(u/far,0,1.5))
    if squeeze<1:
        t = np.linspace(0,1,200)
        lines = {w:edge(new,t,w) for w in ("upper","lower")}
        for line in lines.values():
            line[:,0] = bx+side*draw_in((line[:,0]-bx)*side)
        a,b_ = lines["upper"][0],lines["upper"][-1]
        new.update(corner_a=a.tolist(),corner_b=b_.tolist())
        for w,line in lines.items():
            t_ = (line[:,0]-a[0])/(b_[0]-a[0])
            bend = 4*(t_*(1-t_))[:,None]*(2*t_-1)[:,None]**np.arange(BENDS)
            new[w] = np.linalg.lstsq(bend,line[:,1]-a[1]-(b_[1]-a[1])*t_,rcond=None)[0].tolist()
    # Only the hidden side of the picture is taken over, from where the lashes stop.
    x = edge(new,np.linspace(.04,.96,47),"upper")[:,0]
    here = lashes(rgb,new,d)
    order = np.argsort(x*side)
    k = 0
    while k<47 and (here[order[k:k+3]].all() or (x[order[k]]-bx)*side<-.5*gr):
        k += 1
    start = x[order[min(k,46)]]*side-.03*d
    yy,xx = np.indices(rgb.shape[:2])
    u = np.linspace(-2*far,1.5*far,700)
    column = np.interp((xx-bx)*side,draw_in(u),u)*side
    other = np.stack([nd.map_coordinates(rgb[...,c].astype(float),[yy-by+gy,gx-column],order=3,mode="nearest") for c in range(3)],-1)
    r = np.hypot((xx-bx)/(.62*d),(yy-by-.02*d)/(.27*d))
    share = (fp.ramp(xx*side,start-.05*d,start+.03*d)*(1-fp.ramp(r,.8,1.)))[...,None]
    out = np.rint(np.clip(rgb*(1-share)+other*share,0,255)).astype(np.uint8)
    return out,dict(shapes,**{bad:new}),bad


def iris_colours(rgb, s):
    """Pupil size and the iris's colour by distance from its centre, without the highlight; and the white."""
    from scipy import ndimage as nd
    x,y,r = s["iris"]
    n = 96
    yy,xx = np.mgrid[-1:1:n*1j,-1:1:n*1j]
    px = np.stack([nd.map_coordinates(rgb[...,c].astype(float),[y+yy*r,x+xx*r],order=1,mode="nearest") for c in range(3)],-1)
    rho = np.hypot(xx,yy)
    light = px@[.299,.587,.114]
    span = edge(s,np.clip((x+xx.ravel()*r-s["corner_a"][0])/(s["corner_b"][0]-s["corner_a"][0]),0,1),"upper")[:,1].reshape(n,n)
    seen = (y+yy*r>span+.12*r)&(rho<1)
    require(seen.mean()>.2,"The iris is hidden")
    bins = np.linspace(0,1,13)
    rows = []
    for lo,hi in zip(bins,bins[1:]):
        m = seen&(rho>=lo)&(rho<hi)
        rows.append(np.quantile(px[m],.4,axis=0) if m.sum()>4 else None)
    good = [i for i,v in enumerate(rows) if v is not None]
    table = np.stack([np.interp(range(12),good,[rows[i][c] for i in good]) for c in range(3)],-1)
    shade = table@[.299,.587,.114]
    bright = shade[4:10].max()
    dark = np.quantile(light[seen&(rho<.7)],.03)
    inside = shade<(dark+bright)/2
    pupil = float(bins[1+max([i for i in range(7) if inside[:i+1].all()],default=1)])
    mid = seen&(rho>pupil+.1)&(rho<.85)
    slope = np.polyfit(yy[mid],light[mid],1)[0]/max(1,light[mid].mean())
    t = np.linspace(.08,.92,30)
    up,low = edge(s,t,"upper"),edge(s,t,"lower")
    grid = np.concatenate([up+(low-up)*f for f in np.linspace(.3,.8,8)])
    grid = grid[np.hypot(grid[:,0]-x,grid[:,1]-y)>1.2*r]
    require(len(grid)>5,"No white beside the iris")
    white = np.column_stack([nd.map_coordinates(rgb[...,c].astype(float),grid.T[::-1],order=1,mode="nearest") for c in range(3)])
    return dict(table=table,pupil=min(max(pupil,.2),.65),pupil_rgb=np.quantile(px[seen&(rho<.7)],.05,axis=0),slope=float(np.clip(slope,-.35,.35)),
                white=np.quantile(white,.65,axis=0))


def own_picture(rgb, s, skin):
    """The eye as the picture shows it, eight times finer: (pixels, inside the opening 0..1, function from picture to
    these pixels). Colours of the eye are continued under the lids, those of the lashes are left out."""
    from scipy import ndimage as nd
    k = 8
    a,b = np.array(s["corner_a"]),np.array(s["corner_b"])
    pad = 4
    t = np.linspace(0,1,80)
    line = np.concatenate((edge(s,t,"upper"),edge(s,t[::-1],"lower")))
    x0,y0 = np.floor(line.min(0)).astype(int)-pad
    x1,y1 = np.ceil(line.max(0)).astype(int)+pad+1
    big = np.asarray(Image.fromarray(rgb[y0:y1,x0:x1]).resize(((x1-x0)*k,(y1-y0)*k),Image.Resampling.LANCZOS)).astype(float)
    mask = Image.new("L",big.shape[1::-1])
    place = lambda p: (np.asarray(p,float)-[x0,y0]+.5)*k-.5
    ImageDraw.Draw(mask).polygon([tuple(v) for v in place(line)],fill=255)
    # Where hair hid the eye the picture has been filled with skin. That is not the eye either.
    tone = fp.lab(np.clip(big,0,255).astype(np.uint8))
    iy,ix = place(s["iris"][:2])[::-1]
    yy,xx = np.indices(big.shape[:2])
    cover = (tone[...,0]>.6*skin[0])&(np.hypot(tone[...,1],tone[...,2])>.75*np.hypot(*skin[1:]))&(np.hypot(xx-ix,yy-iy)>1.2*k*s["iris"][2])
    cover = nd.binary_opening(cover,iterations=k//2)
    deep = nd.distance_transform_edt((np.asarray(mask)>0)&~nd.binary_dilation(cover,iterations=k))/k
    return big,deep,place


def eye_picture(c, iris_angle, size=512, own=None, s=None, back=None):
    """The ball's skin. Distance from the middle is the angle from the gaze direction, 90 degrees at the rim."""
    y,x = np.mgrid[-1:1:size*1j,-1:1:size*1j]
    angle = np.hypot(x,y)*np.pi/2
    rho = angle/iris_angle
    k = (np.clip(rho,0,1)*12-.5).clip(0,11)
    iris = np.stack([np.interp(k,range(12),c["table"][:,i]) for i in range(3)],-1)
    direction = np.divide(y,np.hypot(x,y),out=np.zeros_like(y),where=np.hypot(x,y)>0)
    iris = iris*(1+c["slope"]*direction*rho.clip(0,1))[...,None]
    soft = 1.2/size*np.pi/iris_angle
    hole = 1-fp.ramp(rho,c["pupil"]-2*soft-.05,c["pupil"]+.05)
    iris = iris*(1-hole[...,None])+np.array(c["pupil_rgb"])*hole[...,None]
    white = np.array(c["white"])*(1-.25*np.clip((angle-.9)/.6,0,1))[...,None]
    rim = fp.ramp(rho,1-2*soft-.03,1+.05)[...,None]
    white = white*(1-.3*np.clip((-y-.05)/.35,0,1))[...,None]      # the upper lid's shadow
    out = iris*(1-rim)+white*rim
    if own:
        from scipy import ndimage as nd
        big,deep,place = own
        at = place(back(x,y,angle)).reshape(-1,2).T[::-1]
        look = lambda a: nd.map_coordinates(a,at,order=1,mode="constant",cval=0).reshape(size,size)
        share = fp.ramp(look(deep),0,.35)*(angle<1.3)
        shown = np.stack([look(big[:,:,i]) for i in range(3)],-1)
        # Under the lids the picture's last row is continued, fading into the plain model of the eye.
        solid = (look(deep)>1.1)&(angle<1.3)
        # Iris continues as iris, up to its dark outline, and white as white.
        carry = out.copy()
        for mine,known,far in ((rho<1.08,solid&(rho<.9),.6),(rho>=1.08,solid&(rho>1.25),.5)):
            if not known.any():
                continue
            gap,near = nd.distance_transform_edt(~known,return_indices=True)
            tone = shown[tuple(near)]
            tone = nd.gaussian_filter(tone,(8,8,0))
            keep = np.exp(-(gap*np.pi/size/iris_angle/far)**2)
            keep = np.where(rho<1.08,keep*(1-fp.ramp(rho,.8,1.)),keep)
            carry = np.where(mine[...,None],out*(1-keep[...,None])+tone*keep[...,None],carry)
        carry = np.clip(carry,0,255)
        out = shown*share[...,None]+carry*(1-share[...,None])
    return np.clip(out,0,255).astype(np.uint8)


# ---------------------------------------------------------------- the frame all geometry is built in

class Frame:
    """Picture-aligned space in metres: x to the picture's right, y up, z towards the camera."""
    def __init__(self, view, box):
        p,toward = probe.camera(view)
        self.scale = np.linalg.norm(p[0,:3])
        self.axes = np.stack((p[0,:3]/self.scale,-p[1,:3]/np.linalg.norm(p[1,:3]),toward))
        require(np.allclose(self.axes@self.axes.T,np.eye(3),atol=1e-3),"Expected square pixels")
        self.shift = np.array([p[0,3],p[1,3]])
        self.box = np.array(box[:2],float)
    def into(self, xyz):
        return xyz@self.axes.T
    def back(self, q):
        return q@np.linalg.inv(self.axes).T
    def pixel(self, xy):
        """Crop pixel (centres at whole numbers) of a frame point."""
        return np.asarray(xy)[...,:2]*[self.scale,-self.scale]+self.shift-self.box-.5
    def metres(self, px):
        return (np.asarray(px,float)+.5+self.box-self.shift)/[self.scale,-self.scale]


def inside_polygon(points, polygon):
    x,y = points.T
    out = np.zeros(len(points),bool)
    for (x1,y1),(x2,y2) in zip(polygon,np.roll(polygon,-1,axis=0)):
        cross = (y1>y)!=(y2>y)
        with np.errstate(divide="ignore",invalid="ignore"):
            out ^= cross&(x<(x2-x1)*(y-y1)/(y2-y1)+x1)
    return out


def skin_around(model, q, collar, labels):
    """Triangles of the face near an eye: (is skin, height above the smooth face). Hair in front of it is not skin."""
    middle = q[model.faces].mean(1)
    centre = collar.mean(0)
    wide = centre+(collar-centre)*1.5
    pixels,uv = refine.texture(model)
    tone = fp.lab(probe.sample(pixels,uv[model.faces].mean(1))[None,:,:3].copy())[0]
    scale = np.array([.5,1,1])
    to_hair = np.linalg.norm((tone-labels["hair"])*scale,axis=1)
    hairy = (to_hair<np.linalg.norm((tone-labels["skin"])*scale,axis=1))&(to_hair<16)
    near = inside_polygon(middle[:,:2],wide)
    p = q[model.faces]
    flat = np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])[:,2]/2       # area as the camera sees it
    # The face is one gently bent sheet. Hair in front of it and strands welded to it are not.
    face = np.flatnonzero(near&~hairy&(flat>0))
    require(len(face)>20,"No skin around the eye")
    def terms(xy):
        x,y = ((xy-centre)*20).T
        return np.column_stack((np.ones_like(x),x,y,x*x,x*y,y*y))
    a,z,w = terms(middle[face][:,:2]),middle[face][:,2],flat[face]
    weight = np.sqrt(w)
    for _ in range(25):
        fit = np.linalg.lstsq(a*weight[:,None],z*weight,rcond=None)[0]
        weight = np.sqrt(w)/(1+((z-a@fit)/.004)**2)
    off = middle[:,2]-terms(middle[:,:2])@fit
    return near&(np.abs(off)<.016)&~(hairy&(off>.003)),off


def drop(q, faces, normals, xy):
    """Nearest skin seen from the front at each point: height, normal and corner to copy weights from; NaN off the skin."""
    z = np.full(len(xy),np.nan)
    n = np.zeros((len(xy),3))
    source = np.zeros(len(xy),int)
    p = q[faces]
    for i,at in enumerate(xy):
        near = np.flatnonzero((p[:,:,:2].min(1)<=at).all(1)&(p[:,:,:2].max(1)>=at).all(1))
        t = p[near]
        e1,e2,g = t[:,1,:2]-t[:,0,:2],t[:,2,:2]-t[:,0,:2],at-t[:,0,:2]
        det = e1[:,0]*e2[:,1]-e1[:,1]*e2[:,0]
        det = np.where(np.abs(det)<1e-14,np.nan,det)
        u = (g[:,0]*e2[:,1]-g[:,1]*e2[:,0])/det
        v = (e1[:,0]*g[:,1]-e1[:,1]*g[:,0])/det
        ok = (u>=-1e-6)&(v>=-1e-6)&(u+v<=1+1e-6)
        if ok.any():
            b = np.column_stack((1-u-v,u,v))[ok]
            h = (b*t[ok][:,:,2]).sum(1)
            k = h.argmax()
            z[i] = h[k]
            tri = faces[near[ok][k]]
            n[i] = unit((b[k][:,None]*normals[tri]).sum(0))
            source[i] = tri[b[k].argmax()]
    return z,n,source


def eye(model, frame, q, normals, shape, move, d, labels, lid_gap=None):
    """All geometry of one eye in frame space."""
    from scipy.interpolate import RBFInterpolator
    from scipy.optimize import least_squares
    t = (1-np.cos(np.linspace(0,np.pi,UPPER)))/2            # closer together at the corners
    # One way round: along the lower lid from a to b, back along the upper one. Counterclockwise in frame space.
    lower,upper = edge(shape,t,"lower"),edge(shape,t[::-1],"upper")
    rim_px = np.concatenate((lower,upper[1:-1]))
    rim_t = np.concatenate((t,t[::-1][1:-1]))
    is_upper = np.arange(len(rim_px))>=UPPER
    rim = frame.metres(move(rim_px))
    metre = 1/frame.scale
    centre = rim.mean(0)
    n = len(rim)
    # The new skin reaches past the lashes, widest at the top where the lid folds.
    along = np.roll(rim,-1,axis=0)-np.roll(rim,1,axis=0)
    outward = unit(np.column_stack((along[:,1],-along[:,0])))
    outward *= np.sign((outward*(rim-centre)).sum())
    wide = (.13+.05*np.clip(outward[:,1],0,1))*d*metre
    where = rim+outward*wide[:,None]
    for _ in range(3):
        where = (np.roll(where,1,axis=0)+2*where+np.roll(where,-1,axis=0))/4
    skin,off = skin_around(model,q,where,labels)
    within = rim+.8*(where-rim)
    corners = q[model.faces][:,:,:2]
    chosen = skin&np.all([inside_polygon(corners[:,i],within) for i in range(3)],axis=0)
    # A strand or shard that stands off the face beyond the lashes is no lid. Without it there would be a hole from the side.
    # The white of the painted eye always goes, or it would stay open beside a closed lid.
    pixels,uv = refine.texture(model)
    about = np.flatnonzero((off>-.03)&(off<.02)&np.all([inside_polygon(corners[:,i],where) for i in range(3)],axis=0))
    tone = np.stack([fp.lab(probe.sample(pixels,np.array(m)@uv[model.faces[about]].astype(float))[None,:,:3].copy())[0] for m in ((1/3,1/3,1/3),(.7,.15,.15),(.15,.7,.15),(.15,.15,.7))])
    pale = np.zeros(len(chosen),bool)
    pale[about] = ((tone[...,0]>.55*labels["skin"][0])&(np.hypot(tone[...,1],tone[...,2])<.62*np.hypot(*labels["skin"][1:]))).any(0)
    chosen &= (np.abs(off)<.006)|inside_polygon(corners.mean(1),rim+.35*(where-rim))
    chosen |= pale
    require(chosen.sum()>10,"Nothing to cut open: the mesh around the eye is too coarse")
    rest = skin&~chosen
    points = np.unique(model.faces[rest])
    points = points[(normals[points][:,2]>.1)&~inside_polygon(q[points][:,:2],rim+.95*(where-rim))]
    _,first = np.unique(np.round(q[points][:,:2],5),axis=0,return_index=True)
    points = points[first]
    require(len(points)>30,"Too little skin around the eye")
    # Skin without the modelled lids: a smooth sheet through everything outside the cut.
    sheet = RBFInterpolator(q[points][:,:2],q[points][:,2],kernel="thin_plate_spline",smoothing=1e-4,neighbors=min(200,len(points)))
    edge_z,edge_n,source = drop(q,model.faces[rest],normals,where)
    bare = ~np.isfinite(edge_z)
    edge_z = np.where(bare,sheet(where),edge_z)
    far = [np.linalg.norm(q[points][:,:2]-p,axis=1).argmin() for p in where]
    source = np.where(bare,points[far],source)
    edge_n = np.where(bare[:,None],normals[points[far]],edge_n)
    rim3 = np.column_stack((rim,sheet(rim)))
    corner = np.linalg.norm(rim3[0]-rim3[UPPER-1])
    # The ball should touch the opening and stay under the skin around it.
    around = points[(np.linalg.norm(q[points][:,:2]-centre,axis=1)<1.3*corner)]
    def misfit(p):
        r = p[3]*corner
        lie = np.linalg.norm(rim3-p[:3],axis=1)-r
        under = np.linalg.norm(q[around]-p[:3],axis=1)-r-.0015
        out = np.concatenate((lie,3*np.minimum(0,under)*(len(rim3)/len(around))**.5))
        return out
    fit = least_squares(misfit,[*(rim3.mean(0)-[0,0,corner*.45]),.6],bounds=([-np.inf]*3+[.53],[np.inf]*3+[.72]),x_scale=[.01,.01,.01,.1])
    ball,radius = fit.x[:3],float(fit.x[3]*corner)
    lie = fit.fun[:len(rim3)]
    require(ball[2]<rim3[:,2].mean() and np.sqrt(np.mean(lie**2))<.2*radius,"No ball fits behind this opening")
    def over(xy,r):
        """Front of a ball of radius r, continued downwards beyond its outline."""
        s = ((xy-ball[:2])**2).sum(-1)
        edge_ = (.94*r)**2
        z = np.sqrt(r*r-np.minimum(s,edge_))
        return ball[2]+z-np.where(s>edge_,(np.sqrt(s)-np.sqrt(edge_))*2.6,0)
    pair_low = frame.metres(move(np.concatenate((lower,edge(shape,rim_t[UPPER:],"lower")))))
    pair_up = frame.metres(move(np.concatenate((edge(shape,t,"upper"),upper[1:-1]))))
    meet = pair_low+.24*(pair_up-pair_low)
    lap = .0005*np.minimum(1,np.linalg.norm(pair_up-pair_low,axis=1)/.004)
    shut = meet+np.column_stack((0*lap,np.where(is_upper,-lap,lap)))
    reach = np.linalg.norm(where-rim,axis=1)
    def lids(edge_xy,gap):
        rows = []
        share = np.clip(reach/np.linalg.norm(where-edge_xy,axis=1),.2,1)
        for s in RINGS:
            # A closing lid unfolds from its crease: lashes keep their width, the skin further up does the stretching.
            xy = edge_xy+(s*share+(1-share)*s*s*(3-2*s))[:,None]*(where-edge_xy)
            w = 1-fp.ramp(s,.15,.8)
            on = over(xy,radius+gap+np.where(is_upper,.0003,0))
            skin = sheet(xy)
            z = w*on+(1-w)*skin
            z = np.maximum(z,on)
            if s==1:
                xy,z = where,edge_z+OVER               # lies on the old skin, by the thickness of a hair
            rows.append(np.column_stack((xy,z)))
        return np.concatenate(rows)
    def clear(opened,closed):
        """Smallest distance between lids and ball over the whole movement, also inside the triangles."""
        inner = quads[(quads<n*(len(RINGS)-1)).all(1)]
        low = np.inf
        for b in np.linspace(0,1,9):
            v = opened+b*(closed-opened)
            for m in ((1/3,1/3,1/3),(.5,.5,0),(0,.5,.5),(.5,0,.5),(1,0,0)):
                low = min(low,float((np.linalg.norm((v[inner]*np.array(m)[None,:,None]).sum(1)-ball,axis=1)-radius).min()))
        return low
    quads = []
    for r in range(len(RINGS)-1):
        for i in range(n):
            a,b,c,e = r*n+i,r*n+(i+1)%n,(r+1)*n+i,(r+1)*n+(i+1)%n
            quads += [(a,c,b),(b,c,e)]
    quads = np.array(quads)
    # Lids move in straight lines past a round ball, so they need air: raise them until they never touch it.
    gap = lid_gap or .0004
    for _ in range(60):
        opened,closed = lids(rim,gap),lids(shut,gap)
        least = clear(opened,closed)
        if least>=.00015 or lid_gap:
            break
        gap += .0001
    require(least>0,"The lids would cut into the ball")
    # Where old skin is left under the new, the new one lies on top of it. Otherwise the two flicker through each other.
    from scipy.interpolate import LinearNDInterpolator
    from scipy.spatial import cKDTree
    left = q[model.faces[rest]]
    left = left[(np.cross(left[:,1]-left[:,0],left[:,2]-left[:,0])[:,2]>0)&(np.abs(off[rest])<.006)]
    ridge = (np.array([(i,j,6-i-j) for i in range(7) for j in range(7-i)])/6@left).reshape(-1,3)
    for v in (opened,closed):
        outer = np.arange(n,len(v))
        z = drop(q,model.faces[rest],normals,v[outer,:2])[0]+OVER
        z = np.where(np.isfinite(z)&(z-v[outer,2]<.004),z,-np.inf)
        v[outer,2] = np.maximum(v[outer,2],z)
        # The same for ridges of the old skin between the new points.
        for _ in range(4):
            flat = LinearNDInterpolator(v[outer,:2],v[outer,2])
            low = ridge[:,2]+OVER-flat(ridge[:,:2])
            sunk = np.flatnonzero((low>2e-5)&(low<.004))
            if not len(sunk):
                break
            near = cKDTree(v[outer,:2]).query(ridge[sunk,:2],k=3)[1]
            lift = np.zeros(len(outer))
            np.maximum.at(lift,near.ravel(),np.repeat(low[sunk],3))
            v[outer,2] += lift
    verts,faces = opened,quads
    away = np.cross(verts[faces[:,1]]-verts[faces[:,0]],verts[faces[:,2]]-verts[faces[:,0]])[:,2]
    if away.sum()<0:
        faces = faces[:,::-1]
    # Iris and its direction.
    ix,iy,ir = shape["iris"]
    look_at = frame.metres(move(np.array([[ix,iy]])))[0]
    f = unit(np.append(look_at,over(look_at[None],radius)[0])-ball)
    return dict(chosen=chosen,verts=verts,shut=closed,faces=faces,edge_normals=edge_n,source=np.tile(source,len(RINGS)),bare=float(bare.mean()),ball=ball,radius=radius,
                forward=f,iris_angle=float(np.arcsin(min(.9,ir*metre/radius))),gap=gap,least=least,
                misfit=float(np.sqrt(np.mean(lie**2))),stands_out=float((radius-np.linalg.norm(q[around]-ball,axis=1)).max()),moved=float(np.abs(rim3[:,2]-opened[:n,2]).max()))


def vertex_normals(v, faces):
    out = np.zeros_like(v)
    w = np.cross(v[faces[:,1]]-v[faces[:,0]],v[faces[:,2]]-v[faces[:,0]])
    for i in range(3):
        np.add.at(out,faces[:,i],w)
    return unit(out)


def ball_mesh(e, rings=22, spokes=36, turn=np.deg2rad(28)):
    """A cap around the gaze direction, relative to the ball's centre; its texture coordinates are angles."""
    f = e["forward"]
    # Only what can ever come into view, so nothing of it sticks out behind the temple.
    edge_ = unit(e["verts"][:len(e["edge_normals"])]-e["ball"])
    reach = min(np.deg2rad(88),float(np.arccos((edge_@f).min()))+turn)
    right = unit(np.cross([0,1.,0],f))
    up = np.cross(f,right)
    a = np.concatenate(([0.],np.repeat(np.linspace(reach/rings,reach,rings),spokes)))
    b = np.concatenate(([0.],np.tile(np.arange(spokes)*2*np.pi/spokes,rings)))
    n = np.cos(a)[:,None]*f+np.sin(a)[:,None]*(np.cos(b)[:,None]*right+np.sin(b)[:,None]*up)
    uv = np.column_stack((.5+a/np.pi*np.cos(b),.5-a/np.pi*np.sin(b)))
    faces = [(0,1+i,1+(i+1)%spokes) for i in range(spokes)]
    for r in range(rings-1):
        for i in range(spokes):
            p,q,s,t = 1+r*spokes+i,1+r*spokes+(i+1)%spokes,1+(r+1)*spokes+i,1+(r+1)*spokes+(i+1)%spokes
            faces += [(p,s,t),(p,t,q)]
    return n*e["radius"],n,uv,np.array(faces)


def lids_picture(rgb, shapes, k=4):
    """The face without its eyes: the opening is filled from the lashes around it, so nothing white follows a lid."""
    from scipy import ndimage as nd
    big = Image.fromarray(rgb).resize((rgb.shape[1]*k,rgb.shape[0]*k),Image.Resampling.BICUBIC)
    mask = Image.new("L",big.size)
    draw = ImageDraw.Draw(mask)
    t = np.linspace(0,1,40)
    for s in shapes:
        p = np.concatenate((edge(s,t,"lower"),edge(s,t[::-1],"upper")))
        draw.polygon([tuple((v+.5)*k-.5) for v in p],fill=255)
    hole = nd.binary_dilation(np.asarray(mask)>0,iterations=round(.7*k))
    # A lid ends in its lashes: along the opening the darkest colour within a pixel counts, not a pale rest of the eye.
    a = np.asarray(big).astype(float)
    disk = np.argwhere(np.hypot(*np.mgrid[-k:k+1,-k:k+1])<=k)-k
    near = nd.distance_transform_edt(hole,return_distances=False,return_indices=True)
    out = a.copy()
    y,x = np.nonzero(hole)
    at = np.stack((near[0][y,x],near[1][y,x]),1)[:,None]+disk
    at = at.clip(0,np.array(hole.shape)-1)
    tone = a[at[...,0],at[...,1]]@[.299,.587,.114]+1e3*hole[at[...,0],at[...,1]]
    pick = at[np.arange(len(at)),tone.argmin(1)]
    out[y,x] = a[pick[:,0],pick[:,1]]
    soft = nd.gaussian_filter(out,(.4*k,.4*k,0))
    out[hole] = soft[hole]
    return np.clip(np.rint(out),0,255).astype(np.uint8)


# ---------------------------------------------------------------- the file

def png(a):
    b = io.BytesIO()
    Image.fromarray(a).save(b,format="PNG",compress_level=6)
    return b.getvalue()


def add_image(model, data):
    d = model.doc
    model.bin = model.bin+bytes(-len(model.bin)%4)
    d["bufferViews"].append(dict(buffer=0,byteOffset=len(model.bin),byteLength=len(data)))
    model.bin.extend(data)
    d["images"].append(dict(mimeType="image/png",bufferView=len(d["bufferViews"])-1))
    texture = dict(source=len(d["images"])-1)
    if d.get("samplers"):
        texture["sampler"] = 0
    d["textures"].append(texture)
    return len(d["textures"])-1


def add_material(model, name, texture, rough):
    model.doc["materials"].append(dict(name=name,pbrMetallicRoughness=dict(baseColorTexture=dict(index=texture),
                                       metallicFactor=0,roughnessFactor=rough)))
    return len(model.doc["materials"])-1


def globals_of(doc):
    """Rest transforms of all nodes. Misa's rigs use translation, rotation and scale only."""
    from scipy.spatial.transform import Rotation
    parent = {c:i for i,n in enumerate(doc["nodes"]) for c in n.get("children",[])}
    done = {}
    def world(i):
        if i not in done:
            n = doc["nodes"][i]
            require("matrix" not in n,"Unsupported node transform")
            m = np.eye(4)
            m[:3,:3] = Rotation.from_quat(n.get("rotation",[0,0,0,1])).as_matrix()*np.array(n.get("scale",[1,1,1]))
            m[:3,3] = n.get("translation",[0,0,0])
            done[i] = world(parent[i])@m if i in parent else m
        return done[i]
    return [world(i) for i in range(len(doc["nodes"]))]


def settle(model, points, centres, full=.044, none=.07):
    """Skin close to an eye follows the head alone. Automatic weights leave a few percent of the neck there, which nobody
    sees on a painted eye but pushes the lids millimetres into a ball that turns with the skull."""
    d = model.doc
    skin, = d["skins"]
    names = [d["nodes"][j].get("name") for j in skin["joints"]]
    require("Head" in names,"No bone called Head")
    head = names.index("Head")
    ref = model.attrs["JOINTS_0"]
    joints = model.read(ref,"VEC4",(5121,5123)).copy()
    old = model.read(model.attrs["WEIGHTS_0"],"VEC4")
    weights = old/old.sum(1,keepdims=True).astype(float)
    near = np.min([np.linalg.norm(points-c,axis=1) for c in centres],axis=0)
    x = ((none-near)/(none-full)).clip(0,1)
    share = x*x*(3-2*x)
    own = np.where(joints==head,weights,0).sum(1)
    ids = np.flatnonzero((share>0)&(own<1-1e-6))
    for i in ids:
        slots = np.flatnonzero((joints[i]==head)&(weights[i]>0))
        k = slots[0] if len(slots) else weights[i].argmin()
        if not len(slots):
            joints[i,k],weights[i,k] = head,0
            weights[i] /= weights[i].sum()
        weights[i] *= 1-share[i]
        weights[i,k] += share[i]
    rest = np.setdiff1d(np.arange(len(old)),ids)
    weights = weights.astype("<f4")
    weights[rest] = old[rest]
    model.attrs["JOINTS_0"] = model.append_array(joints,"VEC4",model.doc["accessors"][ref]["componentType"],34962)
    model.attrs["WEIGHTS_0"] = model.append_array(weights,"VEC4",5126,34962)
    return joints,weights,ids


def add_eye_bones(model, centres):
    """Two bones under Head, axes along the model's, so that a turn around local Y looks sideways and X up or down."""
    from scipy.spatial.transform import Rotation
    d = model.doc
    skin, = d["skins"]
    names = [d["nodes"][j].get("name") for j in skin["joints"]]
    require("Head" in names,"No bone called Head")
    require(not {"LeftEye","RightEye"}&{n.get("name") for n in d["nodes"]},"This character already has eye bones")
    head = skin["joints"][names.index("Head")]
    head_world = globals_of(d)[head]
    old = model.read(skin["inverseBindMatrices"],"MAT4").reshape(-1,4,4).transpose(0,2,1)
    # Vertices live in the skin's own space; the head's bind matrix leads there.
    bind = np.linalg.inv(old[names.index("Head")])
    new,index = [],{}
    for name,c in centres.items():
        local = np.linalg.inv(bind)@np.append(c,1)
        q = Rotation.from_matrix(unit(bind[:3,:3].T).T).inv().as_quat()
        node = dict(name=name,translation=local[:3].tolist(),rotation=q.tolist())
        d["nodes"].append(node)
        i = len(d["nodes"])-1
        d["nodes"][head].setdefault("children",[]).append(i)
        index[name] = len(skin["joints"])
        skin["joints"].append(i)
        m = np.eye(4)
        m[:3,:3] = bind[:3,:3]@Rotation.from_quat(q).as_matrix()
        m[:3,3] = c
        new.append(np.linalg.inv(m))
    # The third column of a bind matrix must stay a rigid transform.
    require(np.allclose(head_world[:3,:3].T@head_world[:3,:3],np.eye(3),atol=1e-3),"Scaled head bone")
    skin["inverseBindMatrices"] = model.append_array(np.concatenate((old,new)).transpose(0,2,1).reshape(-1,16).astype("<f4"),"MAT4",5126)
    return index


def add_mesh(model, name, mesh, material, joints, weights, targets=None):
    """One skinned mesh beside the body. `mesh` is positions, normals, uv, faces in model space."""
    d = model.doc
    v,n,uv,f = mesh
    attrs = dict(POSITION=model.append_array(v.astype("<f4"),"VEC3",5126,34962),NORMAL=model.append_array(n.astype("<f4"),"VEC3",5126,34962),
                 TEXCOORD_0=model.append_array(uv.astype("<f4"),"VEC2",5126,34962),
                 JOINTS_0=model.append_array(joints.astype("u1"),"VEC4",5121,34962),
                 WEIGHTS_0=model.append_array(weights.astype("<f4"),"VEC4",5126,34962))
    prim = dict(attributes=attrs,indices=model.append_array(f.ravel().astype("<u4"),"SCALAR",5125,34963),material=material)
    item = dict(name=name,primitives=[prim])
    if targets:
        prim["targets"] = [dict(POSITION=model.append_array(p.astype("<f4"),"VEC3",5126,34962),
                                NORMAL=model.append_array(q.astype("<f4"),"VEC3",5126,34962)) for _,p,q in targets]
        item.update(weights=[0.]*len(targets),extras=dict(targetNames=[t[0] for t in targets]))
    body = d["nodes"][model.node]
    parent, = [m["children"] for m in d["nodes"] if model.node in m.get("children",[])] or [
        s["nodes"] for s in d["scenes"] if model.node in s["nodes"]]
    d["meshes"].append(item)
    d["nodes"].append(dict({k:v for k,v in body.items() if k in ("skin","translation","rotation","scale")},name=name,mesh=len(d["meshes"])-1))
    parent.append(len(d["nodes"])-1)


# Seconds, left blink, right blink, sideways and upwards in degrees. Ends as it starts. Then the clip shows each of the
# other shapes, half a second apart, and all of them together.
FACE_CLIP = ((0,0,0,0,0),(.5,0,0,0,0),(.6,1,0,0,0),(.75,0,0,0,0),(1.1,0,0,0,0),(1.2,0,1,0,0),(1.35,0,0,0,0),(1.7,0,0,0,0),
             (1.8,1,1,0,0),(1.95,0,0,0,0),(2.3,0,0,20,0),(2.6,0,0,20,0),(2.8,0,0,-20,0),(3.1,0,0,-20,0),(3.3,0,0,0,-12),
             (3.6,0,0,0,10),(3.9,.5,.5,0,10),(4.2,0,0,0,0),(4.5,0,0,0,0))


def add_face_clip(model):
    """`face-check`: both blinks, gaze and back to neutral. It moves nothing the body clips move."""
    from scipy.spatial.transform import Rotation
    d = model.doc
    lids = next(m for m in d["meshes"] if m.get("name")=="Lids")["extras"]["targetNames"]
    extra = len(lids)-2
    keys = np.zeros((len(FACE_CLIP)+(2*extra+2 if extra else 0),5+extra))
    keys[:len(FACE_CLIP),:5] = FACE_CLIP
    if extra:
        for i in range(extra+1):
            row = len(FACE_CLIP)+2*i
            keys[row:row+2,0] = [4.5+.7*i+.35,4.5+.7*i+.7]
            keys[row,5:] = np.eye(extra)[i] if i<extra else 1
    t = model.append_array(keys[:,:1].astype("<f4"),"SCALAR",5126)
    def sampler(values, kind):
        clip["samplers"].append(dict(input=t,output=model.append_array(values.astype("<f4"),kind,5126),interpolation="LINEAR"))
        return len(clip["samplers"])-1
    clip = dict(name="face-check",channels=[],samplers=[])
    where = {n.get("name"):i for i,n in enumerate(d["nodes"])}
    clip["channels"].append(dict(sampler=sampler(np.column_stack((keys[:,1:3],keys[:,5:])).reshape(-1,1),"SCALAR"),target=dict(node=where["Lids"],path="weights")))
    if extra:
        clip["channels"].append(dict(sampler=sampler(keys[:,5:].reshape(-1,1),"SCALAR"),target=dict(node=model.node,path="weights")))
    turn = Rotation.from_euler("YX",np.column_stack((keys[:,3],-keys[:,4])),degrees=True)
    for bone in ("LeftEye","RightEye"):
        q = (Rotation.from_quat(d["nodes"][where[bone]]["rotation"])*turn).as_quat()
        clip["channels"].append(dict(sampler=sampler(q,"VEC4"),target=dict(node=where[bone],path="rotation")))
    d.setdefault("animations",[]).append(clip)


def seen(parts, about, reach, turn=0., pixel=.0002):
    """Which part each pixel of a square around `about` shows. `parts` is a list of (points in frame space, faces)."""
    c,s = np.cos(turn),np.sin(turn)
    points,faces,owner,n = [],[],[],0
    for i,(v,f) in enumerate(parts):
        points.append((v-about)@np.array([[c,0,s],[0,1,0],[-s,0,c]]))
        faces.append(f+n)
        owner.append(np.full(len(f),i))
        n += len(v)
    p,f,owner = np.concatenate(points),np.concatenate(faces),np.concatenate(owner)
    size = int(2*reach/pixel)
    xy = np.column_stack((p[:,0]+reach,reach-p[:,1]))/pixel-.5
    tri,_,_ = probe.rasterize(xy,-p[:,2],f,(size,size))
    return np.where(tri>=0,owner[tri.clip(0)],-1)


def build(model, view, align, rgb, marks, labels, shapes=None):
    """Change `model` in place. Returns (report, measured shapes)."""
    d = align["pupil_px"]
    points,delta = np.array(align["points"],float),np.array(align["delta"],float)
    def slip(p):
        return fp.shifts(p,points,delta,d,align["reach"])
    def move(p):
        """Picture pixel to where that feature sits on the model, in crop pixels."""
        p = np.asarray(p,float)
        q = p+slip(p)
        for _ in range(4):
            q = p+slip(q)
        return q
    box = np.array(align["box"],float)
    completed = None
    if not shapes:
        plain,measured = rgb,{k:measure(rgb,np.array(marks[mark],float)-box[:2],d) for k,mark,_ in SIDES}
        rgb,shapes,completed = whole(plain,measured,d)
    frame = Frame(view,align["box"])
    xyz = model.xyz.astype(float)
    q = frame.into(xyz)
    normal = model.read(model.attrs["NORMAL"],"VEC3").astype(float)
    normals = frame.into(normal)
    def both():
        return {k:eye(model,frame,q,normals,shapes[k],move,d,labels) for k,_,_ in SIDES}
    eyes = None
    for squeeze in (1.,.85,.7,.55,None):
        if squeeze and squeeze<1:
            rgb,shapes,completed = whole(plain,measured,d,squeeze)
        elif not squeeze:                        # there is no skin under that hair to put the rest of the eye in
            rgb,shapes,completed = plain,measured,None
        for s in shapes.values():
            check_shape(s,d)
        try:
            eyes = both()
        except ValueError:
            if not completed:
                raise
            continue
        if not completed or eyes[completed]["bare"]<.15 and eyes[completed]["radius"]<1.3*min(e["radius"] for e in eyes.values()):
            break
    require(not (eyes["R"]["chosen"]&eyes["L"]["chosen"]).any(),"The two eyes overlap")
    keep = ~(eyes["R"]["chosen"]|eyes["L"]["chosen"])
    joints,weights,settled = settle(model,q,[e["verts"].mean(0) for e in eyes.values()])
    require(joints.max()<250,"Too many bones")
    # Raised brows and a smile move skin and lids alike.
    try:
        lips = np.array(marks["lip region"],float)-box[:2]
        line = [p for p in points if abs(p[1]-lips[1])<.2*d and abs(p[0]-lips[0])<.3*d]
        corners = expressions.lip_corners(rgb,line[0] if line else lips,d)
        fields = expressions.push(frame,move,{k:np.array(v,float)-box[:2] for k,v in marks.items()},corners,d)
        faces_left = model.faces[keep]
        free = np.zeros(len(q),bool)
        for _,mark,_ in SIDES:                               # the skin around the brows, without the fringe over it
            c = frame.metres(move(np.array([marks[mark]],float)-box[:2]-[0,.3*d]))[0]
            a = np.linspace(0,2*np.pi,24,endpoint=False)
            ring = c+np.column_stack((np.cos(a)*.5,np.sin(a)*.34))*d/frame.scale
            skin,off = skin_around(model,q,ring,labels)
            free[model.faces[skin&(off<.006)]] = True
        low = frame.metres(move(np.array([marks["nose region"]],float)-box[:2]))[0]
        front = q[:,2]>np.median(q[free,2])-.05
        free |= front&(q[:,1]<low[1]+.35*d/frame.scale)&(np.abs(q[:,0]-low[0])<.9*d/frame.scale)
        body_shapes,face_report = expressions.shapes(q,faces_left,normals,fields,free)
        trouble_face = [k for k,v in face_report.items() if v["flipped"]>2]
        require(not trouble_face,"Skin would fold over: "+", ".join(trouble_face))
    except ValueError as exc:
        fields,body_shapes,face_report = {},[],str(exc)
    size = np.array(rgb.shape[1::-1],float)
    # Lids of both eyes are one mesh with two blend shapes.
    v,n,uv,f,js,ws,blink = [],[],[],[],[],[],{}
    total = 0
    for k,_,_ in SIDES:
        e = eyes[k]
        m = len(e["verts"])
        source = e["source"]
        nn = vertex_normals(e["verts"],e["faces"])
        ns = vertex_normals(e["shut"],e["faces"])
        # Towards its rim the new skin takes over the old one's shading, so no edge shows.
        k_ = len(e["edge_normals"])
        for ring,share in ((-1,1.),(-2,.6),(-3,.25)):
            rows = slice(m+ring*k_,m+(ring+1)*k_)
            for a in (nn,ns):
                a[rows] = unit(a[rows]*(1-share)+e["edge_normals"]*share)
        # The lids' edge has a thickness: it reaches down to the ball, so that no pale gap shows along the lashes.
        edge_in = [np.concatenate((a,e["ball"]+unit(a[:k_]-e["ball"])*(e["radius"]-.0003))) for a in (e["verts"],e["shut"])]
        turn = np.roll(np.arange(k_),-1)
        fold = np.concatenate((np.column_stack((np.arange(k_),turn,m+np.arange(k_))),np.column_stack((turn,m+turn,m+np.arange(k_)))))
        way = np.cross(edge_in[0][fold[:,1]]-edge_in[0][fold[:,0]],edge_in[0][fold[:,2]]-edge_in[0][fold[:,0]])
        if (way*(e["verts"][:k_].mean(0)-edge_in[0][fold].mean(1))).sum()<0:
            fold = fold[:,::-1]
        nn,ns,source = (np.concatenate((a,a[:k_])) for a in (nn,ns,source))
        at = frame.pixel(np.concatenate((e["verts"],e["verts"][:k_])))
        uv.append((at-slip(at)+.5)/size)
        blink[k] = (total,edge_in[1]-edge_in[0],ns-nn)
        v.append(edge_in[0]); n.append(nn); f.append(np.concatenate((e["faces"],fold))+total); js.append(joints[source]); ws.append(weights[source])
        total += m+k_
    v,n,uv,f,js,ws = (np.concatenate(a) for a in (v,n,uv,f,js,ws))
    world = frame.back(v)
    targets = []
    for k in ("L","R"):
        start,dp,dn = blink[k]
        p,nd_ = np.zeros_like(v),np.zeros_like(v)
        p[start:start+len(dp)],nd_[start:start+len(dp)] = dp,dn
        targets.append((f"blink_{k}",frame.back(p),frame.back(nd_)))
    if fields:
        base = vertex_normals(v,f)
        for name in expressions.NAMES:
            shift = fields[name](v)
            targets.append((name,frame.back(shift),frame.back(vertex_normals(v+shift,f)-base)))
        model.prim["targets"] = [dict(POSITION=model.append_array(frame.back(p).astype("<f4"),"VEC3",5126,34962),
                                      NORMAL=model.append_array(frame.back(n_).astype("<f4"),"VEC3",5126,34962)) for _,p,n_ in body_shapes]
        model.doc["meshes"][model.mesh].update(weights=[0.]*len(body_shapes),extras=dict(targetNames=[t[0] for t in body_shapes]))
    rough = .8
    model.prim["indices"] = model.append_array(model.faces[keep].ravel().astype("<u4"),"SCALAR",5125,34963)
    skin_material = add_material(model,"Lids",add_image(model,png(lids_picture(rgb,shapes.values()))),rough)
    add_mesh(model,"Lids",(world,unit(frame.back(n)),uv,f),skin_material,js,ws,targets)
    centres = {bone:frame.back(eyes[k]["ball"]) for k,_,bone in SIDES}
    index = add_eye_bones(model,dict(sorted(centres.items())))
    colours,trouble = {},{}
    for k,_,_ in SIDES:
        try:
            colours[k] = iris_colours(rgb,shapes[k])
        except ValueError as exc:
            trouble[k] = str(exc)
    require(colours,"Neither iris can be seen")
    def from_ball(e):
        """From places on the ball's skin to pixels of the picture, eyes at rest."""
        right = unit(np.cross([0,1.,0],e["forward"]))
        up = np.cross(e["forward"],right)
        def back(x,y,angle):
            r = np.hypot(x,y).clip(1e-9)[...,None]
            way = np.cos(angle)[...,None]*e["forward"]+np.sin(angle)[...,None]*(x[...,None]*right-y[...,None]*up)/r
            at = frame.pixel((e["ball"]+way*e["radius"]).reshape(-1,3))
            return at-slip(at)
        return back
    balls = {}
    for k,_,bone in SIDES:
        e = eyes[k]
        c = colours.get(k) or next(iter(colours.values()))
        p,pn,puv,pf = ball_mesh(e)
        balls[k] = (p+e["ball"],pf)
        material = add_material(model,bone+"ball",add_image(model,png(eye_picture(c,e["iris_angle"],1024,own_picture(rgb,shapes[k],labels["skin"]),shapes[k],from_ball(e)))),.4)
        j = np.zeros((len(p),4),int)
        j[:,0] = index[bone]
        w = np.zeros((len(p),4))
        w[:,0] = 1
        add_mesh(model,bone+"ball",(frame.back(p+e["ball"]),frame.back(pn),puv,pf),material,j,w)
    add_face_clip(model)
    # What a camera sees of each ball, open to closed, from the front and from 35 degrees to each side.
    report = dict(eyes={},partly_hidden_in_the_picture=completed,outer_corner_drawn_in=squeeze if completed else None)
    body = (q,model.faces[keep])
    for k,_,bone in SIDES:
        e = eyes[k]
        about = e["verts"][:UPPER].mean(0)
        around = body[1][(np.linalg.norm(q[body[1]].mean(1)-about,axis=1)<.09)]
        # From the front nothing but the lids may cover the ball: hair would hide a lid that does not close.
        grid = np.mgrid[0:400,0:400][::-1].reshape(2,-1).T
        opening = inside_polygon(about[:2]+((grid+.5)*.0002-.04)*[1,-1],e["verts"][-len(e["edge_normals"]):,:2]).reshape(400,400)
        shown = {}
        for b in (0,.25,.5,.75,1):
            lid = (e["verts"]+b*(e["shut"]-e["verts"]),e["faces"])
            shown[str(b)] = dict(opening=int(((seen([balls[k],lid],about,.04)==0)&opening).sum()),
                                 **{name:int((seen([balls[k],lid,(q,around)],about,.04,a)==0).sum()) for name,a in (("minus_35",-.61),("plus_35",.61))})
        ends = np.array([0,UPPER-1])
        report["eyes"][bone] = dict(radius_mm=1000*e["radius"],lid_gap_mm=1000*e["gap"],smallest_clearance_mm=1000*e["least"],
            corner_travel_mm=float(1000*np.linalg.norm((e["shut"]-e["verts"])[ends],axis=1).max()),fit_error_mm=1000*e["misfit"],
            lids_moved_from_skin_mm=1000*e["moved"],ball_pixels=shown,triangles_cut=int(e["chosen"].sum()),triangles_added=int(len(e["faces"])+2*len(e["edge_normals"])+len(balls[k][1])),rim_without_skin=e["bare"],ball_above_skin_mm=1000*e["stands_out"],
            iris_colours="measured" if k in colours else "taken from the other eye: "+trouble[k])
    report.update(blend_shapes=[t[0] for t in targets],expressions=face_report,bones=sorted(centres),triangles=int(keep.sum()+len(f)+sum(len(b[1]) for b in balls.values())),
                  triangles_before=int(len(keep)),points_given_to_the_head_bone=len(settled),visual_approval=False)
    return report,shapes


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("asset",type=Path)
    parser.add_argument("paint",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--shapes",type=Path)
    args = parser.parse_args()
    try:
        require(not args.output.exists(),"Use a new output folder")
        spec,rig,cam,marks,data = probe.load(args.asset)
        paint = json.loads((args.paint/"detail.json").read_bytes())
        blob = (args.paint/"face-preview.glb").read_bytes()
        model = refine.Model(blob)
        require(paint["original"]==hashlib.sha256(data).hexdigest() and paint["candidate"]==model.digest and "align" in paint,
                "The face paint does not belong to this asset")
        view = dict(cam["views"]["front"],projection=paint["inputs"]["camera_projection"],azimuth_deg=paint["inputs"].get("camera_azimuth",cam["views"]["front"]["azimuth_deg"]))
        with Image.open(args.paint/"face-only.png") as im:
            rgb = np.asarray(im.convert("RGB"))
        shapes = json.loads(args.shapes.read_text()) if args.shapes else None
        report,shapes = build(model,probe.rig_view(rig,view),paint["align"],rgb,marks,paint["labels"],shapes)
        out = model.encode()
        report.update(source=paint["candidate"],candidate=hashlib.sha256(out).hexdigest(),shapes="reviewed" if args.shapes else "measured",
                      code={n:hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest() for n in ("live_eyes.py","face_paint.py","face_probe.py","refine.py")})
        args.output.mkdir(mode=0o700)
        (args.output/"eyes-preview.glb").write_bytes(out)
        (args.output/"eyes.json").write_text(json.dumps(shapes,indent=2))
        (args.output/"report.json").write_text(json.dumps(report,indent=2))
        k = 6
        sheet = Image.fromarray(rgb).resize((rgb.shape[1]*k,rgb.shape[0]*k),Image.Resampling.BICUBIC)
        draw = ImageDraw.Draw(sheet)
        t = np.linspace(0,1,40)
        for s in shapes.values():
            for which in ("upper","lower"):
                draw.line([tuple((p+.5)*k) for p in edge(s,t,which)],fill=(0,255,0),width=2)
            x,y,r = s["iris"]
            draw.ellipse([(x-r+.5)*k,(y-r+.5)*k,(x+r+.5)*k,(y+r+.5)*k],outline=(255,0,255),width=2)
        sheet.save(args.output/"eyes.png")
        print(json.dumps(report["eyes"],indent=2))
    except (ValueError, KeyError, OSError, ImportError) as exc:
        parser.error(str(exc))
    print("Check",args.output/"eyes.png","first, then",args.output/"eyes-preview.glb")


if __name__=="__main__":
    main()
