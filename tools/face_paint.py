"""Opt-in: repaint the front of a head from its front picture, one source per surface. Works on a copy.

python3 tools/face_paint.py ASSET NEW_DIRECTORY [--labels MASK.png] [--size 4096]

The first detail pass blended the picture over a texture that was already broken where the brow meets the hair.
This pass asks the raw reconstruction what each surface is (its own colours line up with its own shape), asks the
picture the same, and paints hair only from hair and skin only from the face. Where the two disagree the colour is
filled from the same material instead of pasted from the wrong one. Texels are traced from the atlas back to the
camera, so an overlapping or hidden texel is refused or filled, never written by accident.

MASK.png is optional: a reviewed picture the size of the front reference, black 0 = automatic, red = hair,
green = skin, blue = eye, brow or lip. It outranks the automatic colours.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

if __package__:
    from . import refine, face_probe as probe
    from . import face_detail as detail, normal_rebuild
else:
    import refine
    import face_probe as probe
    import face_detail as detail
    import normal_rebuild

require = refine.require
SETTINGS = dict(scale=4,          # screen samples per picture pixel
                depth_slack=.0025,  # metres a texel may lie behind the nearest surface and still be seen
                eye_reach=(.80,.62),  # ellipse around each pupil, in pupil distances
                strength=1.0)


def ramp(x, lo, hi):
    t = np.clip((np.asarray(x,float)-lo)/(hi-lo),0,1)
    return t*t*(3-2*t)


def lab(rgb):
    a = np.asarray(Image.fromarray(rgb).convert("LAB")).astype(float)
    a[...,1:] = (a[...,1:]+128)%256-128
    return a


def patch(a, x, y, r):
    h,w = a.shape[:2]
    x,y,r = int(round(x)),int(round(y)),max(1,int(r))
    require(r<=x<w-r and r<=y<h-r,"Face too close to the picture's edge")
    return a[y-r:y+r+1,x-r:x+r+1].reshape(-1,a.shape[2])


ODD = np.array([.25,1,1])


def beside(xy, pupil, d):
    """Where an eye, its lashes and its brow can be."""
    return (((xy-pupil-[0,-.15*d])/[.75*d,.46*d])**2).sum(-1)<1


def foreign(label, rgb, info, marks, step=None):
    """A ribbon, clip or glasses: a piece of its own whose colour is neither skin nor hair. (mask, colours) or None."""
    from scipy import ndimage as nd
    d = info["pupil_px"]
    tone = lab(rgb)
    skin,hair = (np.array(info[k]) for k in ("skin","hair"))
    free = np.isin(label,(1,2)) if step is None else np.isin(label,(1,2))&~step
    apart = [np.linalg.norm((tone-c)*ODD,axis=2) for c in (skin,hair)]
    hue = [np.linalg.norm((tone-c)[:,:,1:],axis=2) for c in (skin,hair)]
    odd = free&(np.minimum(*apart)>13)
    xy = np.stack(np.indices(label.shape)[::-1],2)
    face = (np.array(marks["Right pupil"])+np.array(marks["Left pupil"]))/2
    # Eyes, lips and blush belong to the face, which is one piece; an accessory lies outside its oval or on the hair.
    part,n = nd.label(nd.binary_opening(odd,iterations=max(1,round(.015*d))))
    out,colours = np.zeros(label.shape,bool),[]
    for i in range(1,n+1):
        mine = part==i
        eyes = np.any([((((xy[mine]-np.array(marks[k])-[0,-.12*d])/[.5*d,.4*d])**2).sum(1)<1) for k in ("Right pupil","Left pupil")],axis=0).mean()
        if mine.sum()<.02*d*d or eyes>.55:
            continue
        ring = nd.binary_dilation(mine,iterations=max(2,round(.05*d)))&~mine
        oval = ((((xy[mine]-face-[0,.35*d])/[.95*d,1.1*d])**2).sum(1)<1).mean()
        # A shadow changes brightness, so on bare skin only another hue counts.
        if (label[ring]==3).mean()>.4 or oval<.2 and np.median(np.minimum(*hue)[mine])>13:
            out |= mine
            colours.append(np.median(tone[mine],axis=0))
    if not out.any():
        return None
    return nd.binary_dilation(out,iterations=max(1,round(.03*d)))&(label!=0),colours


def classify(rgb, valid, marks, offset=(0,0), reviewed=None, step=None):
    """Label pixels 0 = nothing, 1 = plain skin, 2 = eye, brow or lip, 3 = hair. `marks` are in pixels of `rgb`.

    `step` marks pixels where the surface jumps in depth. Hair cannot spread across such an edge.
    """
    from scipy import ndimage as nd
    tone = lab(rgb)
    right,left,nose,lips = [np.array(marks[k],float)+offset for k in detail.KEYS]
    d = left[0]-right[0]
    mid = (right+left)/2
    skin = np.median(np.concatenate([patch(tone,nose[0]+s*.45*d,nose[1]+.05*d,.06*d) for s in (-1,1)]),axis=0)
    crown = np.median(patch(tone,mid[0]-.2*d,mid[1]-1.2*d,.2*d),axis=0)
    weight = np.array([.5,1,1])
    apart = np.linalg.norm((skin-crown)*weight)
    require(reviewed is not None or apart>=18,
            "Hair and skin colours are too close to tell apart. Pass a reviewed --labels picture")
    def gap(c):
        return np.linalg.norm((tone-c)*weight,axis=2)
    dark = (gap(crown)<gap(skin))&valid
    yy,xx = np.indices(valid.shape)
    eyes = np.zeros(valid.shape,bool)
    for p in (right,left):
        eyes |= ((xx-p[0])/(.85*d))**2+((yy-p[1]+.22*d)/(.8*d))**2<1
    # Outside the eyes dark means hair. Around them it must also hang together with that hair once thin
    # bridges are cut: a brow or lash tapers where it touches a strand.
    r = max(1,round(d*(.035 if step is not None else .08)))
    disk = np.hypot(*np.mgrid[-r:r+1,-r:r+1])<=r
    core = nd.binary_opening(dark if step is None else dark&~step,disk)
    part,_ = nd.label(core)
    joined = np.unique(part[core&~eyes])
    inner = nd.binary_dilation(np.isin(part,joined[joined>0]),mask=dark)
    # What the opening cut off is a brow or lash if it lies where those belong, and the tip of a strand if not.
    home = np.zeros(valid.shape,bool)
    for p in (right,left):
        for dy,rx,ry in ((0,.5,.24),(-.33,.45,.17)):
            home |= ((xx-p[0])/(rx*d))**2+((yy-p[1]-dy*d)/(ry*d))**2<1
    part,n = nd.label(dark&~inner)
    if n:
        inner |= (nd.mean(home,part,np.arange(n+1))<.35)[part]&(part>0)
    if step is not None and np.linalg.norm(crown[1:])>5:
        # The reconstruction paints eyes and brows in a hue of their own, even where they touch the hair.
        hue = np.stack([nd.uniform_filter(tone[:,:,c],max(3,r)) for c in (1,2)],2)
        inner = dark&(np.linalg.norm(hue-crown[1:],axis=2)<4.5)
        # Its hair varies as well. Dark and higher than any brow is hair whatever the hue.
        inner |= dark&(yy<min(right[1],left[1])-.62*d)
    hair = np.where(eyes,inner,dark)
    part,_ = nd.label(hair)
    hair = (np.bincount(part.ravel())>=.03*d*d)[part]&hair
    if step is not None:
        # Specks of another shade in the middle of a strand.
        part,_ = nd.label(nd.binary_fill_holes(hair)&~hair&dark)
        hair |= (np.bincount(part.ravel())<.04*d*d)[part]&(part>0)
    lip = ((xx-lips[0])/(.48*d))**2+((yy-lips[1])/(.24*d))**2<1
    label = np.where(hair,3,np.where(dark|eyes|lip,2,1))
    if reviewed is not None:
        for value,channel in ((3,0),(1,1),(2,2)):
            others = reviewed[:,:,[c for c in range(3) if c!=channel]].max(2)
            label[(reviewed[:,:,channel]>127)&(others<128)] = value
    label[~valid] = 0
    return label,dict(skin=skin.tolist(),hair=crown.tolist(),apart=float(apart),pupil_px=float(d))


def subject(rgba):
    """The figure without its backdrop: the alpha channel, or a flat backdrop joined to the picture's border."""
    from scipy import ndimage as nd
    solid = rgba[:,:,3]>200
    if solid.mean()<.98:
        return solid
    edge = np.concatenate((rgba[0],rgba[-1],rgba[:,0],rgba[:,-1]))[:,:3].astype(float)
    flat = np.abs(rgba[:,:,:3]-np.median(edge,axis=0)).sum(2)<=45
    part,_ = nd.label(flat)
    rim = np.unique(np.concatenate((part[0],part[-1],part[:,0],part[:,-1])))
    # Backdrop seen through a gap in the hair is not joined to the border, so big flat pieces count as well.
    big = np.flatnonzero(np.bincount(part.ravel())>=60)
    return ~nd.binary_dilation(np.isin(part,np.union1d(rim,big)[np.union1d(rim,big)>0]))


def spread(rgb, keep, sigma, mirror=False):
    """Fill every pixel from the kept ones: exact where kept, blurred nearby, nearest beyond."""
    from scipy import ndimage as nd
    require(keep.sum()>50,"Too little usable skin or hair in the picture")
    near = nd.distance_transform_edt(~keep,return_distances=False,return_indices=True)
    full = rgb[tuple(near)].astype(float)
    if mirror:
        # Reflect at the edge of the kept area: strands run on instead of smearing.
        y,x = np.indices(keep.shape)
        yy,xx = 2*near[0]-y,2*near[1]-x
        ok = (yy>=0)&(xx>=0)&(yy<keep.shape[0])&(xx<keep.shape[1])
        ok[ok] = keep[yy[ok],xx[ok]]
        full[ok] = rgb[yy[ok],xx[ok]]
    soft = np.stack([nd.gaussian_filter(full[:,:,c],sigma) for c in range(3)],2)
    return np.where(keep[:,:,None],rgb,soft)


def sharp(rgb, ref, marks, d):
    """The painted features themselves: brows, eyes and lips, without the skin around them."""
    from scipy import ndimage as nd
    grey = np.asarray(Image.fromarray(rgb).convert("L")).astype(float)
    yy,xx = np.indices(grey.shape)
    near = np.zeros(grey.shape,bool)
    for k in ("Right pupil","Left pupil"):
        x,y = marks[k]
        near |= ((xx-x)/(.62*d))**2+((yy-y+.14*d)/(.45*d))**2<1
    x,y = marks["lip region"]
    near |= ((xx-x)/(.48*d))**2+((yy-y)/(.22*d))**2<1
    return near&(ref==2)&(np.abs(grey-nd.gaussian_filter(grey,.3*d))>6)


def shifts(points, marks, delta, distance, reach=.45):
    """Smooth registration: exact near each matched feature, their median elsewhere."""
    marks,delta = np.asarray(marks,float),np.asarray(delta,float)
    w = np.exp(-(np.linalg.norm(points[:,None]-(marks+delta)[None],axis=2)/(reach*distance))**2)
    far = .05
    return (w@delta+far*np.median(delta,axis=0))/(w.sum(1)+far)[:,None]


def on_surface(crop, ref, big, own, marks, s):
    """Match the picture's features to the shape itself: nose base, mouth line and the dark eye patches.

    The first detail pass measured where the old paint lay. That inherits any slip of the paint: on one character nose and
    mouth were painted 12 pixels below the modelled ones. Returns (picture point, offset) pairs in picture pixels.
    """
    from scipy import ndimage as nd
    right,left,nose,lips = [np.array(marks[k],float) for k in detail.KEYS]
    d = left[0]-right[0]
    mid = (right[0]+left[0])/2
    grey = np.asarray(Image.fromarray(crop).convert("L")).astype(float)
    pairs = {}
    # Midline: brightness in the picture, depth on the shape.
    half = max(2,round(.07*d))
    line = grey[:,int(mid)-half:int(mid)+half+1].mean(1)
    line -= nd.gaussian_filter1d(line,.12*d)
    def darkest(centre,reach):
        a,b = int(centre-reach*d),int(centre+reach*d)+1
        i = a+int(line[a:b].argmin())
        return i if a<i<b-1 and line[i]<-3 else None
    mouth = darkest(right[1]*.5+left[1]*.5+.97*d,.13)
    base = darkest(mouth-.27*d,.10) if mouth is not None else None
    z = np.where(big["hit"],big["depth"],np.nan)
    def profile(x):
        # The nose tip decides where the shape's own midline is.
        return np.nanmean(z[:,int((x-half)*s):int((x+half+1)*s)],axis=1)
    y0,y1 = int((nose[1]-.45*d)*s),int((nose[1]+.2*d)*s)
    x0,x1 = int((mid-.3*d)*s),int((mid+.3*d)*s)
    tip = z[y0:y1,x0:x1]
    if mouth is not None and base is not None and np.isfinite(tip).mean()>.9:
        near = tip<=np.nanquantile(tip,.03)
        tx = (nd.center_of_mass(near)[1]+x0+.5)/s-.5
        ty = int(nd.center_of_mass(near)[0]+y0)
        px = float(1/s)
        curve = profile(tx)
        bend = nd.gaussian_filter1d(curve,.02*d*s,order=2,mode="nearest")
        # Coming down the face the surface falls back under the nose, then again between the lips.
        a,b = int(ty+.03*d*s),int(ty+.30*d*s)
        under = a+int(bend[a:b].argmin())
        gap = mouth-base
        a,b = int(under+(gap-.10*d)*s),int(under+(gap+.12*d)*s)
        slit = a+int(bend[a:b].argmin())
        nostril = grey[int(base-.07*d):int(base+.05*d),int(mid-.22*d):int(mid+.22*d)+1]
        weight = np.clip(np.quantile(nostril,.25)-nostril,0,None).sum(0)
        nx = int(mid-.22*d)+float((weight*np.arange(len(weight))).sum()/weight.sum()) if weight.sum()>0 else mid
        pairs["nose base"] = ([nx,base],[tx-nx,(under+.5)*px-.5-base])
        # Across, the reconstruction's own faint lip line is steadier than the nose tip, which leans with the head.
        rgb = np.asarray(Image.fromarray(big["rgb"]).convert("L")).astype(float)
        lip = rgb[slit-round(.05*d*s):slit+round(.05*d*s)+1,int((tx-.55*d)*s):int((tx+.45*d)*s)].min(0)
        dark = np.clip(np.quantile(lip,.45)-lip,0,None)
        mx = (int((tx-.55*d)*s)+float((dark*np.arange(len(dark))).sum()/dark.sum())+.5)/s-.5 if dark.sum()>0 else tx
        if abs(mx-tx)>.15*d:
            mx = tx
        pairs["mouth line"] = ([nx,mouth],[mx-nx,(slit+.5)*px-.5-mouth])
        # Chin: where the shape drops back to the neck, and where the picture darkens under the jaw.
        a,b = int(slit+.3*d*s),int(slit+.85*d*s)
        fall = np.diff(curve[a:b])
        shade = np.diff(nd.gaussian_filter1d(grey[:,int(mid)-half:int(mid)+half+1].mean(1),.03*d))
        c,e = int(mouth+.4*d),int(mouth+.8*d)
        if len(fall) and np.nanmax(fall)>.004 and e<len(shade):
            jaw = a+int(np.nanargmax(fall))
            chin = c+int(shade[c:e].argmin())
            if abs((jaw+.5)*px-chin)<.3*d and c<chin<e-1:
                pairs["chin"] = ([nx,chin],[mx-nx,(jaw+.5)*px-.5-chin])
    # Eyes: the reconstruction darkens eyes and brows. Compare the ends of the two dark patches.
    def ends(dark,p,k):
        window = np.zeros(dark.shape,bool)
        a = (p+[-.5*d,-.52*d])*k
        b = (p+[.5*d,.42*d])*k
        window[int(max(a[1],0)):int(b[1]),int(max(a[0],0)):int(b[0])] = True
        part,n = nd.label(dark&window)
        if not n:
            return None
        ys,xs = np.nonzero(part==np.bincount(part.ravel())[1:].argmax()+1) if n==1 else np.nonzero(part>0)
        if len(ys)<.02*(d*k)**2:
            return None
        return np.array([np.quantile(xs,.04),np.quantile(xs,.96),np.quantile(ys,.04),np.quantile(ys,.96)])/k
    tone_r,tone_s = lab(crop)[:,:,0],lab(big["rgb"])[:,:,0]
    for name,p in (("Right pupil",right),("Left pupil",left)):
        picture = ends((ref==2)&(tone_r<np.median(tone_r[ref==1])-55),p,1)
        shape = ends((own==2)&(tone_s<np.median(tone_s[own==1])-55),p,s)
        if picture is None or shape is None:
            continue
        # The inner end is never under the fringe. Height: brow and lower lid count the same.
        inner = 1 if name.startswith("Right") else 0
        pairs[name] = (p.tolist(),[shape[inner]-picture[inner],((shape[2:]-picture[2:]).mean())])
    if "Right pupil" in pairs and "Left pupil" in pairs:
        # One height for both: tilting the eyes would change the expression.
        a,b = pairs["Right pupil"][1],pairs["Left pupil"][1]
        a[1] = b[1] = (a[1]+b[1])/2
        apart = b[0]-a[0]
        if .15*d<=abs(apart)<.3*d:
            # The two dark patches disagree about the spacing. Keep their middle and most of the picture's spacing.
            middle = (a[0]+b[0])/2
            a[0],b[0] = middle-np.sign(apart)*.07*d,middle+np.sign(apart)*.07*d
        # Closed or shallow modelled eyes are weak evidence. Never squeeze or stretch the face by more than a tenth
        # of the pupil distance for them: the spacing is part of who this is.
        if "nose base" in pairs:
            base_y = pairs["nose base"][1][1]
            a[1] = b[1] = float(np.clip(a[1],base_y-.1*d,base_y+.1*d))
        # Brows ride with their eyes.
        for name,p in (("Right pupil",right),("Left pupil",left)):
            pairs[name.replace("pupil","brow")] = ([p[0],p[1]-.33*d],list(pairs[name][1]))
    need = {"Right pupil","Left pupil","nose base","mouth line"}
    if not need<=set(pairs):
        return None
    pairs = {k:([float(c) for c in p],[float(c) for c in o]) for k,(p,o) in pairs.items()}
    ok = all(np.hypot(*o)<.3*d for _,o in pairs.values()) and abs(pairs["Right pupil"][1][0]-pairs["Left pupil"][1][0])<.15*d
    return pairs if ok else None


def owners(uv, faces, size):
    """Share of texels claimed by the inside of more than one triangle, and a map of them."""
    xy = uv*[size,size]-.5
    ids = np.zeros(len(uv))
    first,b,_ = probe.rasterize(xy,ids,faces,(size,size))
    # Same depth everywhere, so ask again with the triangles reversed: the last owner wins this time.
    last,c,_ = probe.rasterize(xy,ids,faces[::-1],(size,size))
    last = np.where(last>=0,len(faces)-1-last,-1)
    inside = (b.min(2)>.02)&(c.min(2)>.02)
    clash = (first!=last)&inside&(first>=0)
    return clash,float(clash.sum()/max(1,(first>=0).sum()))


def raw_colours(raw, size=1024):
    """Position and Lab colour of the raw model's own texels."""
    pixels,uv = refine.texture(raw)
    uv = uv.astype(float)
    tri,bary,_ = probe.rasterize(uv*size-.5,np.zeros(len(uv)),raw.faces,(size,size))
    hit = tri>=0
    b = bary[hit][:,:,None]
    idx = raw.faces[tri[hit]]
    rgb = probe.sample(pixels,(uv[idx]*b).sum(1))[:,:3]
    return (raw.xyz[idx].astype(float)*b).sum(1),lab(rgb[None].copy())[0]


def alone(doc, prim):
    """Index of the base colour image. It must have one job, or a repaint would also change something else."""
    mats = doc["materials"]
    def uses(value,path=()):
        if isinstance(value,dict):
            for k,v in value.items():
                if k.endswith("Texture") and isinstance(v,dict) and "index" in v:
                    yield (*path,k),doc["textures"][v["index"]]["source"]
                else:
                    yield from uses(v,(*path,k))
    mine = doc["textures"][mats[prim["material"]]["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]
    jobs = [(i,p) for i,m in enumerate(mats) for p,image in uses(m) if image==mine]
    require(len(jobs)==1,"The colour picture is shared with another material channel")
    return mine


def strands(model, landmarks, view):
    """Triangles well inside the hair or a ribbon in it, by the shape as well as the colour. None if that is unclear."""
    if __package__:
        from . import hair_regions
    else:
        import hair_regions
    try:
        found,_ = hair_regions.regions(model,(probe.camera(view)[0],landmarks["Right pupil"],landmarks["Left pupil"]))
    except (ValueError,KeyError):
        return None
    s = hair_regions.Surface(model)
    inside = found["hair"]|found["accessory"]
    edge = inside[s.a]!=inside[s.b]
    rim = np.zeros(len(inside),bool)
    rim[s.a[edge]] = rim[s.b[edge]] = True
    return inside&~rim


def paint(model, raw, view, raw_view, source, landmarks, *, strict=False, reviewed=None, size=4096, offset=(0,0,0)):
    from scipy import ndimage as nd
    from scipy.spatial import cKDTree
    image = alone(model.doc,model.prim)
    marks = np.array([landmarks[k] for k in detail.KEYS])
    require(marks.shape==(4,2) and marks.dtype.kind in "iu","Invalid anchors")
    d = float(marks[1,0]-marks[0,0])
    require(32<=d<=400 and abs(marks[0,1]-marks[1,1])<.12*d,"Need level front eyes")
    s = SETTINGS["scale"]
    box = probe.face_box(landmarks,1.75)
    require(min(box)>=0 and box[2]<=source.size[0] and box[3]<=source.size[1],"Face outside frame")
    rgba = np.asarray(source.convert("RGBA"))
    crop = rgba[box[1]:box[3],box[0]:box[2]]
    local = {k:np.array(landmarks[k])-box[:2] for k in detail.KEYS}
    if reviewed is not None:
        require(reviewed.shape[:2]==rgba.shape[:2],"--labels must be the size of the front picture")
        reviewed = reviewed[box[1]:box[3],box[0]:box[2],:3]
    # Three samples per picture pixel, so that thin gaps between brow and hair survive.
    big3 = np.asarray(Image.fromarray(crop[:,:,:3].copy()).resize((crop.shape[1]*3,crop.shape[0]*3),Image.Resampling.BICUBIC))
    solid = subject(rgba)[box[1]:box[3],box[0]:box[2]]
    ref,info = classify(big3,solid.repeat(3,0).repeat(3,1),{k:v*3+1 for k,v in local.items()},
                        reviewed=None if reviewed is None else reviewed.repeat(3,0).repeat(3,1))
    classify_big,info3 = ref,dict(info)
    ref = ref[1::3,1::3].copy()
    info["pupil_px"] = d

    colours = crop[:,:,:3].copy()

    # Where the features sit on the surface now, measured on the texture the export already has.
    old = probe.layers(model,view,box,1)
    grey = np.asarray(Image.fromarray(crop).convert("L"))
    try:
        painted,matches = detail.fit_offsets(grey,np.asarray(Image.fromarray(old["rgb"]).convert("L")),
                                           old["hit"]&(crop[:,:,3]>200),[tuple(map(int,local[k])) for k in detail.KEYS],d)
        middle = np.median(painted,axis=0)
    except ValueError as exc:
        # Old paint too broken to recognise. Fine as long as the shape itself shows where the features are.
        painted,matches,middle = None,[str(exc)]*4,np.zeros(2)

    # The raw reconstruction names its own surfaces: its colours follow its shape exactly.
    big = probe.layers(raw,raw_view,box,s)
    z = np.where(big["hit"],big["depth"],9.)
    px = 1/np.linalg.norm(np.asarray(view["projection"],float)[0,:3])/s
    step = nd.maximum_filter(z,3)-nd.minimum_filter(z,3)>6*px
    own,raw_info = classify(big["rgb"],big["hit"],{k:(v+.5)*s for k,v in local.items()},offset=middle*s,step=step)
    # Leave accessories as they are, and keep their colour out of the skin.
    spots = {k:v*3+1 for k,v in local.items()}
    odd = foreign(classify_big,big3,info3,spots)
    if odd:
        ref[odd[0][1::3,1::3]&(ref!=3)] = 0
    odd = foreign(own,big["rgb"],raw_info,{k:(v+.5)*s+middle*s for k,v in local.items()},step)
    anchors = on_surface(colours,ref,big,own,local,s)
    if anchors:
        points,delta = (np.array([a[i] for a in anchors.values()]) for i in (0,1))
        reach = .3
    else:
        # A head outline that agrees less (loose hair often does) needs features found on the shape itself.
        require(not strict,"The head outline differs from the picture and the shape does not show the features")
        require(painted is not None,"Neither the shape nor the old paint shows where the face is")
        points,delta,reach = np.array([local[k] for k in detail.KEYS],float),painted.astype(float),.45
    def moved(p):
        return np.asarray(p,float)+shifts(np.array([p],float)-shifts(np.array([p],float),points,delta,d,reach),points,delta,d,reach)[0]
    hairy = nd.gaussian_filter((own==3).astype(float),.7*s)/np.maximum(nd.gaussian_filter(big["hit"].astype(float),.7*s),1e-3)

    # Two complete pictures: one of the face, one of the hair. Edge pixels mix both, so they are dropped.
    core = np.hypot(*np.mgrid[-1:2,-1:2])<1.2
    face = np.isin(ref,(1,2))
    plain = nd.binary_erosion(ref==1,iterations=max(2,round(.07*d)))
    skin = spread(colours,plain,.16*d)
    face_keep = nd.binary_erosion(face,core)
    # Features stay sharp to their edge. Plain skin fades out sooner: along the hair the picture is in shadow.
    inside = nd.distance_transform_edt(face_keep)
    soft = np.where(nd.binary_dilation(sharp(colours,ref,local,d),iterations=2),ramp(inside,0,2),ramp(inside,.02*d,.22*d))[:,:,None]
    soft = np.maximum(nd.gaussian_filter(soft[:,:,0],1.),0)[:,:,None]*(inside>0)[:,:,None]
    face_image = colours*soft+skin*(1-soft)
    hair_keep = nd.binary_erosion(ref==3,core,iterations=2)&(np.linalg.norm((lab(colours.copy())-info["hair"])[:,:,1:],axis=2)<14)
    hair_image = spread(colours,hair_keep,.8,mirror=True)

    # Atlas texels of every triangle seen in the box, traced back to the camera.
    tex,uv = refine.texture(model)
    require(tex.shape[0]==tex.shape[1] and size in (2048,4096) and size>=tex.shape[0],"Unsupported texture size")
    uv = uv.astype(float)
    require(uv.min()>=-1e-6 and uv.max()<=1+1e-6,"Repeating texture coordinates")
    clash,share = owners(uv,model.faces,2048)
    p,toward = probe.camera(view)
    xyz = model.xyz.astype(float)
    normal = model.read(model.attrs["NORMAL"],"VEC3").astype(float)
    seen = probe.layers(model,view,box,s)
    screen = (xyz@p[:2,:3].T+p[:2,3])-box[:2]
    front = np.unique(seen["triangle"][seen["hit"]])
    pupils = np.array([moved(m) for m in marks[:2]-box[:2]])
    ew,eh = np.array(SETTINGS["eye_reach"])*d
    middle_of = screen[model.faces].mean(1)
    near = np.min([((middle_of-q-[0,-.12*d])/[ew*1.1,eh*1.1])**2@[1,1] for q in pupils],axis=0)<1
    dep = -(xyz@toward)
    face_depth = np.median(seen["depth"][seen["hit"]&(own!=3)])
    h0,w0 = np.array(seen["hit"].shape)/s
    near &= np.abs(dep[model.faces].mean(1)-face_depth)<.05
    # Everything on the front half of the head, seen or not.
    head = (middle_of>0).all(1)&(middle_of<[w0,h0]).all(1)&(np.abs(dep[model.faces].mean(1)-face_depth-.05)<.09)
    chosen = np.union1d(front,np.flatnonzero(near|head))
    tri,bary,_ = probe.rasterize(uv*size-.5,np.zeros(len(uv)),model.faces[chosen],(size,size))
    ty,tx = np.nonzero(tri>=0)
    idx = model.faces[chosen][tri[ty,tx]]
    b = bary[ty,tx][:,:,None]
    pos = (xyz[idx]*b).sum(1)
    at = (screen[idx]*b).sum(1)
    n = (normal[idx]*b).sum(1)
    facing = n@toward/np.linalg.norm(n,axis=1).clip(1e-9)
    h,w = seen["hit"].shape
    q = np.rint(at*s-.5).astype(int)
    inside = (q>=1).all(1)&(q[:,0]<w-1)&(q[:,1]<h-1)
    q = q.clip(0,[w-1,h-1])
    nearest = nd.maximum_filter(np.where(seen["hit"],seen["depth"],-np.inf),3)
    visible = inside&(-(pos@toward)<nearest[q[:,1],q[:,0]]+SETTINGS["depth_slack"])&(facing>.02)

    def pick(image,xy,order=1):
        c = [xy[:,1],xy[:,0]]
        if image.ndim==2:
            return nd.map_coordinates(image.astype(float),c,order=order,mode="nearest")
        return np.column_stack([nd.map_coordinates(image[:,:,k].astype(float),c,order=order,mode="nearest") for k in range(3)])
    src = at-.5-shifts(at,points,delta,d,reach)
    mix = ramp(pick(hairy,at*s-.5),.3,.7)
    scale = np.array([.5,1,1])
    raw_pos,raw_tone = raw_colours(raw)
    away,link = cKDTree(raw_pos).query(pos+offset,k=24,distance_upper_bound=.006,workers=-1)
    known = np.isfinite(away[:,0])
    t3 = raw_tone[np.where(known,link[:,0],0)]
    # Eyes are dark as well. Their hue tells them apart, but only averaged over a few texels.
    near_ = np.isfinite(away)
    hue3 = (raw_tone[np.where(near_,link,0)][:,:,1:]*near_[:,:,None]).sum(1)/np.maximum(near_.sum(1),1)[:,None]
    about = np.column_stack(((raw_tone[np.where(near_,link,0)][:,:,0]*near_).sum(1)/np.maximum(near_.sum(1),1),hue3))
    k_skin,k_hair = np.array(raw_info["skin"]),np.array(raw_info["hair"])
    hair3 = np.linalg.norm((t3-k_hair)*scale,axis=1)<np.linalg.norm((t3-k_skin)*scale,axis=1)
    if np.linalg.norm(k_hair[1:])>5:
        around = np.any([beside(at,a,d) for a in pupils],axis=0)
        hair3 &= np.linalg.norm(hue3-k_hair[1:],axis=1)<np.where(around,3.5,9)
    # Right beside a depth jump one screen pixel covers both surfaces. The raw model's own texel decides there.
    rim = pick(nd.binary_dilation(step,iterations=round(1.5*s)).astype(float),at*s-.5)>.5
    mix = np.where(rim&known&~hair3,0,mix)
    if np.linalg.norm(k_hair[1:])>5:
        mix = np.where(rim&known&hair3&~around,1,mix)
    face_colour,hair_colour = pick(face_image,src),pick(hair_image,src)
    colour = face_colour*(1-mix[:,None])+hair_colour*mix[:,None]
    base = np.asarray(Image.fromarray(tex).resize((size,size),Image.Resampling.BICUBIC)) if size!=len(tex) else tex.copy()
    before = base[ty,tx,:3].astype(float)

    # Match the export's own skin and hair brightness, so the soft outer edge does not show.
    bias = {}
    for name,pickme in (("skin",(mix<.02)&(pick(ref==1,src)>.95)),("hair",(mix>.98)&(pick(ref==3,src)>.95))):
        ok = visible&(facing>.6)&pickme
        bias[name] = np.clip(np.median(before[ok]-colour[ok],axis=0),-12,12) if ok.sum()>500 else np.zeros(3)
    colour += bias["skin"]*(1-mix[:,None])+bias["hair"]*mix[:,None]

    # Strength: full on the face, fading at the edge of the box and on surfaces that turn away.
    e = np.min([np.linalg.norm((at-a-[0,-.12*d])/[ew,eh],axis=1) for a in pupils],axis=0)
    eye = 1-ramp(e,.85,1.1)
    if anchors and "chin" in anchors:
        # Down to the jaw, but not on the neck behind it.
        chin_x,chin_y = moved(anchors["chin"][0])
        cx,cy = round((chin_x+.5)*s),int((chin_y-.06*d)*s)
        behind = -(pos@toward)-seen["depth"][cy,cx]
        lower = np.maximum(ramp(at[:,1]-chin_y,.0,.12*d),ramp(behind,.022,.04)*ramp(at[:,1]-chin_y,-.5*d,-.3*d))
    else:
        lower = ramp(at[:,1]-moved(marks[3]-box[:2])[1],.28*d,.55*d)
    edge = np.minimum.reduce([1-lower*(mix<.5),ramp(at[:,0],0,.35*d),ramp(at[:,1],0,.35*d),
                              1-ramp(at[:,0],w/s-.35*d,w/s),1-ramp(at[:,1],h/s-.8*d,h/s-.3*d)])
    turn = ramp(facing,.15,.4)*(1-eye)+ramp(facing,.04,.18)*eye
    # The old colour is wrong where it belongs to the other material. Judged on screen and widened a little,
    # because the rim of a wrong patch is a mixture that matches neither.
    tone = lab(seen["rgb"])
    scale = np.array([.5,1,1])
    to_skin,to_hair = [np.linalg.norm((tone-info[k])*scale,axis=2)/info["apart"] for k in ("skin","hair")]
    yy,xx = np.indices(tone.shape[:2])/s
    c = moved(marks[3]-box[:2])
    lips = ((xx-c[0])/(.5*d))**2+((yy-c[1])/(.26*d))**2<1
    wrong = np.where(hairy>.5,ramp(to_hair-to_skin,-.5,-.2),ramp(to_skin-to_hair,-.3,.05)*~lips)
    wrong[~seen["hit"]] = 0
    wrong = nd.gaussian_filter(nd.maximum_filter(wrong,round(.06*d*s)|1),.02*d*s)
    wrong = pick(wrong,at*s-.5)
    # Hair keeps its own paint wherever that already is hair. The oval of the face is repainted whole, so that no
    # patch border of the old paint remains; ears and neck only where they are wrong.
    c = moved((marks[0]+marks[1])/2-box[:2])*.55+moved(marks[3]-box[:2])*.45
    oval = 1-ramp(np.linalg.norm((at-c)/[1.02*d,1.45*d],axis=1),.88,1.06)
    turn = np.maximum(turn*(1-mix)*oval,wrong*ramp(facing,.02,.1))
    strength = SETTINGS["strength"]*edge*turn*visible
    # Undersides, creases and the skin behind the fringe are not seen from the front. The raw model still says what
    # they are. Where the old paint disagrees, take the colour of the nearest surface of the same kind.
    now = lab(np.clip(before,0,255).astype(np.uint8)[None])[0]
    n_skin,n_hair = [np.linalg.norm((now-info[k])*scale,axis=1)/info["apart"] for k in ("skin","hair")]
    off = np.where(hair3,ramp(n_hair-n_skin,-.5,-.2),ramp(n_skin-n_hair,-.3,.05))
    lipzone = np.linalg.norm((at-moved(marks[3]-box[:2]))/[.6*d,.3*d],axis=1)<1
    # Beside the eyes a hidden wall is hair only if the raw model says so and the nearest seen surface agrees.
    if np.linalg.norm(k_hair[1:])>5:
        spot = np.flatnonzero(around&~visible&hair3)
        if len(spot):
            sight = np.flatnonzero(visible)
            hair3[spot] = mix[sight[cKDTree(pos[sight]).query(pos[spot],workers=-1)[1]]]>.5
    hidden = known&(strength<.5)&(edge>0)&~(lipzone&~hair3)
    sound = np.where(strength>.5,True,off<.1)&known
    patched = 0
    for kind in (True,False):
        want = np.flatnonzero(hidden&(hair3==kind)&((off>.1)|(eye>.3)&~visible))
        have = np.flatnonzero(sound&(np.where(visible,mix>.5,hair3)==kind)&((eye<.05)|kind)&~hidden&((n_skin<.45)|kind))
        if len(want) and len(have)>100:
            have = have[::max(1,len(have)//300000)]
            gap,near_ = cKDTree(pos[have]).query(pos[want],k=6,distance_upper_bound=.03,workers=-1)
            ok = np.isfinite(gap[:,0])
            weight = np.where(np.isfinite(gap),1/np.maximum(gap,5e-4),0)[ok]
            final = colour*strength[:,None]+before*(1-strength[:,None])
            rows = want[ok]
            values = (final[have][np.minimum(near_[ok],len(have)-1)]*weight[:,:,None]).sum(1)/weight.sum(1)[:,None]
            colour[rows] = values
            strength[rows] = np.maximum(off[rows],eye[rows]*~visible[rows])*edge[rows]
            patched += len(rows)
    # What hangs together with the hair and has its colour already is not touched: loose strands before the cheek and
    # their backs look like skin gaps from the front.
    locked = strands(model,landmarks,view)
    kept_hair = 0
    if locked is not None:
        mine = locked[chosen][tri[ty,tx]]&(n_hair<n_skin)&(mix<.5)
        kept_hair = int((mine&(strength>.002)).sum())
        strength[mine] = 0
    if odd:
        ties = [np.min([np.linalg.norm((about-c)*ODD,axis=1) for c in cs],axis=0) for cs in (odd[1],[k_skin],[k_hair])]
        near_it = pick(nd.binary_dilation(odd[0],iterations=round(.1*d*s)).astype(float),at*s-.5)>.5
        mine = near_it&known&(ties[0]<np.minimum(ties[1],ties[2]))
        strength[mine|(visible&(pick(odd[0].astype(float),at*s-.5)>.5))] = 0
    bad = nd.binary_dilation(clash,iterations=1)
    strength[bad[(ty*2048//size),(tx*2048//size)]] = 0
    use = strength>.002
    require(.002<use.mean()*len(use)/size**2<.25,"Implausible face area")
    atlas = base.copy()
    a = strength[use][:,None]
    atlas[ty[use],tx[use],:3] = np.rint(np.clip(colour[use]*a+before[use]*(1-a),0,255))
    # Carry painted edges into the empty gutter, so smaller mip levels do not pull in old colour.
    owned = probe.rasterize(uv*size-.5,np.zeros(len(uv)),model.faces,(size,size))[0]>=0
    painted = np.zeros(owned.shape,bool)
    painted[ty[use],tx[use]] = True
    dist,where = nd.distance_transform_edt(~owned,return_indices=True)
    gutter = ~owned&(dist<=6)
    gy,gx = np.nonzero(gutter)
    sy,sx = where[0][gutter],where[1][gutter]
    ok = painted[sy,sx]
    atlas[gy[ok],gx[ok],:3] = atlas[sy[ok],sx[ok],:3]

    buf = io.BytesIO()
    Image.fromarray(atlas).save(buf,format="PNG",compress_level=2)
    doc = model.doc
    model.bin = model.bin+bytes(-len(model.bin)%4)
    doc["images"][image] = dict(mimeType="image/png",bufferView=len(doc["bufferViews"]))
    doc["bufferViews"].append(dict(buffer=0,byteOffset=len(model.bin),byteLength=buf.tell()))
    model.bin.extend(buf.getvalue())
    review = dict(reference=np.where(ref[:,:,None]==0,40,np.array([[0,0,0],[90,200,90],[90,90,230],[220,70,70]])[ref]),
                  surface=np.array([[40,40,40],[90,200,90],[90,90,230],[220,70,70]])[own][::s,::s],
                  # The face alone, with the skin continued behind the hair. tools/live_eyes.py paints lids from it.
                  face=face_image+bias["skin"])
    placed = {k:dict(picture=(np.array(a)+box[:2]).tolist(),offset_px=o) for k,(a,o) in (anchors or {}).items()}
    zones = [((c+box[:2]+[0,.02*d]),np.array([.75,.5])*d) for c in pupils]
    align = dict(box=[int(v) for v in box],points=points.tolist(),delta=delta.tolist(),pupil_px=d,reach=reach)
    return dict(eyes=zones,align=align,placed_on="shape" if anchors else "old paint",accessory_left_alone=bool(odd),anchors=placed,
                old_paint=dict(zip(detail.KEYS,matches)),labels=info,texels=int(use.sum()),hair_left_alone=kept_hair,filled_hidden=patched,
                gutter=int(ok.sum()),size=[size,size],bias={k:v.tolist() for k,v in bias.items()},
                shared_texels=dict(share=share,skipped=int((clash).sum()))),review


def place(raw, static, height):
    """Put the raw reconstruction where the cleaned export has it, and prove it by its own vertices."""
    from scipy.spatial import cKDTree
    x,t = raw.xyz.astype(float),static.xyz.astype(float)
    s = np.ptp(t[:,1])/np.ptp(x[:,1])
    middle = (x.max(0)+x.min(0))/2
    moved = (x-[middle[0],x[:,1].min(),middle[2]])*s+[(t[:,0].max()+t[:,0].min())/2,t[:,1].min(),(t[:,2].max()+t[:,2].min())/2]
    gap = cKDTree(moved).query(t[::7])[0]
    require(np.quantile(gap,.95)<.0005*height,"The raw model does not match the export")
    raw.xyz = moved.astype(np.float32)
    return float(np.quantile(gap,.95))


def checked_view(folder, spec, cam, static):
    """The front camera, refitted over a wider range when its only flag is the edge of the first search."""
    if __package__:
        from . import calibrate_views as cal
    else:
        import calibrate_views as cal
    view = cam["views"]["front"]
    ref = folder/"reference"/Path(spec["views"]["front"]).name
    now = hashlib.sha256(ref.read_bytes()).hexdigest()
    require(view["sha256"]==now==(spec.get("view_sha256") or {"front":now})["front"],"Stale front picture")
    if view.get("equivalent_fov_deg"):
        # A long lens and none at all hardly differ on a face. Take none if the outline agrees as well.
        mask,size = cal.foreground(ref.read_bytes())
        trial,_ = cal.fit(static.xyz.astype(float),static.faces,mask,"front",size,wide=True,flat=True)
        require(trial["fitted_iou"]>view["fitted_iou"]-.01 and abs(trial["azimuth_deg"]-view["azimuth_deg"])<=3,"The picture has a strong perspective. Review the camera")
        view = dict(view,**trial)
    elif view["flags"]==["search boundary reached"] and abs(view["azimuth_deg"])==6:
        mask,size = cal.foreground(ref.read_bytes())
        trial,_ = cal.fit(static.xyz.astype(float),static.faces,mask,"front",size,wide=True)
        require(np.allclose(trial["projection"],view["projection"],atol=1e-6,rtol=0),
                "Wider search changed camera. Review manually")
        view = dict(view,**trial)
    require(not view["flags"] and abs(view["azimuth_deg"])<=9 and view["upper_23pct_iou"]>=.8,"Camera needs review")
    return view,ref


def run(folder, dest, labels=None, size=4096, relight=True):
    require(not dest.exists(),"Use a new output folder")
    spec,rig,cam,marks,data = probe.load(folder)
    require(rig["verdict"] in ("pass","pass with notes") and not rig["fails"],"Fix the rig first")
    aid = spec["id"]
    static_bytes = (folder/"exports"/(aid+".glb")).read_bytes()
    raw_bytes = (folder/"raw"/(aid+"_raw.glb")).read_bytes()
    static,raw,model = refine.Model(static_bytes),refine.Model(raw_bytes),refine.Model(data)
    require(static.digest==rig["source_sha256"] and raw.digest==spec.get("raw_sha256",raw.digest),"Stale inputs")
    view,ref = checked_view(folder,spec,cam,static)
    gap = place(raw,static,float(np.ptp(static.xyz[:,1])))
    reviewed = None
    if labels:
        with Image.open(labels) as im:
            reviewed = np.asarray(im.convert("RGB"))
    dx,dy,dz = rig["blender"]["moved_m"]
    offset = -np.array([dx,dz,-dy])
    with Image.open(ref) as source:
        require(list(source.size)==view["pixels"],"Wrong reference size")
        report,review = paint(model,raw,probe.rig_view(rig,view),view,source,marks,strict=view["upper_23pct_iou"]<.9,reviewed=reviewed,size=size,offset=offset)
        zones = report.pop("eyes")
        if relight and "TANGENT" in raw.attrs:
            p,_ = probe.camera(probe.rig_view(rig,view))
            def calm(pos):
                at = pos@p[:2,:3].T+p[:2,3]
                e = np.min([np.linalg.norm((at-c)/r,axis=1) for c,r in zones],axis=0)
                return 1-ramp(e,.75,1.1)
            report["normals"] = normal_rebuild.rebuild(model,raw,offset,calm=calm)
    out = model.encode()
    candidate = refine.Model(out)
    require(np.array_equal(candidate.xyz,model.xyz) and np.array_equal(candidate.faces,model.faces),"Mesh changed")
    def sha(b):
        return hashlib.sha256(b).hexdigest()
    here = Path(__file__).parent
    # Before Alpha 4 no input hashes were recorded. The shape was still compared above, and the camera on its silhouette.
    if "raw_sha256" not in spec or "view_sha256" not in spec:
        report["unrecorded_inputs"] = True
    report.update(method="surface labels",original=model.digest,candidate=candidate.digest,visual_approval=False,raw_gap_m=gap,
                  settings=SETTINGS,inputs=dict(raw=raw.digest,static=static.digest,front=view["sha256"],
                      camera=sha((folder/"review/camera.json").read_bytes()),marks=sha((folder/"review/marks.json").read_bytes()),
                      labels=sha(Path(labels).read_bytes()) if labels else None,camera_projection=view["projection"],camera_azimuth=view["azimuth_deg"]),
                  code={n:sha((here/n).read_bytes()) for n in ("face_paint.py","face_detail.py","face_probe.py","normal_rebuild.py","refine.py")},
                  evidence="The front picture is the paint source, so a closer front match is expected and proves nothing about likeness.")
    dest.mkdir(mode=0o700)
    (dest/"face-preview.glb").write_bytes(out)
    for name,a in review.items():
        Image.fromarray(np.clip(a,0,255).astype(np.uint8)).save(dest/("face-only.png" if name=="face" else f"labels-{name}.png"))
    (dest/"detail.json").write_text(json.dumps(report,indent=2))
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("asset",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--labels",type=Path)
    parser.add_argument("--keep-normals",action="store_true",help="Leave the normal map as it is")
    parser.add_argument("--size",type=int,choices=(2048,4096),default=4096)
    args = parser.parse_args()
    try:
        run(args.asset,args.output,args.labels,args.size,not args.keep_normals)
    except (ValueError, KeyError, OSError, ImportError) as exc:
        parser.error(str(exc))
    print("Inspect", args.output/"face-preview.glb", "before using it in a game.")
