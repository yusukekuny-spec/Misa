"""Offline tools for Misa exports. All paths relative to the Misa installation."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


class Model:
    """Read the single-primitive GLB layout produced by the Misa Blender jobs.

    `part` names one mesh of a preview that has several (hair, lids, eyeballs) and may carry blend shapes."""
    def __init__(self, blob, part=None):
        self.digest = hashlib.sha256(blob).hexdigest()
        magic, version, length, n, kind = struct.unpack_from("<4sIII4s",blob)
        require((magic,version,length,kind)==(b"glTF",2,len(blob),b"JSON"),"Invalid GLB")
        self.doc = d = json.loads(blob[20:20+n])
        self.bin = bytearray(blob[28+n:])
        require(struct.unpack_from("<I4s",blob,20+n)==(len(self.bin),b"BIN\0")
                and len(d["buffers"])==1 and "uri" not in d["buffers"][0]
                and not any("uri" in i for i in d.get("images",[])), "Use embedded data")
        where = [i for i,node in enumerate(d["nodes"]) if "mesh" in node and (part is None or node.get("name")==part)]
        require(len(where)==1 and (part is not None or len(d["meshes"])==1),"Expected one mesh" if part is None else f"No single mesh called {part}")
        self.node, = where
        self.mesh = d["nodes"][self.node]["mesh"]
        self.prim, = d["meshes"][self.mesh]["primitives"]
        require(self.prim.get("mode",4)==4 and (part is not None or "targets" not in self.prim)
                and not d.get("extensionsRequired"), "Expected standard triangles without morphs")
        self.attrs = self.prim["attributes"]
        self.xyz = self.read(self.attrs["POSITION"],"VEC3", (5126,))
        self.faces = self.read(self.prim["indices"],"SCALAR",(5121,5123,5125)).reshape(-1,3)
        require(self.faces.max()<len(self.xyz),"Bad triangle index")

    def read(self, index, kind, types=(5126,)):
        a = self.doc["accessors"][index]
        v = self.doc["bufferViews"][a["bufferView"]]
        require(a["type"]==kind and a["componentType"] in types and "sparse" not in a
                and not a.get("normalized") and v.get("buffer",0)==0,"Unsupported accessor")
        dtype = np.dtype({5126:"<f4",5125:"<u4",5123:"<u2",5121:"u1"}[a["componentType"]])
        count = a["count"]
        cols = {"SCALAR":1,"VEC2":2,"VEC3":3,"VEC4":4,"MAT4":16}[kind]
        offset = a.get("byteOffset",0)
        start = v.get("byteOffset",0)
        stride = cols*dtype.itemsize
        require(count>0 and min(start,offset)>=0 and v.get("byteStride",stride)==stride
                and offset+stride*count<=v["byteLength"]<=len(self.bin)-start,"Invalid packed array")
        data = np.frombuffer(self.bin,dtype,count*cols,start+offset).reshape(count,cols)
        require(np.isfinite(data).all(),"Nonfinite values")
        return data

    def append_array(self, data, kind, component, target=None):
        array = np.ascontiguousarray(data)
        self.bin = self.bin + bytes(-len(self.bin)%4)
        views = self.doc["bufferViews"]
        view = dict(buffer=0,byteOffset=len(self.bin),byteLength=array.nbytes)
        if target:
            view["target"] = target
        views.append(view)
        self.bin.extend(array.tobytes())
        acc = dict(bufferView=len(views)-1,componentType=component,type=kind,count=len(array))
        if kind in ("VEC3","SCALAR"):
            acc.update(min=array.reshape(len(array),-1).min(0).tolist(),
                       max=array.reshape(len(array),-1).max(0).tolist())
        self.doc["accessors"].append(acc)
        return len(self.doc["accessors"])-1

    def encode(self):
        data = bytes(self.bin)
        self.doc["buffers"][0]["byteLength"] = len(data)
        data += bytes(-len(data)%4)
        meta = json.dumps(self.doc,allow_nan=False,separators=(",",":")).encode()
        meta += b" "*(-len(meta)%4)
        return (struct.pack("<4sIII4s",b"glTF",2,28+len(meta)+len(data),len(meta),b"JSON")
                +meta+struct.pack("<I4s",len(data),b"BIN\0")+data)


def frames(model):
    """Evaluate authored LINEAR and STEP keys using glTF column-vector conventions."""
    from scipy.spatial.transform import Rotation, Slerp
    d = model.doc
    skin, = d["skins"]
    joints = skin["joints"]
    inv = model.read(skin["inverseBindMatrices"],"MAT4").reshape(-1,4,4).transpose(0,2,1)
    nodes = d["nodes"]
    require(len(inv)==len(joints) and d["nodes"][model.node]["skin"]==0 and
            all("matrix" not in node for node in nodes),"Unsupported rig")
    parents = {}
    for i,node in enumerate(nodes):
        for child in node.get("children",[]):
            require(child not in parents,"Shared transform")
            parents[child] = i
    for clip in d["animations"]:
        tracks = {}
        for c in clip["channels"]:
            s = clip["samplers"][c["sampler"]]
            target = c["target"]
            path = target["path"]
            if path=="weights":  # blend shapes move no bone
                continue
            require(path in ("rotation","translation","scale") and
                    s.get("interpolation","LINEAR") in ("LINEAR","STEP"),"Unsupported animation")
            t = model.read(s["input"],"SCALAR").ravel()
            y = model.read(s["output"],"VEC4" if path=="rotation" else "VEC3")
            require(len(t)==len(y) and (np.diff(t)>0).all(),"Bad sample times")
            tracks[target["node"],path] = t,y,s.get("interpolation","LINEAR")
        times = np.unique(np.concatenate([t for t,_,_ in tracks.values()]))
        def values(i,key,default):
            if (i,key) not in tracks:
                return np.tile(nodes[i].get(key,default),(len(times),1))
            t,y,method = tracks[i,key]
            if method=="STEP":
                return y[np.maximum(0,np.searchsorted(t,times,side="right")-1)]
            if len(t)==1:
                return np.tile(y,(len(times),1))
            if key=="rotation":
                return Slerp(t,Rotation.from_quat(y))(times.clip(t[0],t[-1])).as_quat()
            return np.stack([np.interp(times,t,col) for col in y.T],axis=1)
        cache = {}
        def world(i):
            if i not in cache:
                m = np.tile(np.eye(4),(len(times),1,1))
                m[:,:3,:3] = Rotation.from_quat(values(i,"rotation",[0,0,0,1])).as_matrix()
                m[:,:3,:3] *= values(i,"scale",[1,1,1])[:,None,:]
                m[:,:3,3] = values(i,"translation",[0,0,0])
                cache[i] = world(parents[i])@m if i in parents else m
            return cache[i]
        yield clip["name"],times,(np.stack([world(i) for i in joints],axis=1)@inv)[:,:,:3]


def lengths(p,e):
    return np.linalg.norm(p[e[:,0]]-p[e[:,1]],axis=1)


def rig(model, repair=False):
    xyz = model.xyz.astype(float)
    require("JOINTS_1" not in model.attrs,"Only four influences supported")
    j = model.read(model.attrs["JOINTS_0"],"VEC4",(5121,5123))
    w = model.read(model.attrs["WEIGHTS_0"],"VEC4")
    bones = model.doc["skins"][0]["joints"]
    require(len(j)==len(w)==len(xyz) and j.max()<len(bones) and (w>=0).all()
            and np.allclose(w.sum(1),1,atol=1e-5),"Invalid skin")
    e = np.unique(np.sort(np.vstack([model.faces[:,[i,(i+1)%3]] for i in range(3)])),axis=0)
    rest = lengths(xyz,e)
    valid = rest>1e-8
    e,rest = e[valid],rest[valid]
    # Count welded edges once for the reference length, including across UV splits.
    _, welded = np.unique(xyz,axis=0,return_inverse=True)
    _, first = np.unique(np.sort(welded.ravel()[e],axis=1),axis=0,return_index=True)
    floor = float(np.median(rest[first]))
    rest = np.maximum(rest,floor)
    poses = list(frames(model))
    require(poses and len(set(n for n,_,_ in poses))==len(poses),"Missing or duplicate clips")
    def scan(ids,edges,base):
        out = {}
        p = np.column_stack((xyz[ids],np.ones(len(ids))))
        for name,times,mat in poses:
            worst = -1
            count = 0
            for t,m in zip(times,mat):
                moved = np.einsum("vkij,vk,vj->vi",m[j[ids]],w[ids],p)
                ratios = lengths(moved,edges)/base
                require(np.isfinite(ratios).all(),"Invalid deformation")
                count += int((ratios>2).sum())
                k = ratios.argmax()
                if ratios[k]>worst:
                    worst = float(ratios[k])
                    out[name] = dict(peak=worst,seconds=float(t),vertices=ids[edges[k]].tolist())
            out[name]["over_two"] = count
        return out
    before = scan(np.arange(len(xyz)),e,rest)
    report = dict(before=before,changed=False,edge_floor=floor)
    peak = max(before.values(),key=lambda r:r["peak"])
    if not repair or peak["peak"]<2:
        return report
    a,b = peak["vertices"]
    report["bind_midpoint"] = xyz[[a,b]].mean(0).tolist()
    report["bones"] = [[model.doc["nodes"][bones[i]].get("name",str(i))
                        for i,weight in zip(j[v],w[v]) if weight>0] for v in (a,b)]
    # Include UV copies. Never mix bones from disconnected sets of influences.
    groups = [np.flatnonzero((xyz==xyz[v]).all(1)) for v in (a,b)]
    original = np.zeros((len(xyz),len(bones)))
    np.add.at(original,(np.arange(len(xyz))[:,None],j),w)
    if not (original[a]*original[b]).any() or any(
            not np.allclose(original[g],original[g[0]]) for g in groups):
        return report
    touched = np.concatenate(groups)
    mask = np.isin(e,touched).any(1)
    ids,ix = np.unique(e[mask],return_inverse=True)
    def local():
        return scan(ids,ix.reshape(-1,2),rest[mask])
    baseline = local()
    score = peak["peak"]
    old = j[touched].copy(),w[touched].copy()
    best = None
    for blend in (.125,.25,.5):
        for g,v,u in zip(groups,(a,b),(b,a)):
            weights = (1-blend)*original[v]+blend*original[u]
            order = np.argsort(-weights,kind="stable")[:4]
            j[g] = 0
            w[g] = 0
            j[g,:len(order)] = order
            w[g,:len(order)] = weights[order]/weights[order].sum()
        trial = local()
        value = max(r["peak"] for r in trial.values())
        if value<score-1e-5 and all(r["peak"]<=baseline[k]["peak"]+1e-6 and r["over_two"]<=baseline[k]["over_two"] for k,r in trial.items()):
            best = j[touched].copy(),w[touched].copy()
            score = value
    j[touched],w[touched] = best if best else old
    if best:
        after = scan(np.arange(len(xyz)),e,rest)
        if (max(r["peak"] for r in after.values())<peak["peak"]-1e-5 and
                all(r["peak"]<=before[k]["peak"]+1e-6 for k,r in after.items())):
            report.update(after=after,changed=True,edited=touched.tolist())
        else:
            j[touched],w[touched] = old
    return report


def texture(model):
    from PIL import Image
    import io
    d = model.doc
    mat = d["materials"][model.prim["material"]]
    tex = mat["pbrMetallicRoughness"]["baseColorTexture"]
    require(tex.get("texCoord",0)==0 and not tex.get("extensions"),"Expected original UV0")
    img = d["images"][d["textures"][tex["index"]]["source"]]
    view = d["bufferViews"][img["bufferView"]]
    start = view.get("byteOffset",0)
    with Image.open(io.BytesIO(model.bin[start:start+view["byteLength"]])) as src:
        pixels = np.asarray(src.convert("RGBA"))
    uv = model.read(model.attrs["TEXCOORD_0"],"VEC2")
    return pixels,uv


def feature_offset(reference, rendered, valid, x, y, radius, search):
    """Offset of painted feature relative to reference, in top-left pixel coordinates."""
    h,w = reference.shape
    if not (radius+search<=x<w-radius-search and radius+search<=y<h-radius-search):
        return dict(status="outside")
    def patch(a,i,j,r):
        return a[j-r:j+r+1,i-r:i+r+1]
    tpl = patch(reference,x,y,radius).astype(float)
    tpl -= tpl.mean()
    if tpl.std()<3:
        return dict(status="low contrast")
    r = radius+search
    side = 2*radius+1
    windows = np.lib.stride_tricks.sliding_window_view
    good = windows(patch(valid,x,y,r),(side,side)).all(axis=(-2,-1))
    if not good[search,search]:
        return dict(status="occluded or missing")
    candidates = windows(patch(rendered,x,y,r),(side,side)).astype(float)
    candidates -= candidates.mean(axis=(-2,-1),keepdims=True)
    norm = np.linalg.norm(candidates,axis=(-2,-1))*np.linalg.norm(tpl)
    score = (candidates*tpl).sum(axis=(-2,-1))/np.maximum(norm,1e-8)
    score[~good] = -2
    j,i = np.unravel_index(score.argmax(),score.shape)
    best = float(score[j,i])
    yy,xx = np.indices(score.shape)
    other = score[(xx-i)**2+(yy-j)**2>=9]
    result = dict(correlation=best,center=float(score[search,search]))
    if best<.65 or not len(other) or best-other.max()<.05:
        return dict(result,status="ambiguous")
    if max(abs(i-search),abs(j-search))==search:
        return dict(result,status="search boundary")
    return dict(result,status="matched",offset_px=[int(i-search),int(j-search)])


def paint_crop(model, view, bounds, *, uv_map=None, facing=None):
    """Rasterize original albedo with perspective-correct UVs and camera-space depth."""
    pixels,uv = texture(model)
    p = np.asarray(view["projection"],float)
    require(p.shape==(3,4) and np.isfinite(p).all(),"Invalid projection")
    hp = model.xyz@p[:,:3].T+p[:,3]
    require((hp[:,2]>0).all(),"Camera intersects subject")
    left,top,right,bottom = bounds
    w,h = right-left,bottom-top
    xy = hp[:,:2]/hp[:,2:]-[left+.5,top+.5]
    # The homogeneous denominator is constant for an orthographic view.
    depth = hp[:,2]
    if np.linalg.norm(p[2,:3])<1e-10:
        angle = np.deg2rad(view["azimuth_deg"])
        depth = -(model.xyz[:,0]*np.sin(angle)+model.xyz[:,2]*np.cos(angle))
    triangles = xy[model.faces]
    if facing is not None:
        normals = model.read(model.attrs["NORMAL"],"VEC3")
        angle = np.deg2rad(view["azimuth_deg"])
        facing_score = normals @ np.array([np.sin(angle),0,np.cos(angle)])
    near = np.full((h,w),np.inf)
    rgb = np.zeros((h,w,3),np.uint8)
    lo = np.ceil(triangles.min(1)).clip([0,0],[w,h]).astype(int)
    hi = np.floor(triangles.max(1)).clip([-1,-1],[w-1,h-1]).astype(int)
    for k in np.flatnonzero((hi>=lo).all(1)):
        a,b,c = triangles[k]
        matrix = np.stack((b-a,c-a),axis=1)
        if abs(np.linalg.det(matrix))<1e-9:
            continue
        x0,y0 = lo[k]
        x1,y1 = hi[k]
        y,x = np.mgrid[y0:y1+1,x0:x1+1].reshape(2,-1)
        st = (np.column_stack((x,y))-a)@np.linalg.inv(matrix).T
        bary = np.column_stack((1-st.sum(1),st))
        idx = model.faces[k]
        weights = bary/hp[idx,2]
        weights /= weights.sum(1,keepdims=True).clip(1e-15)
        z = weights@depth[idx]
        ok = (bary>=-1e-8).all(1)&(z<near[y,x])
        x,y = x[ok],y[ok]
        u,v = (weights[ok]@uv[idx]%1).T
        rgba = pixels[(v*len(pixels)).astype(int),(u*pixels.shape[1]).astype(int)]
        visible = rgba[:,3]>127
        if facing is not None:
            facing[y[visible],x[visible]] = weights[ok][visible] @ facing_score[idx]
        if uv_map is not None:
            uv_map[y[visible],x[visible]] = np.column_stack((u,v))[visible]
        near[y[visible],x[visible]] = z[ok][visible]
        rgb[y[visible],x[visible]] = rgba[visible,:3]
    return rgb,np.isfinite(near)


def face_review(model,args):
    import io
    from PIL import Image
    require(set(model.doc["nodes"][model.node])<={"name","mesh"} and len(model.doc["nodes"])==1,
            "Use a baked static mesh")
    cal = json.loads(args.camera.read_bytes())
    view = cal["views"][args.view]
    source = args.reference.read_bytes()
    require(cal["mesh_sha256"]==model.digest and view["sha256"]==hashlib.sha256(source).hexdigest(),
            "Camera, model and reference must match")
    marks = json.loads(args.marks.read_bytes())
    require(isinstance(marks,dict) and marks and all(isinstance(pt,list) and len(pt)==2 and
            all(type(v) is int for v in pt) for pt in marks.values()),"Expected named pixel pairs")
    x,y = np.asarray(list(marks.values())).T
    with Image.open(io.BytesIO(source)) as im:
        w,h = im.size
        require([w,h]==view["pixels"] and x.min()>=0 and x.max()<w and y.min()>=0 and y.max()<h,
                "Invalid resolution or landmark")
        box = (max(0,int(x.min())-40),max(0,int(y.min())-40),
               min(w,int(x.max())+41),min(h,int(y.max())+41))
        ref = im.crop(box).convert("RGBA")
    image,valid = paint_crop(model,view,box)
    render = Image.fromarray(image)
    valid &= np.asarray(ref)[:,:,3]>127
    grey = np.asarray(ref.convert("L"))
    paint = np.asarray(render.convert("L"))
    features = {}
    for name,(i,j) in marks.items():
        result = feature_offset(grey,paint,valid,i-box[0],j-box[1],args.radius,args.search)
        if view["flags"] and result["status"]=="matched":
            result.pop("offset_px")
            result["status"] = "review camera"
        features[name] = result
    offsets = [r["offset_px"] for r in features.values() if "offset_px" in r]
    common = None
    if len(offsets)>=3:
        delta = np.median(offsets,axis=0)
        if (np.linalg.norm(offsets-delta,axis=1)<=4).mean()>=.75:
            common = delta.tolist()
            for r in features.values():
                if "offset_px" in r:
                    r["residual_px"] = (r["offset_px"]-delta).tolist()
    sheet = Image.new("RGB",(ref.width*(3 if common else 2),ref.height))
    sheet.paste(ref,(0,0))
    sheet.paste(render,(ref.width,0))
    if common:
        shifted = render.transform(ref.size,Image.Transform.AFFINE,(1,0,common[0],0,1,common[1]),
                                   resample=Image.Resampling.BILINEAR)
        sheet.paste(shifted,(ref.width*2,0))
    sheet.save(args.output/"alignment.png")
    return dict(changed=False,reference_sha256=view["sha256"],camera_flags=view["flags"],
                view=args.view,common_offset_px=common,features=features,marks=marks,radius=args.radius,search=args.search,
                camera_sha256=hashlib.sha256(args.camera.read_bytes()).hexdigest())


def hair_proposal(model, palette, tolerance, bounds):
    """Classify triangle interiors by base colour within an explicit Y-up box."""
    pixels,uv = texture(model)
    lo,hi = np.asarray(bounds,dtype=float).reshape(2,3)
    require(np.isfinite(bounds).all() and (lo<hi).all() and 0<tolerance<=255,"Invalid selection")
    vertices = model.xyz[model.faces]
    ids = np.flatnonzero(((vertices>=lo)&(vertices<=hi)).all(axis=(1,2)))
    samples = np.array([[.6,.2,.2],[.2,.6,.2],[.2,.2,.6]])
    coords = (samples@uv[model.faces[ids]])%1
    rgba = pixels[(coords[:,:,1]*len(pixels)).astype(int),
                  (coords[:,:,0]*pixels.shape[1]).astype(int)]
    ok = np.zeros(rgba.shape[:2],bool)
    for hexcode in palette:
        c = bytes.fromhex(hexcode)
        require(len(c)==3,"Use six hex digits per colour")
        ok |= np.linalg.norm(rgba[:,:,:3].astype(float)-list(c),axis=2)<=tolerance
    return ids[((rgba[:,:,3]>127)&ok).sum(1)>=2].tolist()


def clean_selection(model, ids, bounds, limit):
    """Remove small islands and fill small holes on the welded triangle graph."""
    require(type(limit) is int and limit>=0,"Invalid island size")
    if not limit or not ids:
        return ids
    _,weld = np.unique(model.xyz,axis=0,return_inverse=True)
    tri = weld.ravel()[model.faces]
    links = [[] for _ in tri]
    edges = {}
    for i,(a,b,c) in enumerate(tri.tolist()):
        for x,y in ((a,b),(b,c),(c,a)):
            edges.setdefault((min(x,y),max(x,y)),[]).append(i)
    boundary = set()
    for pair in edges.values():
        if len(pair)==2:
            a,b = pair
            links[a].append(b)
            links[b].append(a)
        else:
            boundary.update(pair)
    old = np.zeros(len(tri),bool)
    old[ids] = True
    result = old.copy()
    seen = set()
    lo,hi = np.reshape(bounds,(2,3))
    inside = ((model.xyz>=lo)&(model.xyz<=hi)).all(1)[model.faces].all(1)
    for i in range(len(tri)):
        if i in seen:
            continue
        group = [i]
        seen.add(i)
        for k in group:
            for j in links[k]:
                if j not in seen and old[j]==old[i]:
                    group.append(j)
                    seen.add(j)
        if len(group)<=limit and (old[i] or (
                boundary.isdisjoint(group) and inside[group].all()
                and any(old[j] for k in group for j in links[k]))):
            result[group] = not old[i]
    return np.flatnonzero(result).tolist()


def preview_selection(model, ids, path):
    """Approximate orthographic review only. Triangle centre order is not a depth buffer."""
    from PIL import Image,ImageDraw
    if not ids:
        return
    points = model.xyz[model.faces].astype(float)
    subset = points[ids].reshape(-1,3)
    center = (subset.max(0)+subset.min(0))/2
    span = float(np.ptp(subset,axis=0).max())
    require(span>0,"Collapsed selection")
    chosen = np.zeros(len(points),bool)
    chosen[ids] = True
    sheet = Image.new("RGB",(2048,512),"white")
    for n,(axis,depth,sign) in enumerate(((0,2,1),(2,0,1),(0,2,-1),(2,0,-1))):
        tile = Image.new("RGB",(512,512),"white")
        draw = ImageDraw.Draw(tile)
        xy = (points[:,:,[axis,1]]-center[[axis,1]])*[sign,-1]*(450/span)+256
        for k in np.argsort(points[:,:,depth].mean(1)*sign):
            draw.polygon([tuple(p) for p in xy[k]],fill="#544676" if chosen[k] else "#ffe1b3")
        sheet.paste(tile,(512*n,0))
    sheet.save(path)


def separate(model, plan):
    """Split reviewed indexed triangles. Duplicate boundary data exactly."""
    import re
    require(plan["source_sha256"]==model.digest,"Stale hair plan")
    groups = plan["parts"]
    require(isinstance(groups,dict) and groups,"Missing hair components")
    d = model.doc
    node = d["nodes"][model.node]
    require(set(node)<={"name","mesh","skin"} and not model.prim.get("extensions"),
            "Expected untransformed Misa mesh")
    parent, = [n["children"] for n in d["nodes"] if model.node in n.get("children",[])] or [
        s["nodes"] for s in d["scenes"] if model.node in s["nodes"]]
    labels = np.zeros(len(model.faces),int)
    for i,(name,faces) in enumerate(groups.items(),1):
        require(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,50}",name) and name!="Body"
                and not any(n.get("name")==name for n in d["nodes"]),"Invalid or duplicate part name")
        idx = np.asarray(faces)
        require(idx.ndim==1 and idx.dtype.kind in "iu" and len(idx)>0
                and idx.min()>=0 and idx.max()<len(labels) and len(np.unique(idx))==len(idx)
                and not labels[idx].any(),"Missing, overlapping or invalid triangles")
        labels[idx] = i
    require((labels==0).any(),"Cannot remove the entire body")
    attrs = {}
    for key,ref in model.attrs.items():
        a = d["accessors"][ref]
        arr = model.read(ref,a["type"],(5126,5121,5123))
        require(len(arr)==len(model.xyz),"Unequal point attributes")
        attrs[key] = (arr,a)
    summary = {}
    shaped = d["meshes"][model.mesh]
    _,weld = np.unique(model.xyz,axis=0,return_inverse=True)
    welded = weld.ravel()[model.faces]
    for i,name in enumerate(["Body",*groups]):
        ids,idx = np.unique(model.faces[labels==i],return_inverse=True)
        shared = np.intersect1d(welded[labels==i],welded[labels!=i])
        summary[name] = dict(triangles=int((labels==i).sum()),shared_positions=len(shared))
        # Compact each mesh so bounds and editable vertices refer only to that part.
        refs = {k:model.append_array(arr[ids],a["type"],a["componentType"],34962)
                for k,(arr,a) in attrs.items()}
        ind = model.append_array(idx.ravel().astype("<u4"),"SCALAR",5125,34963)
        prim = dict(model.prim,attributes=refs,indices=ind)
        mesh = dict(name=name,primitives=[prim])
        if "targets" in prim:
            cut = [{k:model.read(ref,"VEC3")[ids] for k,ref in t.items()} for t in prim.pop("targets")]
            # Blend shapes stay with the part they move.
            if any(np.any(a) for t in cut for a in t.values()):
                mesh.update({k:shaped[k] for k in ("weights","extras") if k in shaped})
                prim["targets"] = [{k:model.append_array(a,"VEC3",5126,34962) for k,a in t.items()} for t in cut]
        if i==0:
            d["meshes"][model.mesh] = mesh
        else:
            parent.append(len(d["nodes"]))
            d["nodes"].append(dict(node,name=name,mesh=len(d["meshes"])))
            d["meshes"].append(mesh)
    return dict(changed=True,parts=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["rig","hair","face"])
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path,help="Fresh private directory")
    parser.add_argument("--repair",action="store_true",help="Try a local skin-weight correction on a copy")
    parser.add_argument("--parts",type=Path,help="Reviewed JSON mapping of part names to triangle IDs")
    parser.add_argument("--island-limit",type=int,default=0,help="Optional small triangle component cleanup")
    parser.add_argument("--colours",nargs="+",help="Hair samples in RGB hex")
    parser.add_argument("--bounds",nargs=6,type=float,help="Minimum XYZ then maximum XYZ")
    parser.add_argument("--tolerance",type=float,default=40)
    parser.add_argument("--camera",type=Path)
    parser.add_argument("--reference",type=Path)
    parser.add_argument("--view",choices=["front","left","right"],default="front")
    parser.add_argument("--marks",type=Path,help="JSON of named [x,y] pixel centres")
    parser.add_argument("--radius",type=int,default=10)
    parser.add_argument("--search",type=int,default=8)
    args = parser.parse_args()
    if args.mode=="face" and not (args.camera and args.reference and args.marks and
                                  3<=args.radius<=24 and 3<=args.search<=16):
        parser.error("face needs --camera, --reference, --marks, radius 3–24 and search 3–16")
    if args.mode!="hair" and (args.parts or args.bounds or args.colours or args.island_limit):
        parser.error("Hair selection options require hair mode")
    if args.parts and (args.colours or args.bounds or args.island_limit):
        parser.error("Pass either a reviewed parts file or a colour proposal")
    if args.mode!="face" and (args.reference or args.camera or args.marks):
        parser.error("Camera and reference options require face mode")
    if args.repair and args.mode!="rig":
        parser.error("--repair is rig-only")
    model = Model(args.source.read_bytes())
    args.output.mkdir(mode=0o700)
    if args.mode=="face":
        report = face_review(model,args)
    elif args.mode=="hair":
        require(not args.repair,"Repair the rig separately before splitting")
        if args.parts:
            report = separate(model,json.loads(args.parts.read_text()))
        else:
            require(args.colours and args.bounds,"Specify --colours and --bounds or --parts")
            ids = hair_proposal(model,args.colours,args.tolerance,args.bounds)
            ids = clean_selection(model,ids,args.bounds,args.island_limit)
            preview_selection(model,ids,args.output/"selection.png")
            report = dict(changed=False,proposed_triangles=len(ids))
            (args.output/"proposal.json").write_text(json.dumps(
                dict(source_sha256=model.digest,parts={"Hair":ids})))
    else:
        report = rig(model,args.repair)
    if args.mode=="rig" and report["changed"]:
        for _ in range(3):
            if max(row["peak"] for row in report["after"].values())<2:
                break
            step = rig(model,True)
            if not step["changed"]:
                break
            report["after"] = step["after"]
            report["edited"] = sorted(set(report["edited"]+step["edited"]))
    report.update(source_sha256=model.digest)
    if report.get("changed"):
        data = model.encode()
        (args.output/"candidate.glb").write_bytes(data)
        report.update(candidate_sha256=hashlib.sha256(data).hexdigest())
    text = json.dumps(report,indent=2,allow_nan=False)
    (args.output/"report.json").write_text(text+"\n")
    print(text)


if __name__=="__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, IndexError, TypeError, struct.error, ImportError) as exc:
        raise SystemExit(f"Refinement stopped: {exc}") from exc
