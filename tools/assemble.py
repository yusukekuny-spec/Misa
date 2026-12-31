"""Build a character GLB from separate, clean pieces on a skeleton that an existing character already uses.

A piece is a mesh of its own (body, face, eyes, mouth, each hair lock, each garment) with its own picture and weights.
The skeleton keeps the bone names, rest rotations and clips of a source character, so its animations still fit; only the
joints may sit in new places. The result has no left-over data from the source.

This is a library: see docs/refinement.md, "Characters from separate pieces". Outfits are changed with tools/outfits.py.
"""
import json

import numpy as np

if __package__:
    from . import refine
    from .live_eyes import add_image, add_material, add_mesh, globals_of, png
else:
    import refine
    from live_eyes import add_image, add_material, add_mesh, globals_of, png

require = refine.require


def pack(weights):
    """The four strongest bones of every point, adding up to 1."""
    w = np.asarray(weights,float)
    k = np.argsort(-w,axis=1,kind="stable")[:,:4]
    out = np.take_along_axis(w,k,1)
    if k.shape[1]<4:
        k,out = (np.pad(a,((0,0),(0,4-a.shape[1]))) for a in (k,out))
    total = out.sum(1,keepdims=True)
    require((total>1e-6).all(),"A point without a bone")
    out = out/total
    return np.where(out>0,k,0),out


def normals(points, faces):
    n = np.zeros(points.shape)
    c = np.cross(points[faces[:,1]]-points[faces[:,0]],points[faces[:,2]]-points[faces[:,0]])
    for i in range(3):
        np.add.at(n,faces[:,i],c)
    return n/np.linalg.norm(n,axis=1,keepdims=True).clip(1e-20)


def welded_normals(points, faces, *more, digits=6):
    """Normals of several meshes at once: where they share a point they share its normal, so no seam shows."""
    meshes = [(points,faces),*more]
    all_points = np.concatenate([p for p,_ in meshes])
    _,weld = np.unique(np.round(all_points,digits),axis=0,return_inverse=True)
    weld = weld.ravel()
    total,at = np.zeros((weld.max()+1,3)),0
    for p,f in meshes:
        c = np.cross(p[f[:,1]]-p[f[:,0]],p[f[:,2]]-p[f[:,0]])
        for i in range(3):
            np.add.at(total,weld[at+f[:,i]],c)
        at += len(p)
    total /= np.linalg.norm(total,axis=1,keepdims=True).clip(1e-20)
    n = total[weld]
    return np.split(n,np.cumsum([len(p) for p,_ in meshes])[:-1])


def corners(faces, uv):
    """Triangles with a texture position at each corner: one point per distinct pair. Returns point ids, uv, triangles."""
    key = np.column_stack((faces.ravel(),np.round(uv.reshape(-1,2)*1e6))).astype(np.int64)
    _,first,back = np.unique(key,axis=0,return_index=True,return_inverse=True)
    return faces.ravel()[first],uv.reshape(-1,2)[first],back.reshape(-1,3)


class Character:
    """Collects bones and pieces. `node` is the first mesh, which every other tool takes for the body."""

    def __init__(self, source, joints=None):
        """`source`: an existing character's bytes. `joints`: new rest positions by bone name, in metres."""
        old = refine.Model(source,json_first(source))
        d = old.doc
        skin, = d["skins"]
        world = globals_of(d)
        keep = list(skin["joints"])
        names = [d["nodes"][j].get("name") for j in keep]
        require(len(set(names))==len(names) and None not in names,"Bones need distinct names")
        unknown = set(joints or {})-set(names)
        require(not unknown,"No bone called "+", ".join(sorted(unknown)))
        parent = {c:i for i,n in enumerate(d["nodes"]) for c in n.get("children",[])}
        self.rest = {}
        for j,n in zip(keep,names):
            m = np.eye(4)
            u,_,v = np.linalg.svd(world[j][:3,:3])
            m[:3,:3] = u@v
            m[:3,3] = (joints or {}).get(n,world[j][:3,3])
            self.rest[n] = m
        self.names = names
        self.parent = {n:(d["nodes"][parent[j]].get("name") if parent.get(j) in keep else None) for j,n in zip(keep,names)}
        self.doc = dict(asset=dict(version="2.0",generator="Misa tools/assemble.py"),scene=0,scenes=[dict(nodes=[0])],nodes=[],meshes=[],
                        accessors=[],bufferViews=[],buffers=[{}],materials=[],textures=[],images=[],
                        samplers=[dict(magFilter=9729,minFilter=9987,wrapS=33071,wrapT=33071)],skins=[],animations=[])
        self.bin = bytearray()
        self.pieces = []
        self.clips = []
        # Clips: turns stay as they are, the root's travel is scaled to the new hip height.
        for clip in d.get("animations",[]):
            rows = []
            for c in clip["channels"]:
                node,path = c["target"].get("node"),c["target"]["path"]
                if node not in keep or path not in ("rotation","translation"):
                    continue
                n,s = d["nodes"][node]["name"],clip["samplers"][c["sampler"]]
                if path=="translation" and self.parent[n] is not None:
                    continue
                t = old.read(s["input"],"SCALAR").astype(float).ravel()
                x = old.read(s["output"],"VEC4" if path=="rotation" else "VEC3").astype(float)
                if path=="translation":
                    was,now = world[node][:3,3],self.rest[n][:3,3]
                    turn = np.eye(4) if parent.get(node) is None else world[parent[node]]
                    x = (x@turn[:3,:3].T+turn[:3,3]-was)*(now[1]/was[1] if was[1]>.1 else 1)+now
                rows.append((n,path,s.get("interpolation","LINEAR"),t,x))
            self.clips.append((clip.get("name"),rows))

    append_array = refine.Model.append_array

    def bones(self, prefix, points, parent, axis=(0,1,0)):
        """A chain of new bones from point to point; each one's Y runs to the next. Returns their names."""
        points = np.asarray(points,float)
        require(parent in self.rest and len(points)>1,"A chain needs a parent bone and two points")
        out = []
        for i in range(len(points)-1):
            y = points[i+1]-points[i]
            require(np.linalg.norm(y)>1e-5,"A bone without length")
            y = y/np.linalg.norm(y)
            x = np.cross(y,[0,0,1.] if abs(y[2])<.9 else [1.,0,0])
            x /= np.linalg.norm(x)
            m = np.eye(4)
            m[:3,:3] = np.column_stack((x,y,np.cross(x,y)))
            m[:3,3] = points[i]
            out.append(self.bone(prefix+str(i+1),m,out[-1] if out else parent))
        return out

    def bone(self, name, world, parent):
        require(name not in self.rest,"Two bones called "+name)
        self.rest[name],self.parent[name] = np.array(world,float),parent
        self.names.append(name)
        return name

    def swing(self, clip, bone, axis, degrees):
        """Add a turn of one bone to a clip: `degrees(t)` about a model axis, t from 0 to 1 over the clip."""
        from scipy.spatial.transform import Rotation
        rows = next(r for n,r in self.clips if n==clip)
        length = max(t.max() for _,_,_,t,_ in rows)
        t = np.linspace(0,length,max(9,int(np.ceil(length*15))+1))
        rest = self.rest[bone][:3,:3]
        own = Rotation.from_matrix(self.rest[self.parent[bone]][:3,:3].T@rest)
        a = np.deg2rad([degrees(x) for x in t/length])
        q = (own*Rotation.from_rotvec(np.outer(a,rest.T@np.asarray(axis,float)))).as_quat()
        q[np.cumsum(np.r_[0,(q[1:]*q[:-1]).sum(1)<0])%2==1] *= -1
        rows.append((bone,"rotation","LINEAR",t,q))

    def weights(self, by_name, count):
        """A full weight table from {bone: weight of every point, or one number}."""
        w = np.zeros((count,len(self.names)))
        for n,x in by_name.items():
            w[:,self.names.index(n)] = x
        return w

    def piece(self, name, mesh, picture, weights, *, rough=.6, targets=None, both_sides=False, extras=None, material=None, role="body"):
        """`mesh`: positions, normals, uv (glTF: v down), triangles. `picture`: RGB(A) array or PNG bytes.
        `role`: body, face, eye, mouth, hair or garment; tools/outfits.py swaps by it."""
        require(name not in [p["name"] for p in self.pieces],"Two pieces called "+name)
        v,n,uv,f = mesh
        require(np.isfinite(v).all() and len(v)==len(n)==len(uv)==len(weights) and f.min()>=0 and f.max()<len(v),"Broken piece "+name)
        extras = dict(extras or {},misa=dict(role=role))
        self.pieces.append(dict(name=name,mesh=mesh,picture=picture,weights=np.asarray(weights,float),rough=rough,targets=targets,
                                both_sides=both_sides,extras=extras,material=material))

    def encode(self):
        from scipy.spatial.transform import Rotation
        d = self.doc
        require(self.pieces and not d["nodes"],"Nothing to write, or written before")
        root = [n for n in self.names if self.parent[n] is None]
        # Joints first, parents before children.
        d["nodes"].append(dict(name="Armature",children=[]))
        order,todo = [],list(root)
        while todo:
            n = todo.pop(0)
            order.append(n)
            todo += [k for k in self.names if self.parent[k]==n]
        at = {n:i+1 for i,n in enumerate(order)}
        local = {}
        for n in order:
            p = self.parent[n]
            m = (np.linalg.inv(self.rest[p]) if p else np.eye(4))@self.rest[n]
            local[n] = m
            node = dict(name=n,translation=m[:3,3].tolist(),rotation=Rotation.from_matrix(m[:3,:3]).as_quat().tolist())
            kids = [at[k] for k in order if self.parent[k]==n]
            if kids:
                node["children"] = kids
            d["nodes"].append(node)
            if not p:
                d["nodes"][0]["children"].append(at[n])
        back = np.stack([np.linalg.inv(self.rest[n]) for n in self.names]).transpose(0,2,1).reshape(-1,16)
        d["skins"].append(dict(joints=[at[n] for n in self.names],skeleton=at[root[0]],inverseBindMatrices=self.append_array(back.astype("<f4"),"MAT4",5126)))
        self.node = None
        shared = {}
        for p in self.pieces:
            if p["material"] in shared and p["material"] is not None:
                mat = shared[p["material"]]
            else:
                mat = add_material(self,p["material"] or p["name"],add_image(self,p["picture"] if isinstance(p["picture"],bytes) else png(p["picture"])),p["rough"])
                shared[p["material"]] = mat
                if p["both_sides"]:
                    d["materials"][mat]["doubleSided"] = True
                if not isinstance(p["picture"],bytes) and p["picture"].shape[2]==4:
                    d["materials"][mat].update(alphaMode="MASK",alphaCutoff=.5)
            j,w = pack(p["weights"])
            if self.node is None:
                d["nodes"].append(dict(name="?",skin=0))
                self.node = len(d["nodes"])-1
                d["nodes"][0]["children"].append(self.node)
                add_mesh(self,p["name"],p["mesh"],mat,j,w,p["targets"])
                d["nodes"][self.node] = d["nodes"].pop()
                d["nodes"][0]["children"].pop()
            else:
                add_mesh(self,p["name"],p["mesh"],mat,j,w,p["targets"])
            if p["extras"]:
                d["meshes"][-1].setdefault("extras",{}).update(p["extras"])
        for name,rows in self.clips:
            clip = dict(name=name,channels=[],samplers=[])
            times = {}
            for n,path,how,t,x in rows:
                key = t.tobytes()
                if key not in times:
                    times[key] = self.append_array(t[:,None].astype("<f4"),"SCALAR",5126)
                clip["samplers"].append(dict(input=times[key],output=self.append_array(x.astype("<f4"),"VEC4" if path=="rotation" else "VEC3",5126),interpolation=how))
                clip["channels"].append(dict(sampler=len(clip["samplers"])-1,target=dict(node=at[n],path=path)))
            if clip["channels"]:
                d["animations"].append(clip)
        if not d["animations"]:
            d.pop("animations")
        return refine.Model.encode(self)


def json_first(blob):
    from importlib import import_module
    return import_module((__package__+"." if __package__ else "")+"compose").body_name(blob)


def face_clip(model, gaze=((20,0),(-20,0),(0,-12),(0,10)), blink="blink_", pause=.7):
    """`face-check`: every face shape once, one after the other, then the gaze. `model` is a refine.Model."""
    from scipy.spatial.transform import Rotation
    d = model.doc
    where = {n.get("name"):i for i,n in enumerate(d["nodes"])}
    shaped = [(i,d["meshes"][n["mesh"]]["extras"]["targetNames"]) for i,n in enumerate(d["nodes"])
              if "mesh" in n and d["meshes"][n["mesh"]].get("extras",{}).get("targetNames")]
    names = list(dict.fromkeys(x for _,t in shaped for x in t))
    require(names,"No face shapes")
    steps = [{n:1} for n in names]+([{n:1 for n in names if n.startswith(blink)}] if any(n.startswith(blink) for n in names) else [])
    times,rows,looks = [0.],[{}],[(0,0)]
    for s in steps:
        t = times[-1]
        for dt,x in ((.2,s),(.35,s),(pause,{})):
            times.append(t+dt);rows.append(x);looks.append((0,0))
    eyes = [n for n in ("LeftEye","RightEye") if n in where]
    for g in gaze if eyes else ():
        t = times[-1]
        for dt,x in ((.2,g),(.45,g),(pause,(0,0))):
            times.append(t+dt);rows.append({});looks.append(x)
    ref = model.append_array(np.array(times,"<f4")[:,None],"SCALAR",5126)
    clip = dict(name="face-check",channels=[],samplers=[])
    def add(node, path, x, kind):
        clip["samplers"].append(dict(input=ref,output=model.append_array(np.ascontiguousarray(x,"<f4"),kind,5126),interpolation="LINEAR"))
        clip["channels"].append(dict(sampler=len(clip["samplers"])-1,target=dict(node=node,path=path)))
    for node,t in shaped:
        add(node,"weights",np.array([[r.get(n,0) for n in t] for r in rows]).reshape(-1,1),"SCALAR")
    turn = Rotation.from_euler("YX",np.array(looks,float)*[1,-1],degrees=True)
    for n in eyes:
        add(where[n],"rotation",(Rotation.from_quat(d["nodes"][where[n]]["rotation"])*turn).as_quat(),"VEC4")
    d.setdefault("animations",[]).append(clip)
    return names
