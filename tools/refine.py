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
    """Read the single-primitive GLB layout produced by the Misa Blender jobs."""
    def __init__(self, blob):
        self.digest = hashlib.sha256(blob).hexdigest()
        magic, version, length, n, kind = struct.unpack_from("<4sIII4s",blob)
        require((magic,version,length,kind)==(b"glTF",2,len(blob),b"JSON"),"Invalid GLB")
        self.doc = d = json.loads(blob[20:20+n])
        self.bin = bytearray(blob[28+n:])
        require(struct.unpack_from("<I4s",blob,20+n)==(len(self.bin),b"BIN\0")
                and len(d["buffers"])==1 and "uri" not in d["buffers"][0]
                and not any("uri" in i for i in d.get("images",[])), "Use embedded data")
        mesh, = d["meshes"]
        self.prim, = mesh["primitives"]
        self.node, = [i for i,node in enumerate(d["nodes"]) if "mesh" in node]
        require(self.prim.get("mode",4)==4 and "targets" not in self.prim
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["rig"])
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path,help="Fresh private directory")
    parser.add_argument("--repair",action="store_true",help="Try a local skin-weight correction on a copy")
    args = parser.parse_args()
    model = Model(args.source.read_bytes())
    args.output.mkdir(mode=0o700)
    report = rig(model,args.repair)
    if report["changed"]:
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
    main()
