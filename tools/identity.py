"""One person, many outfits and hairstyles: write down what the person is, and notice when that changes.

python3 tools/identity.py record PERSON CHARACTER.glb NEW_FILE.json
python3 tools/identity.py check RECORD.json CHARACTER.glb
python3 tools/identity.py snapshot RECORD.json CHARACTER.glb STORE      keeps this build byte for byte, under its hash
python3 tools/identity.py restore STORE HASH NEW_FILE.glb

The record holds a signature of the neutral face, the resting skeleton, the eyes and the height. The order of points in a
file does not matter, nor do hair, clothes and colours. It says which later work is out of date when something changed.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import refine
    from .hairstyle import binds, body_of, middle
else:
    import refine
    from hairstyle import binds, body_of, middle

require = refine.require
STEP = 1e-5            # a hundredth of a millimetre
# What was made for one state of the person, and has to be looked at again when that state changes.
DEPENDS = dict(face=["hair fit","expressions","eyes","face paint","approval"],eyes=["eyes","expressions","approval"],
               skeleton=["clips","clothes fit","swinging hair","approval"],height=["clothes fit","clips","approval"],colours=["material approval"])


def digest(values):
    return hashlib.sha256(np.round(np.asarray(values,float)/STEP).astype("<i8").tobytes()).hexdigest()


def describe(blob):
    model = refine.Model(blob,body_of(blob))
    names,bind = binds(model)
    require("Head" in names,"No head bone")
    joint = bind[names.index("Head")][:3,3]
    x = model.xyz.astype(float)
    top = max(refine.Model(blob,n["name"]).xyz[:,1].max() for n in model.doc["nodes"] if "mesh" in n)
    # The face alone: nothing the hair or a collar can reach. Measured from the bones, so that a hat does not move it.
    tall = .28*(joint[1]-min(x[:,1].min(),0))/1.5
    centre = middle(x,joint,tall)
    inside = (x[:,1]>joint[1]+.12*tall)&(x[:,1]<joint[1]+.42*tall)&(np.abs(x[:,0]-centre[0])<.17*tall)&(x[:,2]>centre[2]+.15*tall)
    require(inside.sum()>30,"No face found")
    tri = model.faces[inside[model.faces].all(1)]
    # Triangles as places, in an order of their own, so that a new export of the same face counts as the same.
    p = np.round(x[tri]/STEP).astype(np.int64)
    first = np.lexsort((p[:,:,2],p[:,:,1],p[:,:,0]),axis=1)
    p = np.take_along_axis(p,first[:,:,None],axis=1).reshape(-1,9)
    p = np.unique(p,axis=0)
    base = [n for n in names if not n.startswith("Hair_") and n not in ("LeftEye","RightEye")]
    order = sorted(base)
    rest = np.stack([bind[names.index(n)] for n in order])
    eyes = {n:bind[names.index(n)][:3,3].round(6).tolist() for n in ("LeftEye","RightEye") if n in names}
    pixels = refine.texture(model)[0]
    return dict(face=hashlib.sha256(p.astype("<i8").tobytes()).hexdigest(),face_triangles=len(p),
                skeleton=hashlib.sha256(json.dumps(order).encode()+digest(rest).encode()).hexdigest(),bones=len(order),
                eyes=eyes or None,height=round(float(joint[1]-x[:,1].min()),5),top=round(float(top),5),
                colours=hashlib.sha256(np.ascontiguousarray(pixels).tobytes()).hexdigest())


def compare(record, blob):
    now = describe(blob)
    was = record["identity"]
    changed = [k for k in ("face","skeleton","colours") if was[k]!=now[k]]
    if was["height"] is not None and abs(was["height"]-now["height"])>1e-4:
        changed.append("height")
    if was["eyes"] and now["eyes"]:
        if set(was["eyes"])!=set(now["eyes"]) or max(np.abs(np.subtract(was["eyes"][k],now["eyes"][k])).max() for k in was["eyes"])>1e-5:
            changed.append("eyes")
    stale = sorted({x for k in changed for x in DEPENDS[k]})
    return dict(person=record["person"],same_person=not set(changed)-{"colours"},changed=changed,look_again=stale,
                eyes_compared=bool(was["eyes"] and now["eyes"]))


def snapshot(store, blob, record):
    name = hashlib.sha256(blob).hexdigest()
    store.mkdir(mode=0o700,exist_ok=True)
    for path,data in ((store/(name+".glb"),blob),(store/(name+".json"),json.dumps(record,indent=2,sort_keys=True).encode())):
        if path.exists():
            require(path.read_bytes()==data,path.name+" is already there with other content")
        else:
            with open(path,"xb") as f:
                f.write(data)
    return name


def restore(store, name):
    require(len(name)==64 and set(name)<=set("0123456789abcdef"),"Not a hash")
    blob = (store/(name+".glb")).read_bytes()
    require(hashlib.sha256(blob).hexdigest()==name,"The kept file is damaged")
    record = json.loads((store/(name+".json")).read_text())
    return blob,record


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode",required=True)
    for name,args in dict(record=("person","character","output"),check=("record","character"),snapshot=("record","character","store"),
                          restore=("store","hash","output")).items():
        p = sub.add_parser(name)
        for a in args:
            p.add_argument(a,type=str if a in ("person","hash") else Path)
    a = parser.parse_args()
    try:
        if a.mode=="restore":
            blob,_ = restore(a.store,a.hash)
            with open(a.output,"xb") as f:
                f.write(blob)
            print("Restored",a.hash)
            return
        blob = a.character.read_bytes()
        if a.mode=="record":
            data = dict(version=1,person=a.person,built_from=hashlib.sha256(blob).hexdigest(),identity=describe(blob),visual_approval=False)
            with open(a.output,"x") as f:
                json.dump(data,f,indent=2)
            print(json.dumps(data,indent=2))
            return
        record = json.loads(a.record.read_text())
        result = compare(record,blob)
        if a.mode=="snapshot":
            require(result["same_person"],"This build is not the recorded person: "+", ".join(result["changed"]))
            result["kept_as"] = snapshot(a.store,blob,record)
        print(json.dumps(result,indent=2))
        raise SystemExit(0 if result["same_person"] else 1)
    except (ValueError, KeyError, OSError, ImportError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
