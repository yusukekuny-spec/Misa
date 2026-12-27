"""Conservative surface fit for reviewed nose, lip and chin observations on a static Misa GLB.

python tools/fit_face.py character.glb landmarks.json NEW_FOLDER
This experiment fits surface proximity. It cannot infer semantic vertex correspondence.
Only use trusted, local Misa static exports. Requires NumPy, SciPy and Pillow.
"""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import struct
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

read_mesh = runpy.run_path(str(Path(__file__).with_name("calibrate_views.py")))["mesh"]
FEATURES = {"Chin", "Upper lip", "Lower lip", "Nose tip", "Left mouth corner", "Right mouth corner"}


def closest(p, f, x):
    """Closest point on the surface, including edge and corner solutions."""
    triangles = p[f]
    a, b, c = triangles.transpose(1, 0, 2)
    n = np.cross(b-a, c-a)
    norm = (n*n).sum(1)
    q = x - n * (((x-a)*n).sum(1)/np.maximum(norm, 1e-25))[:,None]
    inside = norm > 1e-25
    choices = []
    for u, v in ((a,b), (b,c), (c,a)):
        e = v-u
        inside &= (np.cross(e, q-u)*n).sum(1) >= 0
        t = ((x-u)*e).sum(1)/np.maximum((e*e).sum(1), 1e-25)
        choices.append(u+e*np.clip(t,0,1)[:,None])
    choices.append(np.where(inside[:,None],q,np.inf))
    all_points = np.stack(choices)
    dist = ((all_points-x)**2).sum(2)
    k, i = np.unravel_index(dist.argmin(),dist.shape)
    return all_points[k,i], f[i]


def fit(points, faces, marks):
    # Weld exact UV duplicates for the distance field only. Preserve original vertex IDs.
    p, rev = np.unique(points, axis=0, return_inverse=True)
    rev = rev.ravel()
    f = rev[faces]
    height = float(np.ptp(p[:,1]))
    if height < 1e-6:
        raise ValueError("Empty height")
    edges = np.unique(np.sort(np.vstack([f[:,[0,1]], f[:,[1,2]], f[:,[2,0]]]),axis=1),axis=0)
    lengths = np.linalg.norm(p[edges[:,0]]-p[edges[:,1]],axis=1)
    graph = coo_matrix((lengths, edges.T),shape=(len(p),len(p))).tocsr()
    moves = np.zeros_like(p)
    weights = np.zeros(len(p))
    targets = {}
    for name, obs in marks.items():
        if name not in FEATURES or obs.get("usable") is not True:
            continue
        x = np.asarray(obs["xyz"],float)
        if x.shape != (3,) or not np.all(np.isfinite(x)) or len(set(obs["inliers"])) < 2:
            raise ValueError("Invalid observation for " + name)
        if not 0 <= (p[:,1].max()-x[1])/height < .245:
            raise ValueError("Observation outside upper head region")
        q, ids = closest(p,f,x)
        delta = x-q
        gap = float(np.linalg.norm(delta))
        if gap > .012*height:
            raise ValueError("Check landmark registration for " + name)
        targets[name] = (x, gap)
        radius = height * (.025 if name == "Chin" else .017)
        d = dijkstra(graph, directed=False, indices=ids, limit=radius)
        distance = (d+np.linalg.norm(p[ids]-q,axis=1)[:,None]).min(0)
        a = np.clip(1-distance/radius, 0, 1)
        influence = a*a*(3-2*a)
        moves += influence[:,None]*delta
        weights += influence
    if not targets:
        raise ValueError("No accepted multi-view facial points")
    moves /= np.maximum(weights,1)[:,None]
    old = np.cross(p[f[:,1]]-p[f[:,0]], p[f[:,2]]-p[f[:,0]])
    area = np.linalg.norm(old,axis=1)
    for scale in (1.,.5,.25,.125,.0625):
        new = p + scale*moves
        if np.linalg.norm(scale*moves,axis=1).max() > .003*height:
            continue
        if np.any(np.linalg.norm(new[edges[:,0]]-new[edges[:,1]],axis=1) > lengths*1.18 + 1e-10):
            continue
        normals = np.cross(new[f[:,1]]-new[f[:,0]], new[f[:,2]]-new[f[:,0]])
        if np.any((normals*old).sum(1) < .75*area**2):
            continue
        stats = {k:dict(before_m=g, after_m=float(np.linalg.norm(closest(new,f,x)[0]-x)))
                 for k,(x,g) in targets.items()}
        if (any(v["after_m"] > v["before_m"]+height*1e-6 for v in stats.values())
                or not any(v["after_m"] < v["before_m"]-height*1e-6 for v in stats.values())):
            continue
        return new[rev], dict(surface_gaps=stats, step=scale, moved=int((weights[rev]>0).sum()),
                              max_move_m=float(np.linalg.norm(scale*moves,axis=1).max()))
    raise ValueError("No safe improvement. Original geometry kept.")


def write_mesh(blob, old, new, faces):
    n = struct.unpack_from("<I",blob,12)[0]
    g = json.loads(blob[20:n+20])
    prim = g["meshes"][0]["primitives"][0]
    attr = prim["attributes"]
    if "TANGENT" in attr or "NORMAL" not in attr or prim.get("targets") or g.get("animations"):
        raise ValueError("Use an unrigged Misa mesh without stored tangents or morph targets")
    def field(key):
        acc = g["accessors"][attr[key]]
        v = g["bufferViews"][acc["bufferView"]]
        if (acc["componentType"] != 5126 or acc["type"] != "VEC3" or acc["count"] != len(new)
                or "byteStride" in v or "sparse" in acc or acc.get("byteOffset",0) != 0
                or v["byteLength"] != 12*len(new) or v.get("byteOffset",0)<0
                or v.get("byteOffset",0)+v["byteLength"] > len(blob)-n-28):
            raise ValueError("Expected tightly packed float attributes")
        return acc, np.ndarray(new.shape,"<f4",blob,n+28+v.get("byteOffset",0))
    data = bytearray(blob)
    blob = data
    pos, coords = field("POSITION")
    normal, values = field("NORMAL")
    if np.shares_memory(coords,values):
        raise ValueError("Shared position and normal data")
    coords[:] = new
    pos.update(min=coords.min(0).tolist(),max=coords.max(0).tolist())
    def averaged(p):
        t = p[faces]
        cross = np.cross(t[:,1]-t[:,0], t[:,2]-t[:,0])
        out = np.zeros_like(p)
        for i in range(3):
            np.add.at(out,faces[:,i],cross)
        return out/np.maximum(np.linalg.norm(out,axis=1,keepdims=True),1e-15)
    delta = averaged(coords.astype(float))-averaged(old)
    change = np.linalg.norm(delta,axis=1)>1e-9
    updated = values[change]+delta[change]
    values[change] = updated/np.maximum(np.linalg.norm(updated,axis=1,keepdims=True),1e-15)
    if "min" in normal or "max" in normal:
        normal.update(min=values.min(0).tolist(), max=values.max(0).tolist())
    meta = json.dumps(g, separators=(",",":"),allow_nan=False).encode()
    meta += b" "*(-len(meta)%4)
    body = data[n+20:]
    return struct.pack("<4sIII4s",b"glTF",2,len(meta)+20+len(body),len(meta),b"JSON")+meta+body


def run(model, observations, destination):
    blob = model.read_bytes()
    marks = json.loads(observations.read_bytes())
    if (marks["mesh_sha256"] != hashlib.sha256(blob).hexdigest() or marks["schema"] != 1
            or marks["coordinates"] != "glTF world XYZ"):
        raise ValueError("Landmarks do not match this GLB")
    points, faces = read_mesh(blob)
    new, report = fit(points, faces, marks["landmarks"])
    output = write_mesh(blob, points, new, faces)
    p, f = read_mesh(output)
    if not np.array_equal(faces,f) or not np.array_equal(p,new.astype("<f4")):
        raise ValueError("Output verification failed")
    destination.mkdir(parents=True,exist_ok=False)
    report.update(source_sha256=marks["mesh_sha256"],sha256=hashlib.sha256(output).hexdigest())
    (destination/"fitted.glb").write_bytes(output)
    (destination/"fit.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model","observations","destination"):
        parser.add_argument(key,type=Path)
    print(json.dumps(run(**vars(parser.parse_args())),indent=2))
