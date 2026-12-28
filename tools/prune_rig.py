"""Remove permanently collapsed indexed triangles from a separate GLB copy."""
import json
import struct

import numpy as np


def prune(blob):
    return _rewrite(blob, False)


def repair_neck(blob):
    """Return a candidate GLB and flip count. Run prune separately first."""
    return _rewrite(blob, True)


def _rewrite(blob, flip):
    magic, version, length, size, kind = struct.unpack_from("<4sIII4s", blob)
    binary, tag = struct.unpack_from("<I4s", blob, 20+size)
    if ((magic, version, length, kind, tag) != (b"glTF", 2, len(blob), b"JSON", b"BIN\0")
            or 28+size+binary != length):
        raise ValueError("expected embedded GLB")
    doc = json.loads(blob[20:20+size])
    buf, = doc["buffers"]
    if "uri" in buf or not 0 <= binary-buf["byteLength"] <= 3:
        raise ValueError("expected one embedded buffer")
    data = bytearray(blob[28+size:])
    def read(i, kind, allowed):
        a = doc["accessors"][i]
        view = doc["bufferViews"][a["bufferView"]]
        if ("sparse" in a or a["type"] != kind or a["componentType"] not in allowed
                or view.get("buffer",0) != 0 or "extensions" in view):
            raise ValueError("unsupported rig accessor")
        dtype = np.dtype({5121:"u1",5123:"<u2",5125:"<u4",5126:"<f4"}[a["componentType"]])
        cols = {"VEC2":2,"SCALAR":1,"VEC3":3,"VEC4":4}[kind]
        base, offset = view.get("byteOffset",0), a.get("byteOffset",0)
        row = cols*dtype.itemsize
        stride = view.get("byteStride",row)
        if (min(base,offset) < 0 or stride < row or a["count"] < 1
                or offset+(a["count"]-1)*stride+row > view["byteLength"]
                or base+view["byteLength"] > buf["byteLength"]):
            raise ValueError("invalid accessor bounds")
        return np.ndarray((a["count"],cols), dtype, blob, 28+size+base+offset,
                          (stride,dtype.itemsize))

    removed = 0
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            if prim.get("mode",4) != 4 or prim.get("targets") or prim.get("extensions"):
                raise ValueError("expected plain triangles without morphs")
            attrs = prim["attributes"]
            arrays = [read(attrs["POSITION"], "VEC3", {5126})]
            for key in sorted(attrs):
                if key.startswith(("JOINTS_", "WEIGHTS_")):
                    arrays.append(read(attrs[key], "VEC4", {5121,5123,5126}))
            values = np.column_stack(arrays)
            faces = read(prim["indices"],"SCALAR",{5121,5123,5125}).reshape(-1,3)
            if faces.max() >= len(values) or not np.isfinite(values).all():
                raise ValueError("invalid geometry")
            if flip:
                from tools.neck_diagonal import repair
                skin, = doc["skins"]
                if len(doc["meshes"]) != 1 or len(mesh["primitives"]) != 1:
                    raise ValueError("expected a single primitive")
                names = [doc["nodes"][idx].get("name") for idx in skin["joints"]]
                if names.count("Neck") != 1 or "JOINTS_1" in attrs:
                    raise ValueError("expected one Neck and one influence set")
                joints = read(attrs["JOINTS_0"], "VEC4", {5121,5123})
                weights = read(attrs["WEIGHTS_0"], "VEC4", {5126})
                uv = read(attrs["TEXCOORD_0"], "VEC2", {5126})
                mask = ((joints == names.index("Neck")) & (weights > 0)).any(axis=1)
                result, count = repair(arrays[0], uv, faces, mask)
                if not count:
                    continue
                removed += count
                kept = result.ravel()
            else:
                # Same position AND all influences guarantees coincident endpoints
                # under every linear skin pose. Keep collinear or movable triangles.
                bad = np.zeros(len(faces),bool)
                for i in range(3):
                    bad |= (values[faces[:,i]] == values[faces[:,(i+1)%3]]).all(axis=1)
                if not bad.any():
                    continue
                kept = faces[~bad].ravel()
                if not len(kept):
                    raise ValueError("would empty primitive")
                removed += int(bad.sum())
            doc["bufferViews"].append(dict(buffer=0,byteOffset=len(data),
                                           byteLength=kept.nbytes,target=34963))
            doc["accessors"].append(dict(bufferView=len(doc["bufferViews"])-1,
                componentType=doc["accessors"][prim["indices"]]["componentType"],
                count=len(kept), type="SCALAR", min=[int(kept.min())], max=[int(kept.max())]))
            prim["indices"] = len(doc["accessors"])-1
            data.extend(kept.tobytes())
            data.extend(bytes(-len(data)%4))
    if not removed:
        return blob, 0
    buf["byteLength"] = len(data)
    raw = json.dumps(doc, separators=(",",":"), allow_nan=False).encode()
    raw += b" " * (-len(raw)%4)
    result = (struct.pack("<4sIII4s", b"glTF",2,28+len(raw)+len(data),len(raw),b"JSON")
              + raw + struct.pack("<I4s",len(data),b"BIN\0") + data)
    return result, removed
