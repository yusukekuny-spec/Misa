"""Writes small but valid GLB files (stdlib only) for Misa's tests: a box with normals, UVs, a PNG base colour
texture and a material, in the shape TRELLIS.2/SaveGLB and Blender produce."""
import json, struct, zlib


def png_bytes(w=8, h=8):
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    raw = b"".join(b"\0" + bytes((x * 30 % 256, y * 30 % 256, 128)) * 1 + b"".join(
        bytes((((x + i) * 30) % 256, (y * 30) % 256, 128)) for i in range(1, w)) for y in range(h) for x in (0,))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def box(sx=0.6, sy=1.0, sz=0.4, min_y=0.0):
    """24 vertices (4 per face, so normals and UVs are per face), 12 triangles."""
    hx, hz = sx / 2, sz / 2
    y0, y1 = min_y, min_y + sy
    faces = [((0, 0, 1), [(-hx, y0, hz), (hx, y0, hz), (hx, y1, hz), (-hx, y1, hz)]),
             ((0, 0, -1), [(hx, y0, -hz), (-hx, y0, -hz), (-hx, y1, -hz), (hx, y1, -hz)]),
             ((1, 0, 0), [(hx, y0, hz), (hx, y0, -hz), (hx, y1, -hz), (hx, y1, hz)]),
             ((-1, 0, 0), [(-hx, y0, -hz), (-hx, y0, hz), (-hx, y1, hz), (-hx, y1, -hz)]),
             ((0, 1, 0), [(-hx, y1, hz), (hx, y1, hz), (hx, y1, -hz), (-hx, y1, -hz)]),
             ((0, -1, 0), [(-hx, y0, -hz), (hx, y0, -hz), (hx, y0, hz), (-hx, y0, hz)])]
    pos, nor, uv, idx = [], [], [], []
    for n, quad in faces:
        b = len(pos)
        pos += quad
        nor += [n] * 4
        uv += [(0, 1), (1, 1), (1, 0), (0, 0)]
        idx += [b, b + 1, b + 2, b, b + 2, b + 3]
    return pos, nor, uv, idx


def make_glb(path=None, size=(0.6, 1.0, 0.4), min_y=0.0, textured=True, uv=True, nan=False, bad_index=False,
             scale_node=None, truncate=0, bones=()):
    pos, nor, uvs, idx = box(*size, min_y=min_y)
    if nan:
        pos[0] = (float("nan"), pos[0][1], pos[0][2])
    if bad_index:
        idx[0] = 999
    blobs, views, accs = [], [], []

    def add(data, target=None):
        off = sum(len(b) for b in blobs)
        pad = (-len(data)) % 4
        blobs.append(data + b"\0" * pad)
        v = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target:
            v["target"] = target
        views.append(v)
        return len(views) - 1

    def acc(data, ctype, count, typ, mn=None, mx=None):
        a = {"bufferView": add(data, 34962 if typ != "SCALAR" else 34963), "componentType": ctype, "count": count, "type": typ}
        if mn is not None:
            a["min"], a["max"] = mn, mx
        accs.append(a)
        return len(accs) - 1

    fin = [p for p in pos if all(c == c for c in p)]
    attrs = {"POSITION": acc(b"".join(struct.pack("<3f", *p) for p in pos), 5126, len(pos), "VEC3",
                             [min(p[i] for p in fin) for i in range(3)], [max(p[i] for p in fin) for i in range(3)]),
             "NORMAL": acc(b"".join(struct.pack("<3f", *n) for n in nor), 5126, len(nor), "VEC3")}
    if uv:
        attrs["TEXCOORD_0"] = acc(b"".join(struct.pack("<2f", *t) for t in uvs), 5126, len(uvs), "VEC2")
    ind = acc(b"".join(struct.pack("<I", i) for i in idx), 5125, len(idx), "SCALAR")
    gl = {"asset": {"version": "2.0", "generator": "misa tests"}, "scene": 0, "scenes": [{"nodes": [0]}],
          "nodes": [{"mesh": 0, "name": "asset"}],
          "meshes": [{"primitives": [{"attributes": attrs, "indices": ind, "material": 0}]}],
          "materials": [{"name": "m", "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 0.8}}]}
    if scale_node:
        gl["nodes"][0]["scale"] = list(scale_node)
    if textured:
        img = png_bytes()
        bv = add(img)
        gl["images"] = [{"bufferView": bv, "mimeType": "image/png"}]
        gl["textures"] = [{"source": 0}]
        gl["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}
    if bones:                                       # a skeleton in name only: enough for the fake Godot
        gl["nodes"] += [{"name": b} for b in bones]
        gl["nodes"].append({"name": "Armature", "children": list(range(1, len(bones) + 1))})
        gl["scenes"][0]["nodes"].append(len(gl["nodes"]) - 1)
        gl["skins"] = [{"joints": list(range(1, len(bones) + 1))}]
    bin_ = b"".join(blobs)
    gl["bufferViews"], gl["accessors"], gl["buffers"] = views, accs, [{"byteLength": len(bin_)}]
    js = json.dumps(gl, separators=(",", ":")).encode()
    js += b" " * ((-len(js)) % 4)
    data = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(bin_)) + \
        struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(bin_), 0x004E4942) + bin_
    if truncate:
        data = data[:-truncate]
    if path:
        with open(path, "wb") as f:
            f.write(data)
    return data
