"""Offline removable hair preview. All generated attributes stay on copies."""
from dataclasses import dataclass
import numpy as np

from tools.hair_patch import cap_scalp


@dataclass
class Surface:
    vertices: np.ndarray
    faces: np.ndarray
    weights: np.ndarray
    uv: np.ndarray
    material: np.ndarray


def _surface(pair):
    patch, channels = pair
    w = np.asarray(channels["point"]["weights"])
    uv = np.asarray(channels["corner"]["uv"])
    m = np.asarray(channels["face"]["material"])
    if (w.ndim != 2 or w.shape[0] != len(patch.vertices) or w.dtype.kind not in "iuf"
            or not np.isfinite(w).all() or (w < 0).any()
            or not np.allclose(w.sum(axis=1), 1, rtol=0, atol=1e-6)):
        raise ValueError("invalid preview skin weights")
    if uv.shape != (len(patch.faces), 3, 2) or uv.dtype.kind not in "iuf" or not np.isfinite(uv).all():
        raise ValueError("invalid corner UVs")
    if m.shape != (len(patch.faces),) or m.dtype.kind not in "iu" or (m < 0).any() or (m > 2**31-1).any():
        raise ValueError("invalid material IDs")
    return Surface(patch.vertices.copy(), patch.faces.copy(), w.astype(float),
                   uv.astype(float), m.astype(np.int64))


def build_preview(hair, remainder, *, scalp_material, margin=.02):
    """Return independent (hair, capped head) surfaces with a dedicated UV tile."""
    strand, head = map(_surface, (hair, remainder))
    if strand.weights.shape[1] != head.weights.shape[1]:
        raise ValueError("incompatible joint counts")
    if (type(scalp_material) is not int or not 0 <= scalp_material <= 2**31-1
            or scalp_material in strand.material or scalp_material in head.material):
        raise ValueError("expected a dedicated scalp material ID")
    if not 0 <= margin < .5:
        raise ValueError("invalid UV margin")
    _, a, b = np.intersect1d(hair[0].source_vertices, remainder[0].source_vertices,
                             return_indices=True)
    if (not np.array_equal(strand.vertices[a], head.vertices[b])
            or not np.array_equal(strand.weights[a], head.weights[b])):
        raise ValueError("mismatched hair roots")
    xyz, faces = cap_scalp(hair[0], remainder[0])
    fan = faces[len(head.faces):]
    ring = fan[:,0]
    center = head.weights[ring].mean(axis=0)
    center /= center.sum()

    # A common orthonormal frame preserves aspect ratio even on tilted cuts.
    offsets = xyz[ring] - xyz[-1]
    offsets /= np.abs(offsets).max()
    normal = np.cross(offsets, np.roll(offsets, -1, axis=0)).sum(axis=0)
    normal /= np.linalg.norm(normal)
    u = offsets[0] / np.linalg.norm(offsets[0])
    axes = np.stack((u, np.cross(normal, u)), axis=1)
    projected = offsets @ axes
    uv = np.full((len(xyz), 2), .5)
    uv[ring] += projected * ((.5-margin) / np.abs(projected).max())
    return strand, Surface(xyz, faces, np.vstack((head.weights, center)),
                          np.concatenate((head.uv, uv[fan])),
                          np.append(head.material, np.full(len(fan), scalp_material)))


@dataclass
class PreviewRig:
    """Columns of both weight arrays follow names. Bind matrices are global."""
    names: tuple
    parents: tuple
    bind: np.ndarray


def _attach_rig(doc, rig, accessor, count):
    names, parents = rig.names, rig.parents
    bind = np.asarray(rig.bind)
    if (not 1 <= count <= 65536 or len(names) != count or len(parents) != count
            or any(not isinstance(n, str) or not n.strip() for n in names)
            or len(set(names)) != count):
        raise ValueError("invalid joint mapping")
    if (bind.shape != (count,4,4) or bind.dtype.kind not in "iuf"
            or not np.isfinite(bind).all() or not np.all(bind[:,3] == [0,0,0,1])):
        raise ValueError("invalid global bind transforms")
    bind = bind.astype(float)
    rotation = bind[:,:3,:3]
    if (not np.allclose(rotation.transpose(0,2,1) @ rotation, np.eye(3), atol=1e-6)
            or not np.allclose(np.linalg.det(rotation), 1, atol=1e-6)):
        raise ValueError("expected rigid bind transforms")
    inverse = np.linalg.inv(bind)
    for i, (name, parent) in enumerate(zip(names, parents)):
        if type(parent) is not int or not (-1 if i == 0 else 0) <= parent < i:
            raise ValueError("expected one root and parent-first joint order")
        local = bind[i] if i == 0 else inverse[parent] @ bind[i]
        if i:
            doc["nodes"][parent+2].setdefault("children", []).append(i+2)
        doc["nodes"].append(dict(name=name, matrix=local.T.flatten().tolist()))
    doc["scenes"][0]["nodes"].append(2)
    doc["skins"] = [dict(skeleton=2, joints=list(range(2,count+2)),
                         inverseBindMatrices=accessor(inverse.transpose(0,2,1), "MAT4"))]
    for node in doc["nodes"][:2]:
        node["skin"] = 0


def _influences(weights):
    if (not np.isfinite(weights).all() or (weights < 0).any()
            or not np.allclose(weights.sum(axis=1), 1, rtol=0, atol=1e-6)):
        raise ValueError("invalid skin weights")
    rows, columns = np.nonzero(weights)
    counts = np.count_nonzero(weights, axis=1)
    if (counts > 4).any():
        raise ValueError("preview supports at most four influences per vertex")
    slots = np.arange(len(rows)) - np.repeat(counts.cumsum()-counts, counts)
    joints = np.zeros((len(weights),4), dtype="<u2")
    values = np.zeros((len(weights),4))
    joints[rows,slots] = columns
    values[rows,slots] = weights[rows,columns]
    return joints, values / values.sum(axis=1, keepdims=True)


@dataclass
class RotationClip:
    """Times in seconds and absolute local XYZW keys, starting at bind."""
    times: np.ndarray
    tracks: dict
    subdivisions: int = 1


def _subdivide(q, steps):
    # Shortest-arc signs have already been resolved.
    if steps == 1:
        return q
    a, b = q[:-1], q[1:]
    angles = np.arccos(np.clip((a*b).sum(axis=1), 0, 1))[:,None]
    t = np.arange(steps)[None,:] / steps
    def factor(f):
        return f * np.sinc(f*angles/np.pi) / np.sinc(angles/np.pi)
    keys = factor(1-t)[...,None]*a[:,None] + factor(t)[...,None]*b[:,None]
    return np.vstack((keys.reshape(-1,4), q[-1]))


def _animate(doc, rig, clip, accessor):
    times = np.asarray(clip.times)
    if (times.ndim != 1 or times.dtype.kind not in "iuf" or len(times) < 2
            or times[0] != 0 or not np.isfinite(times).all()
            or not np.all(np.diff(times.astype("<f4")) > 0)):
        raise ValueError("expected increasing float32 key times starting at zero")
    if not clip.tracks or not set(clip.tracks).issubset(rig.names):
        raise ValueError("expected known joint tracks")
    steps = clip.subdivisions
    if type(steps) is not int or steps < 1:
        raise ValueError("expected positive integer subdivisions")
    seconds = times.astype(float)
    dense = np.linspace(seconds[:-1], seconds[1:], steps, endpoint=False, axis=1)
    clock_times = np.append(dense.ravel(), seconds[-1]).astype("<f4")
    if not np.all(np.diff(clock_times) > 0):
        raise ValueError("subdivision collapsed key times")
    clock = accessor(clock_times, "SCALAR")
    animation = dict(name="Preview", samplers=[], channels=[])
    for name, keys in clip.tracks.items():
        target = 2 + rig.names.index(name)
        node = doc["nodes"][target]
        local = np.array(node.pop("matrix")).reshape(4,4).T
        q = np.asarray(keys)
        if (q.shape != (len(times),4) or q.dtype.kind not in "iuf"
                or not np.isfinite(q).all()):
            raise ValueError("invalid rotation track")
        q = q.astype(float)
        lengths = np.linalg.norm(q, axis=1)
        if not np.allclose(lengths, 1, atol=1e-6, rtol=0):
            raise ValueError("expected unit quaternion")
        q /= lengths[:,None]
        for i in range(1,len(q)):
            if q[i-1] @ q[i] < 0:
                q[i] *= -1
        x,y,z,w = q[0]
        skew = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
        rotation = np.eye(3) + 2*(w*skew + skew@skew)
        if not np.allclose(rotation, local[:3,:3], atol=1e-6, rtol=0):
            raise ValueError("first key must match local bind rotation")
        node.update(translation=local[:3,3].tolist(), rotation=q[0].tolist())
        animation["channels"].append(dict(sampler=len(animation["samplers"]),
                                          target=dict(node=target, path="rotation")))
        animation["samplers"].append(dict(input=clock, output=accessor(_subdivide(q, steps), "VEC4"),
                                          interpolation="LINEAR"))
    doc["animations"] = [animation]


def preview_glb(hair, head, *, pose=None, rig=None, clip=None):
    """Return an untextured GLB with an optional shared rig or baked pose."""
    import json
    import struct

    doc = dict(asset={"version": "2.0"}, scene=0, scenes=[{"nodes": [0,1]}],
               nodes=[], meshes=[], materials=[], accessors=[], bufferViews=[])
    data = bytearray()
    slots = {}

    def accessor(array, kind, *, joints=False):
        values = np.asarray(array, dtype="<u2" if joints else "<f4")
        if not np.isfinite(values).all():
            raise ValueError("invalid float32 preview data")
        views = doc["bufferViews"]
        views.append(dict(buffer=0, byteOffset=len(data), byteLength=values.nbytes))
        data.extend(values.tobytes())
        item = dict(bufferView=len(views)-1, count=len(values), type=kind, componentType=5123 if joints else 5126)
        if kind == "SCALAR":
            item.update(min=[float(values.min())], max=[float(values.max())])
        if kind == "VEC3":
            item.update(min=values.min(axis=0).tolist(), max=values.max(axis=0).tolist())
        doc["accessors"].append(item)
        return len(doc["accessors"])-1

    for name, surface in (("Hair", hair), ("Head", head)):
        xyz = surface.vertices.astype(float)
        if pose is not None:
            transforms = np.asarray(pose)
            n = surface.weights.shape[1]
            if (transforms.shape != (n,3,4) or transforms.dtype.kind not in "iuf"
                    or not np.isfinite(transforms).all()):
                raise ValueError("invalid pose")
            blended = (surface.weights @ transforms.reshape(n,12)).reshape(-1,3,4)
            xyz = np.einsum("nij,nj->ni", blended, np.column_stack((xyz, np.ones(len(xyz)))))
        if rig is not None:
            if pose is not None or hair.weights.shape[1] != head.weights.shape[1]:
                raise ValueError("expected two bind surfaces with common joint layout")
            indices, influences = _influences(surface.weights)
        primitives = []
        for material in np.unique(surface.material):
            if material not in slots:
                slots[material] = len(slots)
                doc["materials"].append(dict(name=f"Material_{material}",
                    pbrMetallicRoughness={"metallicFactor": 0.0}))
            take = surface.material == material
            # Nonindexed triangles preserve corner UV discontinuities.
            positions = xyz[surface.faces[take]].reshape(-1,3)
            # Test exactly the positions the consumer will receive.
            with np.errstate(over="raise"):
                tri = positions.astype("<f4").astype(float).reshape(-1,3,3)
            a, b, c = tri.transpose(1,0,2)
            if (np.linalg.norm(np.cross(b-a, c-a), axis=1) == 0).any():
                raise ValueError("collapsed preview triangle")
            coords = surface.uv[take].reshape(-1,2)
            primitives.append(dict(material=slots[material], attributes=dict(
                POSITION=accessor(positions, "VEC3"), TEXCOORD_0=accessor(coords, "VEC2"))))
            if rig is not None:
                rows = surface.faces[take].ravel()
                primitives[-1]["attributes"].update(
                    JOINTS_0=accessor(indices[rows], "VEC4", joints=True),
                    WEIGHTS_0=accessor(influences[rows], "VEC4"))
        doc["nodes"].append(dict(name=name, mesh=len(doc["meshes"])))
        doc["meshes"].append(dict(name=name, primitives=primitives))
    if rig is not None:
        _attach_rig(doc, rig, accessor, hair.weights.shape[1])
    if clip is not None:
        if rig is None:
            raise ValueError("rotation clip requires a rig")
        _animate(doc, rig, clip, accessor)
    doc["buffers"] = [dict(byteLength=len(data))]
    raw = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
    raw += b" " * (-len(raw) % 4)
    return (struct.pack("<4sIII4s", b"glTF", 2, 28+len(raw)+len(data), len(raw), b"JSON")
            + raw + struct.pack("<I4s", len(data), b"BIN\0") + data)
