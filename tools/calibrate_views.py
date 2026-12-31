"""Fit cameras to a saved Misa static GLB and named PNG views. Requires NumPy and Pillow.

python3 tools/calibrate_views.py STATIC.glb VIEWS.zip NEW_DIRECTORY [--fine]
This is offline silhouette registration. The camera is an estimate conditioned on the mesh.
The report's 3x4 matrices map glTF world [x,y,z,1] to [u*w,v*w,w] in source pixels.
"""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import runpy
import struct

import numpy as np
from PIL import Image

AZIMUTH = {"front": 0, "left": 90, "back": 180, "right": 270}
references = runpy.run_path(str(Path(__file__).with_name("reference_profile.py")))


def mesh(blob):
    """Read the uncompressed, single, baked mesh emitted by the character cleanup stage."""
    if len(blob) < 28 or struct.unpack_from("<4sII", blob) != (b"glTF", 2, len(blob)):
        raise ValueError("Expected binary glTF 2")
    n, kind = struct.unpack_from("<I4s", blob, 12)
    if kind != b"JSON" or n > 32 << 20 or n + 28 > len(blob):
        raise ValueError("Invalid GLB JSON chunk")
    gltf = json.loads(blob[20:20+n])
    size, kind = struct.unpack_from("<I4s", blob, 20+n)
    if kind != b"BIN\x00" or size+n+28 != len(blob):
        raise ValueError("Expected one embedded binary buffer")
    if (len(gltf["nodes"]) != 1 or gltf["nodes"][0].get("mesh") != 0
            or set(gltf["nodes"][0]).intersection(("matrix", "translation", "scale", "rotation", "skin"))
            or len(gltf["meshes"]) != 1 or len(gltf["meshes"][0]["primitives"]) != 1
            or len(gltf["buffers"]) != 1 or "uri" in gltf["buffers"][0]):
        raise ValueError("Use the static Misa export with baked transforms, before rigging")
    prim = gltf["meshes"][0]["primitives"][0]
    if prim.get("mode", 4) != 4:
        raise ValueError("Expected triangles")

    def read(index, dims, types):
        acc = gltf["accessors"][index]
        view = gltf["bufferViews"][acc["bufferView"]]
        if ("sparse" in acc or acc.get("normalized") or view.get("buffer", 0) != 0
                or acc["type"] != ("SCALAR" if dims == 1 else "VEC3") or acc["componentType"] not in types):
            raise ValueError("Unsupported accessor")
        dtype = np.dtype(types[acc["componentType"]])
        count, base, offset = acc["count"], view.get("byteOffset", 0), acc.get("byteOffset", 0)
        row = dims * dtype.itemsize
        stride = view.get("byteStride", row)
        if (not 0 < count <= 6000000 or min(base, offset) < 0 or stride < row
                or offset+(count-1)*stride+row > view["byteLength"] or base+view["byteLength"] > size):
            raise ValueError("Accessor exceeds buffer or size limits")
        return np.ndarray((count, dims), dtype, blob, n+28+base+offset, (stride, dtype.itemsize))

    points = read(prim["attributes"]["POSITION"], 3, {5126: "<f4"}).astype(np.float64)
    triangles = read(prim["indices"], 1, {5121: "u1", 5123: "<u2", 5125: "<u4"}).reshape(-1, 3)
    if not np.isfinite(points).all() or np.ptp(points[:, 1]) < 1e-7 or triangles.max() >= len(points):
        raise ValueError("Invalid geometry")
    return points, triangles


def foreground(data):
    references["inspect_png"](data)  # same image safety and framing checks as the editor
    with Image.open(io.BytesIO(data)) as im:
        original = im.size
        im.thumbnail((640, 640))
        a = np.asarray(im.convert("RGBA"), dtype=np.int16)
    border = np.concatenate((a[0], a[-1], a[:, 0], a[:, -1]))
    m = a[:, :, 3] > 40
    if np.median(border[:, 3]) >= 40:
        m &= np.abs(a[:, :, :3] - np.median(border[:, :3], axis=0)).sum(2) > 60
    if not m.any() or m.mean() > .95:
        raise ValueError("Unusable silhouette")
    return m, original


def projection(points, yaw, fov):
    """glTF Y up, front camera on +Z. FOV is the equivalent angle for a 1.1-height frame."""
    angle = math.radians(yaw)
    c, s = math.cos(angle), math.sin(angle)
    scale = np.ptp(points[:, 1])
    origin = (points.max(0)+points.min(0))*.5
    k = 2*math.tan(math.radians(fov/2))/1.1
    p = np.array([[c, 0., -s], [0., -1., 0.], [-k*s, 0., -k*c]]) / scale
    return np.column_stack((p, np.array([0., 0., 1.])-p@origin))


def project(points, camera):
    xyz = points@camera[:, :3].T + camera[:, 3]
    if xyz[:, 2].min() <= 0:
        raise ValueError("Subject intersects camera")
    return xyz[:, :2] / xyz[:, 2:]


def silhouette(uv, triangles, shape):
    """Union of triangles by half-open scanline intervals at pixel centres."""
    h, w = shape
    counts = np.zeros((h, w+1), np.int32)
    for i in range(0, len(triangles), 32768):
        p = uv[triangles[i:i+32768]]
        p = p[np.arange(len(p))[:, None], p[:, :, 1].argsort(axis=1)]
        y = np.ceil(p[:, :, 1]-.5).clip(0, h).astype(np.int32)
        n = y[:, 2]-y[:, 0]
        tri = np.repeat(np.arange(len(p)), n)
        if not len(tri):
            continue
        row = np.arange(len(tri)) + (y[:, 0] - (n.cumsum()-n))[tri]
        a, b, c = p[tri, 0], p[tri, 1], p[tri, 2]
        upper = row < y[tri, 1]

        def edge(l, r):
            x = l[:, 0] + (row+.5-l[:, 1])*(r[:, 0]-l[:, 0])/(r[:, 1]-l[:, 1])
            return np.ceil(x-.5).clip(0, w).astype(np.int32)

        x = edge(a, c)
        z = edge(np.where(upper[:, None], a, b), np.where(upper[:, None], b, c))
        np.add.at(counts, (row, np.minimum(x, z)), 1)
        np.add.at(counts, (row, np.maximum(x, z)), -1)
    return counts[:, :-1].cumsum(axis=1) > 0


def iou(a, b):
    return float(np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b)))


def fit(points, triangles, target, view, original, *, wide=False, flat=False, fine=False):
    """`flat` keeps the camera orthographic. `fine` goes on between the steps of the search."""
    y, x = np.nonzero(target)
    height = y.max()-y.min()+1
    center = np.array([np.median(x)+.5, (y.min()+y.max()+1)*.5])
    az = AZIMUTH[view]

    def evaluate(yaw, fov, scale=1., dx=0., dy=0.):
        p = projection(points, yaw, fov)
        uv = project(points, p)
        factor = height*scale/np.ptp(uv[:, 1])
        # Align the projected area median horizontally, robust to a trailing ponytail.
        shift = center - factor*(uv.max(0)+uv.min(0))*.5
        rendered = silhouette(uv*factor+shift, triangles, target.shape)
        col = np.nonzero(rendered)[1]
        if not len(col):
            raise ValueError("Degenerate silhouette")
        shift[0] += center[0]-(np.median(col)+.5)
        shift += [dx, dy]
        p[:2] = p[:2]*factor + shift[:, None]*p[2]
        rendered = silhouette(project(points, p), triangles, target.shape)
        return iou(rendered, target), (yaw, fov, scale, dx, dy), p, rendered

    base = best = evaluate(az, 0 if flat else 20)
    limit = 12 if wide else 6
    angles = tuple(az+i for i in range(-limit,limit+1,3) if i)
    for index, choices in [(1, () if flat else (0, 10, 30, 40)), (0, angles),
                           (2, (.98, .99, 1.01, 1.02)), (3, (-4, -2, -1, 1, 2, 4)), (4, (-3, -1, 1, 3))]:
        for choice in choices:
            args = list(best[1])
            args[index] = choice
            trial = evaluate(*args)
            if trial[0] > best[0]+1e-6:
                best = trial
    if fine:
        # Turn, distance and size pull on each other: try them together, in ever smaller steps, from more than one start.
        from scipy.optimize import minimize
        unit = np.array([2., 8., .01, 1., 1.])
        low, high = (np.array(v, float) for v in ((az-limit, 0, .9, -8, -8), (az+limit, 0 if flat else 50, 1.1, 8, 8)))
        starts = [best]
        if not flat:
            starts += [evaluate(best[1][0], f, *best[1][2:]) for f in (8., 35.) if abs(f-best[1][1]) > 6]
        for start in starts:
            if best[0] > .9975 and start is not starts[0]:
                break
            seen = [start]

            def cost(x):
                one = evaluate(*np.clip(x*unit, low, high))
                seen[0] = max(seen[0], one, key=lambda r: r[0])
                return 1-one[0]
            x = np.array(start[1])/unit
            simplex = np.vstack([x]+[x+d for d in np.eye(5)])
            minimize(cost, x, method="Nelder-Mead", options=dict(initial_simplex=simplex, maxfev=160, xatol=.01, fatol=2e-5))
            best = max(best, seen[0], key=lambda r: r[0])
    score, (yaw, fov, scale, dx, dy), p, rendered = best
    p[:2] *= (np.asarray(original)/target.shape[::-1])[:, None]
    split = int(y.min()+.23*height)
    flags = []
    if score < .85:
        flags.append("low silhouette overlap")
    if min(x.min(), y.min(), target.shape[1]-1-x.max(), target.shape[0]-1-y.max()) < 2:
        flags.append("possible crop")
    if fine:
        edge = abs(yaw-az) > limit-.05 or max(abs(dx), abs(dy)) > 7.9 or abs(scale-1) > .099 or fov > 49.5
    else:
        edge = abs(yaw-az) == limit or abs(dx) == 4 or abs(dy) == 3 or scale in (.98,1.02) or fov == 40
    if edge:
        flags.append("search boundary reached")
    return dict(pixels=list(original), grid=list(target.shape[::-1]), nominal_iou=base[0], fitted_iou=score,
                upper_23pct_iou=iou(target[:split], rendered[:split]), azimuth_deg=yaw,
                equivalent_fov_deg=fov, projection=p.tolist(), flags=flags), rendered


def run(model, source, output, fine=False):
    if model.stat().st_size > 512 << 20:
        raise ValueError("Expected a static GLB under 512 MiB")
    data = model.read_bytes()
    points, triangles = mesh(data)
    report = dict(schema=1, mesh_sha256=hashlib.sha256(data).hexdigest(),
                  coordinates="glTF world XYZ1 to homogeneous pixel xyw, top-left origin, pixel centres at .5",
                  views={})
    images = references["pictures"](source)
    previews = {}
    for view, data in images.items():
        sha = hashlib.sha256(data).hexdigest()
        if any(d["sha256"] == sha for d in report["views"].values()):
            raise ValueError("Duplicate reference view")
        target, original = foreground(data)
        result, rendered = fit(points, triangles, target, view, original, fine=fine)
        report["views"][view] = dict(result, sha256=sha)
        colors = np.array([[24,30,42], [255,173,85], [81,187,239], [218,227,230]], np.uint8)
        previews[view] = Image.fromarray(colors[target.astype(int) + 2*rendered])
    report["overlay"] = "Orange reference only, blue mesh only, grey overlap"
    output.mkdir(parents=True, exist_ok=False)
    for view, image in previews.items():
        image.save(output/(view+".png"))
    (output/"calibration.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "source", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--fine", action="store_true", help="About a minute for each view; tools/camera_proof.py says how exact")
    for view, row in run(**vars(parser.parse_args()))["views"].items():
        print(view, "%.4f -> %.4f" % (row["nominal_iou"], row["fitted_iou"]), *row["flags"])
