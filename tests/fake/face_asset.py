"""A made-up head as a complete Misa asset folder: picture, raw model, export and rig. No real character involved.

The shape has a nose, a mouth line, a chin and a fringe standing in front of the brow. The old paint sits lower than
the shape's own features and carries a wrong patch, like the faults the face pass must repair.
"""
import hashlib
import io
import json
import struct

import numpy as np
from PIL import Image, ImageDraw

W, H, SCALE = 640, 760, 1500.   # picture size, pixels per metre
MID, EYE, D = 320, 330, 80
MARKS = {"Right pupil": [MID-D//2, EYE], "Left pupil": [MID+D//2, EYE], "nose region": [MID, EYE+44],
         "lip region": [MID, EYE+78]}
SKIN, HAIR, BROW, LIP = (226, 170, 140), (80, 70, 130), (52, 44, 62), (190, 90, 85)

GOLD, CLIP = (150, 115, 30), ((MID-95, EYE-140), (MID-72, EYE-75))      # an accessory on the fringe


def sha(b):
    return hashlib.sha256(b).hexdigest()


def picture(skin=SKIN, hair=HAIR, slip=(0, 0), fringe=True):
    """Front picture. `slip` moves the features, not the outline."""
    k = 4
    im = Image.new("RGB", (W*k, H*k), (128, 128, 128))
    d = ImageDraw.Draw(im)
    def oval(x, y, rx, ry, c):
        d.ellipse([(x-rx)*k, (y-ry)*k, (x+rx)*k, (y+ry)*k], fill=c)
    dark = tuple(int(c*.8) for c in skin)
    oval(MID, EYE-10, 165, 185, hair)
    d.rectangle([(MID-45)*k, (EYE+100)*k, (MID+45)*k, H*k], fill=dark)
    oval(MID, EYE+5, 105, 130, skin)
    x0, y0 = slip
    for s in (-1, 1):
        x, y = MID+s*D/2+x0, EYE+y0
        oval(x, y, 20, 10, (30, 22, 24))
        oval(x, y+2, 16, 7, (240, 238, 235))
        oval(x, y, 7, 8, (200, 130, 20))
        oval(x, y, 3, 4, (20, 14, 12))
        d.line([((x-20)*k, (y-24)*k), (x*k, (y-31)*k), ((x+20)*k, (y-25)*k)], fill=BROW, width=6*k)
    for s in (-1, 1):
        oval(MID+x0+s*8, EYE+y0+56, 5, 2.5, (110, 60, 55))
    oval(MID+x0, EYE+y0+78, 10, 6, LIP)
    d.line([((MID+x0-8)*k, (EYE+y0+78)*k), ((MID+x0+8)*k, (EYE+y0+78)*k)], fill=(90, 35, 40), width=3*k)
    if fringe:
        d.polygon([(p[0]*k, p[1]*k) for p in FRINGE], fill=hair)
    out = np.asarray(im.resize((W, H), Image.Resampling.LANCZOS)).astype(float)
    out += np.random.default_rng(3).normal(0, 1.2, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


FRINGE = [(MID-110, EYE-150), (MID+20, EYE-150), (MID-15, EYE-75), (MID-60, EYE-40), (MID-108, EYE-30)]


def sheet(x0, x1, y0, y1, step, depth, mask=None):
    """A height field over a rectangle of picture pixels."""
    xs, ys = np.arange(x0, x1+.1, step), np.arange(y0, y1+.1, step)
    x, y = np.meshgrid(xs, ys)
    z = depth(x, y)
    n, m = x.shape
    a = np.arange(n*m).reshape(n, m)
    q = np.stack((a[:-1, :-1], a[1:, :-1], a[:-1, 1:], a[1:, 1:]), -1).reshape(-1, 4)
    f = np.concatenate((q[:, [0, 1, 2]], q[:, [2, 1, 3]]))
    gy, gx = np.gradient(z, ys, xs)
    nrm = np.stack((-gx*SCALE, gy*SCALE, np.ones_like(z)), -1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    pos = np.stack(((x-W/2)/SCALE, (H-y)/SCALE+1, z), -1)
    ok = (np.ones_like(z) if mask is None else mask[y.astype(int), x.astype(int)]).ravel() > 0
    f = f[ok[f].all(1)]
    used = np.unique(f)
    new = np.full(n*m, -1)
    new[used] = np.arange(len(used))
    return pos.reshape(-1, 3)[used], nrm.reshape(-1, 3)[used], np.column_stack((x.ravel(), y.ravel()))[used], new[f]


def head(x, y):
    r = ((x-MID)/150)**2+((y-EYE-5)/200)**2
    z = .1*np.sqrt(np.clip(1-r, 0, None))
    drop = np.clip((y-EYE)/52, 0, 1)
    z += .022*np.exp(-((x-MID)/11)**2)*drop**2*(y < EYE+54)
    z += .022*np.exp(-((x-MID)/11)**2)*np.exp(-np.clip(y-EYE-54, 0, None)/2.5)*(y >= EYE+54)
    z -= .0035*np.exp(-((y-EYE-78)/2.2)**2)*np.exp(-((x-MID)/18)**4)
    z -= .035/(1+np.exp(-(y-EYE-132)/1.2))
    return z


def build(shift=(0, 0), skin=SKIN, hair=HAIR, tangents=True, overlap=False):
    """(xyz, normal, uv, faces, atlas painter). `shift` is how far the shape's features lie from the picture's."""
    dx, dy = shift
    a = sheet(MID-140, MID+140, EYE-170, EYE+190, 2, lambda x, y: head(x-dx, y-dy))
    outline = Image.new("L", (W, H))
    ImageDraw.Draw(outline).polygon(FRINGE, fill=1)
    outline = np.asarray(outline) > 0
    b = sheet(MID-112, MID+22, EYE-150, EYE-28, 2, lambda x, y: head(x, y)+.012, outline)
    # The face fills the left of the atlas, the fringe the right.
    ua = (a[2]-[MID-140, EYE-170])/[280*1.7, 360*1.05]+[.01, .01]
    ub = (b[2]-[MID-112, EYE-150])/[134*3, 122*3]+[.63 if not overlap else .3, .01 if not overlap else .3]
    xyz, nrm = (np.concatenate((a[i], b[i])).astype("<f4") for i in (0, 1))
    uv = np.concatenate((ua, ub)).astype("<f4")
    faces = np.concatenate((a[3], b[3]+len(a[0]))).astype("<u4")
    return xyz, nrm, uv, faces


def atlas(face, skin, hair, size=2048):
    """Resample a face picture into the layout of build(); the fringe is plain hair."""
    im = np.zeros((size, size, 3), np.uint8)
    im[:, :int(.62*size)] = skin
    im[:, int(.62*size):] = hair
    y, x = np.mgrid[:int(.97*size), :int(.6*size)]
    px = ((x+.5)/size-.01)*280*1.7+MID-140
    py = ((y+.5)/size-.01)*360*1.05+EYE-170
    im[:y.shape[0], :y.shape[1]] = face[np.rint(py).astype(int).clip(0, H-1), np.rint(px).astype(int).clip(0, W-1)]
    return im


def png(a):
    b = io.BytesIO()
    Image.fromarray(a).save(b, format="PNG", compress_level=1)
    return b.getvalue()


def glb(xyz, nrm, uv, faces, colour, normal=None, tangent=None, rigged=False):
    data, views, acc = bytearray(), [], []
    def view(b):
        data.extend(bytes(-len(data) % 4))
        views.append(dict(buffer=0, byteOffset=len(data), byteLength=len(b)))
        data.extend(b)
        return len(views)-1
    def add(a, kind, component=5126):
        item = dict(bufferView=view(a.tobytes()), componentType=component, count=len(a), type=kind)
        if kind == "VEC3":
            item.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        acc.append(item)
        return len(acc)-1
    attrs = dict(POSITION=add(xyz, "VEC3"), NORMAL=add(nrm, "VEC3"), TEXCOORD_0=add(uv, "VEC2"))
    if tangent is not None:
        attrs["TANGENT"] = add(tangent.astype("<f4"), "VEC4")
    idx = add(faces.ravel(), "SCALAR", 5125)
    pbr = dict(baseColorTexture=dict(index=0), metallicFactor=0, roughnessFactor=.8)
    mat = dict(pbrMetallicRoughness=pbr, doubleSided=True)
    images = [dict(mimeType="image/png", bufferView=view(png(colour)))]
    if normal is not None:
        images.append(dict(mimeType="image/png", bufferView=view(png(normal))))
        mat["normalTexture"] = dict(index=1)
    doc = dict(asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0, name="Body")],
               meshes=[dict(primitives=[dict(attributes=attrs, indices=idx, material=0)])], materials=[mat], images=images,
               textures=[dict(source=i) for i in range(len(images))])
    if rigged:
        w = np.zeros((len(xyz), 4), "<f4")
        w[:, 0] = np.clip((xyz[:, 1]-1.15)/.05, 0, 1)
        w[:, 1] = 1-w[:, 0]
        j = np.tile(np.array([0, 1, 0, 0], "u1"), (len(xyz), 1))
        attrs["WEIGHTS_0"], attrs["JOINTS_0"] = add(w, "VEC4"), add(j, "VEC4", 5121)
        doc["nodes"][0]["skin"] = 0
        doc["nodes"] += [dict(name="Head", translation=[0, .1, 0]), dict(name="Neck", translation=[0, 1.1, 0], children=[1])]
        doc["scenes"][0]["nodes"] = [0, 2]
        ibm = np.tile(np.eye(4), (2, 1, 1))
        ibm[0, 3, 1], ibm[1, 3, 1] = -1.2, -1.1
        doc["skins"] = [dict(joints=[1, 2], skeleton=2, inverseBindMatrices=add(ibm.astype("<f4"), "MAT4"))]
        t = add(np.array([0, 1], "<f4"), "SCALAR")
        q = add(np.array([[0, 0, 0, 1], [0, .2588, 0, .9659]], "<f4"), "VEC4")
        doc["animations"] = [dict(name="turn", samplers=[dict(input=t, output=q)],
                                  channels=[dict(sampler=0, target=dict(node=1, path="rotation"))])]
    data.extend(bytes(-len(data) % 4))
    doc.update(bufferViews=views, accessors=acc, buffers=[dict(byteLength=len(data))])
    j = json.dumps(doc).encode()
    j += b" "*(-len(j) % 4)
    return (struct.pack("<4sII", b"glTF", 2, 28+len(j)+len(data))+struct.pack("<II", len(j), 0x4E4F534A)+j
            + struct.pack("<II", len(data), 0x004E4942)+bytes(data))


def write(folder, *, aid="made_up_001", shift=(6, -5), old_slip=(4, 8), skin=SKIN, hair=HAIR, overlap=False, clip=False):
    """Create the asset folder. `clip` adds a golden hair clip on the fringe. Old paint features sit `old_slip` from the picture, the shape's own at `shift`."""
    from tools import normal_rebuild
    for n in ("exports", "raw", "reference", "review"):
        (folder/n).mkdir(parents=True)
    xyz, nrm, uv, faces = build(shift, overlap=overlap)
    front = png(picture(skin, hair))
    old = picture(skin, hair, slip=old_slip, fringe=False)
    # The fault: a patch of hair colour across the outer brow, and skin on the fringe.
    old[EYE-40:EYE-14, MID+58:MID+78] = hair
    paint = atlas(old, skin, hair)
    own = atlas(picture(skin, hair, slip=shift, fringe=False), skin, hair)
    if clip:
        x, y = ((np.array(CLIP)-[[MID-112, EYE-150]]*2)/[134*3, 122*3]+[.63, .01]).T*2048
        for a in (paint, own):
            a[int(y[0]):int(y[1]), int(x[0]):int(x[1])] = GOLD
    flat = np.full((512, 512, 3), (128, 128, 255), np.uint8)
    tan = normal_rebuild.tangents(xyz.astype(float), nrm.astype(float), uv.astype(float), faces)
    raw = glb(xyz, nrm, uv, faces, own, flat, tan)
    static = glb(xyz, nrm, uv, faces, paint, flat)
    rigged = glb(xyz, nrm, uv, faces, paint, flat, rigged=True)
    (folder/"raw"/f"{aid}_raw.glb").write_bytes(raw)
    (folder/"exports"/f"{aid}.glb").write_bytes(static)
    (folder/"exports"/f"{aid}_rigged.glb").write_bytes(rigged)
    (folder/"reference"/"front.png").write_bytes(front)
    view = dict(projection=[[SCALE, 0, 0, W/2], [0, -SCALE, 0, H+SCALE], [0, 0, 0, 1]], azimuth_deg=0, flags=[],
                upper_23pct_iou=.99, pixels=[W, H], sha256=sha(front))
    save = lambda n, d: (folder/n).write_text(json.dumps(d))
    save("spec.json", dict(id=aid, raw_sha256=sha(raw), views=dict(front="reference/front.png"), view_sha256=dict(front=sha(front))))
    save("rig.json", dict(asset=aid, export_sha256=sha(rigged), source_sha256=sha(static), verdict="pass", fails=[],
                          blender=dict(moved_m=[0, 0, 0])))
    save("review/camera.json", dict(mesh_sha256=sha(static), views=dict(front=view)))
    save("review/marks.json", MARKS)
    return folder
