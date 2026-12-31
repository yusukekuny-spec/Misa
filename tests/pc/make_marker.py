#!/usr/bin/env python3
"""Draws the two picture kits that show whether a 3D model really uses the side and back pictures: python3 tests/pc/make_marker.py

A made-up mannequin from four sides, once plain and once with a satchel behind her left shoulder blade. From the front both
look the same, pixel for pixel. A model that only looks at the front makes the same body twice. Needs NumPy, SciPy, Pillow."""
import io, sys, zipfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from tools import face_probe  # noqa: E402

SIZE, SCALE = (1024, 1536), 760.
VIEWS = {"front": 0, "left": 90, "back": 180, "right": 270}


def egg(centre, radius, colour, n=40, turn=0.):
    a, b = np.meshgrid(np.linspace(0, 2*np.pi, n+1), np.linspace(0, np.pi, n//2+1))
    v = np.stack((np.sin(b)*np.sin(a), np.cos(b), np.sin(b)*np.cos(a)), -1).reshape(-1, 3)
    q = np.arange(len(v)).reshape(n//2+1, n+1)
    f = np.stack((q[:-1, :-1], q[1:, :-1], q[1:, 1:], q[:-1, 1:]), -1).reshape(-1, 4)
    normal = v/np.array(radius)
    c, s = np.cos(turn), np.sin(turn)
    spin = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return (v*radius)@spin.T+centre, (normal/np.linalg.norm(normal, axis=1, keepdims=True))@spin.T, np.r_[f[:, [0, 1, 2]], f[:, [0, 2, 3]]], np.tile(colour, (len(v), 1))


def box(low, high, colour):
    v, n, f = [], [], []
    for k in range(3):
        for s in (0, 1):
            u = np.zeros((4, 3))
            i, j = (k+1) % 3, (k+2) % 3
            u[:, k] = s
            u[:, i], u[:, j] = [0, 1, 1, 0], [0, 0, 1, 1]
            f += [[len(v), len(v)+1, len(v)+2], [len(v), len(v)+2, len(v)+3]] if s else [[len(v), len(v)+2, len(v)+1], [len(v), len(v)+3, len(v)+2]]
            v += list(np.array(low)+u*(np.array(high)-low))
            n += [np.eye(3)[k]*(2*s-1)]*4
    return np.array(v), np.array(n), np.array(f), np.tile(colour, (len(v), 1))


def mannequin(satchel):
    skin, cloth, dark, hair = (214, 168, 132), (70, 110, 150), (60, 62, 78), (92, 60, 44)
    out = [egg((0, 1.66, 0), (.085, .115, .095), skin), egg((0, 1.70, -.012), (.093, .1, .098), hair), egg((0, 1.49, 0), (.045, .09, .045), skin),
           egg((0, 1.25, 0), (.17, .24, .105), cloth), egg((0, 1.0, 0), (.15, .15, .11), dark), egg((0, 1.63, .097), (.013, .022, .02), skin)]
    for s in (1, -1):
        out += [egg((s*.225, 1.22, 0), (.045, .21, .045), cloth, turn=s*.2), egg((s*.275, .93, .01), (.034, .17, .034), skin, turn=s*.12),
                egg((s*.085, .72, 0), (.075, .28, .08), dark), egg((s*.09, .32, 0), (.052, .29, .056), dark), egg((s*.092, .04, .045), (.045, .04, .12), hair),
                egg((s*.033, 1.665, .084), (.013, .009, .012), (40, 40, 44))]
    if satchel:
        out.append(box((.005, 1.14, -.30), (.125, 1.36, -.06), (176, 92, 48)))
    start = np.cumsum([0]+[len(p[0]) for p in out])
    return np.concatenate([p[0] for p in out]), np.concatenate([p[1] for p in out]), np.concatenate([p[2]+a for p, a in zip(out, start)]), np.concatenate([p[3] for p in out]).astype(float)


def picture(shape, yaw):
    v, n, f, colour = shape
    a, k = np.deg2rad(yaw), 2
    right, near = np.array([np.cos(a), 0, -np.sin(a)]), np.array([np.sin(a), 0, np.cos(a)])
    w, h = SIZE[0]*k, SIZE[1]*k
    xy = np.column_stack((w/2+v@right*SCALE*k, h*.965-v[:, 1]*SCALE*k))
    tri, bary, _ = face_probe.rasterize(xy, -(v@near), f, (w, h))
    tri, bary = np.asarray(tri).reshape(h, w), np.asarray(bary).reshape(h, w, 3)
    out = np.full((h, w, 3), 214.)
    hit = tri >= 0
    t, b = f[tri[hit]], bary[hit][..., None]
    m = (n[t]*b).sum(1)
    m /= np.linalg.norm(m, axis=1, keepdims=True).clip(1e-9)
    light = .62+.38*np.clip(m@(near*.75+right*-.3+np.array([0, .6, 0])), 0, 1)
    out[hit] = (colour[t]*b).sum(1)*light[:, None]
    return Image.fromarray(out.clip(0, 255).astype("u1")).resize(SIZE, Image.Resampling.LANCZOS)


def main():
    made = {}
    for name, satchel in (("marker_plain", False), ("marker_satchel", True)):
        shape = mannequin(satchel)
        with zipfile.ZipFile(HERE/"pictures"/(name+".zip"), "w") as z:
            for view, yaw in VIEWS.items():
                f = io.BytesIO()
                im = picture(shape, yaw)
                im.save(f, "PNG")
                made[name, view] = np.asarray(im)
                z.writestr(zipfile.ZipInfo(f"{name}_{view}.png", (2026, 1, 1, 0, 0, 0)), f.getvalue())
    if not np.array_equal(made["marker_plain", "front"], made["marker_satchel", "front"]):
        sys.exit("the fronts differ")
    for view in ("left", "back", "right"):
        if np.array_equal(made["marker_plain", view], made["marker_satchel", view]):
            sys.exit("no difference from the "+view)
    return made


if __name__ == "__main__":
    made = main()
    if len(sys.argv) > 1:
        Image.fromarray(np.concatenate([np.concatenate([made[n, v][::3, ::3] for v in VIEWS], 1) for n in ("marker_plain", "marker_satchel")])).save(sys.argv[1])
