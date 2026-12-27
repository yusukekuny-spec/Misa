"""Propose pupil centres on a near-frontal head. Review the output with Load edits.

Usage: python tools/suggest_landmarks.py HEAD_DIRECTORY PROFILE_JSON NEW_JSON
Only the front view is considered. Bright eye whites and a dark iris are required.
Pupil proposals are image landmarks, not a gaze or pose estimate.
"""
import argparse
import copy
import hashlib
import io
import json
import math
from pathlib import Path


def pupil_pair(image):
    """Return normalized pupil points in anatomical order, or an empty dict if uncertain."""
    import numpy as np
    from PIL import Image
    size = 400
    if min(image.size) < 128 or image.width != image.height:
        return {}
    img = image.convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)
    lum = np.asarray(img.convert("L"), dtype=np.float32) / 255
    alpha = np.asarray(img.getchannel("A"), dtype=np.float32)
    # Measurements are area means. A tiny specular highlight need not be at the pupil centre.
    integrals = [np.pad(a, ((1,0), (1,0))).cumsum(0, dtype=float).cumsum(1) for a in (lum,alpha)]
    ys, xs = np.mgrid[120:274, 62:338]

    def box(dx, dy, half_w, half_h, table=integrals[0]):
        l, t = xs+dx-half_w, ys+dy-half_h
        r, b = l+2*half_w+1, t+2*half_h+1
        return (table[b,r]-table[b,l]-table[t,r]+table[t,l])/((2*half_w+1)*(2*half_h+1))

    candidates = []
    for radius in (4, 5, 6, 7, 8, 10, 12, 14):
        small = max(1, int(radius*.45))
        pupil = box(0, 0, small, small)
        left = box(-2*radius, 0, small, small)
        right = box(2*radius, 0, small, small)
        below = box(0, 2*radius, small, small)
        above = box(0, -2*radius, small, small)
        sides = np.minimum(left, right)
        # A pupil needs two lighter flanks. Reject lashes, hair and isolated dark blobs.
        visible = box(0, 0, radius*2, radius*2, integrals[1]) > 240
        strong = (sides > .42) & (sides-pupil > .24) & (below-pupil > .16) & (above-pupil > .1) & visible
        score = (.7*sides + .15*(left+right) + .25*below + .13*above - 1.38*pupil)
        values = np.where(strong, score, 0)
        for _ in range(16):
            i, j = np.unravel_index(values.argmax(), values.shape)
            quality = float(values[i,j])
            if quality < .32:
                break
            candidates.append((int(xs[i,j]), int(ys[i,j]), radius, quality))
            values[max(0,i-radius):i+radius+1, max(0,j-radius):j+radius+1] = 0

    pairs = []
    for x, y, r, q in candidates:
        for X, Y, R, Q in candidates:
            span = X-x
            if not 36 <= span <= 145 or abs((x+X)/2-200) > 45:
                continue
            if abs(y-Y) > .09*span or max(r,R) > 1.45*min(r,R):
                continue
            if not 5 <= span/((r+R)/2) <= 16 or min(q,Q) < .55*max(q,Q):
                continue
            bridge = lum[round((y+Y)/2)-2:round((y+Y)/2)+3, (x+X)//2-3:(x+X)//2+4]
            if bridge.mean() < .36:
                continue
            score = .6*min(q,Q) + .2*(q+Q) - abs(y-Y)/span - .03*abs(r-R)
            pairs.append((score, x, y, X, Y))
    if not pairs:
        return {}
    score, x, y, X, Y = max(pairs)
    if score < .38:
        return {}
    for other, a, b, A, B in pairs:
        if other > .91*score and max(math.hypot(x-a,y-b), math.hypot(X-A,Y-B)) > .15*(X-x):
            return {}
    return {"Right pupil": [(x+.5)/size, (y+.5)/size], "Left pupil": [(X+.5)/size, (Y+.5)/size]}


def propose(directory, profile):
    """Return a fresh full-frame profile and the names added. Existing points take priority."""
    from PIL import Image
    directory = Path(directory)
    manifest = json.loads((directory / "head.json").read_bytes())
    if (manifest.get("schema") != "misa-head-1" or profile.get("schema") != 1
            or manifest.get("identity") != profile.get("identity")
            or manifest.get("total_height_m") != profile.get("total_height_m")
            or profile.get("coordinates") != "normalized image xy, origin top left"
            or set(manifest["views"]) != set(profile["views"]) or "front" not in profile["views"]):
        raise ValueError("The head pack does not match this reference profile")
    for name, view in manifest["views"].items():
        ref = profile["views"][name]
        if view["source_sha256"] != ref["sha256"] or view["source_pixels"] != ref["pixels"]:
            raise ValueError("Source changed for " + name)
    row = manifest["views"]["front"]
    # Only read a sibling front PNG. A manifest cannot supply an arbitrary path.
    file = row["file"]
    if Path(file).name != file or not file.endswith("_front.png"):
        raise ValueError("Invalid front image name")
    path = directory / file
    if path.is_symlink() or path.stat().st_size > 80 << 20:
        raise ValueError("Expected a local head image under 80 MiB")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError("The front head crop changed")
    x, y, side, sy = row["source_box_xywh"]
    w, h = row["source_pixels"]
    if (not all(type(z) is int for z in (x,y,side,sy,w,h)) or not 64 <= min(w,h) <= max(w,h) <= 8192
            or not 1 <= side == sy <= max(w,h) or not -side < x < w or not -side < y < h):
        raise ValueError("Invalid crop geometry")
    result = copy.deepcopy(profile)
    points = result["views"]["front"]["landmarks"]
    names = ("Right pupil", "Left pupil")
    if side < 128 or all(k in points for k in names):
        return result, []
    with Image.open(io.BytesIO(data), formats=["PNG"]) as pic:
        if list(pic.size) != row["pixels"] or not 256 <= pic.width == pic.height <= 4096:
            raise ValueError("Unexpected head image dimensions")
        pair = pupil_pair(pic)
    if not pair:
        return result, []
    source = {k: [(x+u*side)/w, (y+v*side)/h] for k,(u,v) in pair.items()}
    if not all(0 <= t <= 1 for point in source.values() for t in point):
        return result, []
    # If a hand-marked pupil disagrees, skip the second point as well.
    for k in names:
        if k in points:
            dx, dy = (a-b for a,b in zip(points[k], source[k]))
            if math.hypot(dx*w, dy*h) > .022*side:
                return result, []
    added = [k for k in names if k not in points]
    points.update({k:source[k] for k in added})
    return result, added


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result, added = propose(args.directory, json.loads(args.profile.read_bytes()))
    if not added:
        print("No reliable additional pair. Original profile unchanged. No file written.")
        return
    data = json.dumps(result, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as f:
        f.write(data)
    print("Review in the reference editor with Load edits — " + ", ".join(added))


if __name__ == "__main__":
    main()
