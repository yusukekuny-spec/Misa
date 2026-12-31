"""Propose face points on a near-frontal head. Review the output with Load edits.

python3 tools/suggest_landmarks.py HEAD_DIRECTORY PROFILE_JSON NEW_JSON [--all]
python3 tools/suggest_landmarks.py --score NEW.suggestions.json REVIEWED_PROFILE_JSON

Only the front view is considered. Bright eye whites and a dark iris are required.
Pupil proposals are image landmarks, not a gaze or pose estimate. NEW_JSON gets the pupils; with --all also eye corners,
nose, mouth and chin. NEW.suggestions.json keeps what was proposed, how sure it is, and why a point is missing. It is
never changed afterwards: --score compares it with the reviewed profile and writes the corrections beside it.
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

    grey = np.pad(lum, 40, mode="edge")

    def alike(x, y, X, Y):
        """How well one eye matches the mirrored other, -1 to 1. A strand or an ear beside an eye does not."""
        half = max(6, min(26, int(.2*(X-x))))
        look = lambda u, v: grey[v+40-half:v+41+half, u+40-half:u+41+half]
        one = look(x, y)[:, ::-1]
        one = one-one.mean()
        best = -1
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                two = look(X+dx, Y+dy)
                two = two-two.mean()
                best = max(best, float((one*two).sum()/(np.sqrt((one**2).sum()*(two**2).sum())+1e-6)))
        return best

    pairs = []
    for x, y, r, q in candidates:
        for X, Y, R, Q in candidates:
            span = X-x
            if not 36 <= span <= 145 or abs((x+X)/2-200) > 55:
                continue
            if abs(y-Y) > .09*span or max(r,R) > 1.45*min(r,R):
                continue
            if not 5 <= span/((r+R)/2) <= 16 or min(q,Q) < .55*max(q,Q):
                continue
            bridge = lum[round((y+Y)/2)-2:round((y+Y)/2)+3, (x+X)//2-3:(x+X)//2+4]
            if bridge.mean() < .36:
                continue
            same = alike(x, y, X, Y)
            if same < .45:
                continue
            score = .6*min(q,Q) + .2*(q+Q) - abs(y-Y)/span - .03*abs(r-R) + .5*(same-.7)
            pairs.append((score, x, y, X, Y, r+R))
    if not pairs:
        return {}
    score, x, y, X, Y, wide = max(pairs)
    if score < .38:
        return {}
    for other, a, b, A, B, thin in pairs:
        # A smaller dark spot in a corner of the same eye is no second face.
        apart = .35 if thin < .7*wide else .15
        if other > .91*score and max(math.hypot(x-a,y-b), math.hypot(X-A,Y-B)) > apart*(X-x):
            return {}
    return {"Right pupil": [(x+.5)/size, (y+.5)/size], "Left pupil": [(X+.5)/size, (Y+.5)/size]}


FEATURES = ("Right inner eye", "Right outer eye", "Left inner eye", "Left outer eye", "Nose tip", "Right mouth corner",
            "Left mouth corner", "Upper lip", "Lower lip", "Chin")
WIDE = 180          # pixels between the pupils while measuring


def features(image, pair):
    """The other points of a face whose pupils are known: ({name: (normalized point, confidence 0..1)}, {name: why it is missing})."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage as nd
    if __package__:
        from . import face_paint, live_eyes
    else:
        import face_paint
        import live_eyes
    a, b = (np.array(pair[k]) for k in ("Right pupil", "Left pupil"))
    size = int(np.clip(WIDE/np.hypot(*(b-a)), 200, 3000))
    img = image.convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)
    alpha = np.asarray(img.getchannel("A")) > 127
    flat = Image.new("RGBA", img.size, (128, 128, 128, 255))
    flat.alpha_composite(img)
    rgb = np.asarray(flat.convert("RGB"))
    a, b = a*size-.5, b*size-.5
    d, middle = float(np.hypot(*(b-a))), (a+b)/2
    found, missing = {}, {}
    norm = lambda x, y: [float((x+.5)/size), float((y+.5)/size)]

    # Skin: the colour below the middle between the eyes. A mark is what differs from the skin around it.
    tone = face_paint.lab(rgb)
    at = lambda u, v: (slice(max(0, int(middle[1]+v[0]*d)), max(0, int(middle[1]+v[1]*d))),
                       slice(max(0, int(middle[0]+u[0]*d)), max(0, int(middle[0]+u[1]*d))))
    patch = tone[at((-.3, .3), (.3, .75))].reshape(-1, 3)
    pale = len(patch) > 0 and np.hypot(*np.median(patch, axis=0)[1:]) < 12
    # Eye corners: where the lids meet. Hair over a corner or an eye without white on both sides leaves them out.
    for side, pupil in (("Right", a), ("Left", b)):
        inward = 1 if side == "Right" else -1
        names = side+" inner eye", side+" outer eye"
        try:
            shape = live_eyes.measure(rgb, pupil, d)
        except ValueError as exc:
            missing.update({k: "the eye opening is not clear: "+str(exc).split(". Pass")[0] for k in names})
            continue
        ends = [shape["corner_a"], shape["corner_b"]][::-inward]
        reach = [abs(e[0]-pupil[0])/d for e in ends]
        # The white is told from the skin by its lack of colour.
        if pale or max(reach) > .42 or min(reach) < .12:
            missing.update({k: "the skin is as pale as the white of the eye" if pale else "hair or lashes cover a corner of the eye" for k in names})
            continue
        for name, (x, y) in zip(names, ends):
            found[name] = norm(x, y), .6

    rest = [k for k in FEATURES if "eye" not in k]
    if len(patch) < 100:
        return found, {**missing, **{k: "the face runs out of the picture" for k in rest}}
    skin = np.median(patch, axis=0)
    near = np.hypot((tone[..., 0]-skin[0])*.6, np.hypot(tone[..., 1]-skin[1], tone[..., 2]-skin[2]))
    if np.median(np.abs(patch-skin).sum(1)) > 14:
        return found, {**missing, **{k: "no even skin between the eyes and the mouth" for k in rest}}
    ground = alpha & (near < 13)
    part, _ = nd.label(ground)
    inside = part[at((-.3, .3), (.3, .75))]
    face = part == np.bincount(inside[inside > 0]).argmax()
    whole = nd.binary_fill_holes(nd.binary_closing(face, iterations=2))
    marks = whole & ~face
    part, n = nd.label(nd.binary_dilation(marks, iterations=1) & whole)
    rows = []
    for i, box in enumerate(nd.find_objects(part), 1):
        blob = part[box] == i
        y, x = np.nonzero(blob)
        y, x = y+box[0].start, x+box[1].start
        rows.append(dict(x=x, y=y, wide=np.ptp(x)/d, high=np.ptp(y)/d, u=(x.mean()-middle[0])/d, v=(y.mean()-middle[1])/d,
                         strength=float(np.quantile(near[y, x], .8))))

    mouths = [r for r in rows if .15 < r["wide"] < .75 and r["high"] < .8*r["wide"] and .55 < r["v"] < 1.5 and abs(r["u"]) < .4]
    mouth = max(mouths, key=lambda r: r["wide"]*min(r["strength"], 40), default=None)
    if mouth is None or any(r is not mouth and r["wide"] > .6*mouth["wide"] and abs(r["v"]-mouth["v"]) > .2 for r in mouths):
        why = "no mouth line stands out from the skin" if mouth is None else "more than one line could be the mouth"
        missing.update({k: why for k in rest if k != "Nose tip"})
    else:
        x, y = mouth["x"], mouth["y"]
        sure = float(np.clip(mouth["strength"]/40, .3, .8))
        for name, end in (("Right mouth corner", x.min()), ("Left mouth corner", x.max())):
            found[name] = norm(end, np.median(y[np.abs(x-end) <= 1])), sure
        mid = np.abs(x-(x.min()+x.max())/2) <= .02*d+1
        found["Upper lip"], found["Lower lip"] = (norm((x.min()+x.max())/2, v) for v in (y[mid].min(), y[mid].max()))
        found["Upper lip"], found["Lower lip"] = (found["Upper lip"], sure), (found["Lower lip"], sure)

        # Chin: the lowest end of the skin under the mouth, if the skin goes on in shade below it or the figure ends there.
        ends = []
        for c in range(int((x.min()+x.max())/2-.3*d), int((x.min()+x.max())/2+.3*d)+1):
            if 0 <= c < size:
                column = whole[y.max()+1:, c]
                stop = int(np.argmin(column)) if not column.all() else -1
                if stop > 0:
                    ends.append((y.max()+stop, c))
        low = max(ends, default=None)
        if low is None or not .2*d < low[0]-y.max() < 1.1*d:
            missing["Chin"] = "no edge between chin and neck"
        else:
            line = [c for r, c in ends if r >= low[0]-.01*d]
            r, c = low[0], int(np.median(line))
            under = tone[min(size-1, r+int(.05*d)):r+int(.12*d)+1, c]
            behind = alpha[min(size-1, r+int(.05*d)):r+int(.12*d)+1, c]
            turn = lambda t: np.arctan2(t[2], t[1])
            t = np.median(under, axis=0) if len(under) else skin
            shade = np.hypot(*t[1:]) > .5*np.hypot(*skin[1:]) and abs(np.angle(np.exp(1j*(turn(t)-turn(skin))))) < .5
            if len(under) and behind.any() and not shade:
                missing["Chin"] = "something else covers the end of the chin"
            else:
                found["Chin"] = norm(c, r), .6

    top = mouth["v"]-.15 if mouth and "Upper lip" in found else .8
    noses = [r for r in rows if r["wide"] < .2 and r["high"] < .25 and .25 < r["v"] < top and abs(r["u"]) < .3]
    if len(noses) == 1:
        found["Nose tip"] = norm(noses[0]["x"].mean(), noses[0]["y"].mean()), .4
    else:
        missing["Nose tip"] = "no single mark where the nose is" if noses else "no nose is drawn that stands out from the skin"
    return found, missing


def head_picture(directory, profile):
    """The front crop of a checked head pack: (picture, source_box_xywh, source_pixels, sha256 of the crop)."""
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
    if side < 128:
        return None, row["source_box_xywh"], (w, h), row["sha256"]
    with Image.open(io.BytesIO(data), formats=["PNG"]) as pic:
        if list(pic.size) != row["pixels"] or not 256 <= pic.width == pic.height <= 4096:
            raise ValueError("Unexpected head image dimensions")
        pic.load()
        return pic.copy(), row["source_box_xywh"], (w, h), row["sha256"]


def propose(directory, profile):
    """Return a fresh full-frame profile and the names added. Existing points take priority."""
    pic, (x, y, side, _), (w, h), _ = head_picture(directory, profile)
    result = copy.deepcopy(profile)
    points = result["views"]["front"]["landmarks"]
    names = ("Right pupil", "Left pupil")
    if pic is None or all(k in points for k in names):
        return result, []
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


def suggest(directory, profile):
    """Everything found and everything missing, in the frame of the whole picture. Marked pupils are used, not proposed again."""
    pic, (x, y, side, _), (w, h), digest = head_picture(directory, profile)
    marks = profile["views"]["front"]["landmarks"]
    full = lambda p: [(x+p[0]*side)/w, (y+p[1]*side)/h]
    out = dict(schema=1, identity=profile["identity"], view="front", picture_sha256=digest, proposed={}, missing={})
    names = ("Right pupil", "Left pupil")
    if pic is None:
        out["missing"] = {k: "the head is too small in the picture" for k in names+FEATURES}
        return out
    if all(k in marks for k in names):
        pair = {k: [(marks[k][0]*w-x)/side, (marks[k][1]*h-y)/side] for k in names}
        if not all(0 < t < 1 for p in pair.values() for t in p):
            raise ValueError("The marked pupils lie outside the head picture")
    else:
        pair = pupil_pair(pic)
        for k, p in pair.items():
            out["proposed"][k] = dict(point=full(p), confidence=.7)
        if not pair:
            why = "no two matching eyes with white beside a dark iris: turned too far, covered or closed"
            out["missing"] = {k: why for k in names+FEATURES}
            return out
    found, missing = features(pic, pair)
    for k, (p, sure) in found.items():
        point = full(p)
        if all(0 <= t <= 1 for t in point):
            out["proposed"][k] = dict(point=point, confidence=round(sure, 2))
        else:
            missing[k] = "outside the picture"
    out["missing"].update({k: v for k, v in missing.items() if k in FEATURES})
    return out


def score(plan, profile):
    """Proposals against the reviewed marks. Distances are shares of the distance between the pupils."""
    if plan.get("schema") != 1 or plan.get("identity") != profile.get("identity"):
        raise ValueError("These suggestions belong to another character")
    view = profile["views"][plan["view"]]
    marks, (w, h) = view["landmarks"], view["pixels"]
    if not all(k in marks for k in ("Right pupil", "Left pupil")):
        raise ValueError("Mark both pupils first")
    far = lambda a, b: math.hypot((a[0]-b[0])*w, (a[1]-b[1])*h)
    d = far(marks["Right pupil"], marks["Left pupil"])
    if d <= 0:
        raise ValueError("Both pupils are at the same place")
    rows = {k: dict(proposed=v["point"], confidence=v["confidence"], reviewed=marks[k], off=round(far(v["point"], marks[k])/d, 4), reason="")
            for k, v in plan["proposed"].items() if k in marks}
    return dict(schema=1, compared=rows, not_marked_by_the_reviewer=[k for k in plan["proposed"] if k not in marks],
                missed={k: v for k, v in plan["missing"].items() if k in marks},
                worst=max((r["off"] for r in rows.values()), default=None))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("profile", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--all", action="store_true", help="Put every point into the new profile, not only the pupils")
    parser.add_argument("--score", type=Path, metavar="SUGGESTIONS")
    args = parser.parse_args()
    profile = json.loads(args.profile.read_bytes())
    if args.score:
        result = score(json.loads(args.score.read_bytes()), profile)
        path = args.score.with_name(args.score.name.replace(".suggestions", "").removesuffix(".json")+".corrections.json")
        with path.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
        for k, r in result["compared"].items():
            print(f"{k:20} {100*r['off']:5.1f} % of the eye distance off")
        print("missed:", ", ".join(result["missed"]) or "none", "- proposed but not marked:", ", ".join(result["not_marked_by_the_reviewer"]) or "none")
        return
    if not args.directory or not args.output:
        parser.error("Name the head directory, the profile and a new file")
    result, added = propose(args.directory, profile)
    try:
        plan = suggest(args.directory, profile)
    except ImportError as exc:
        print("Only the pupils were looked for:", exc)
        plan = None
    if plan and args.all:
        points = result["views"]["front"]["landmarks"]
        for k, v in plan["proposed"].items():
            if k not in points and ("pupil" not in k or k in added):
                points[k] = v["point"]
                added.append(k)
    if plan:
        for k, why in plan["missing"].items():
            print(f"{k}: {why}")
    if not added:
        print("No reliable additional pair. Original profile unchanged. No file written.")
        return
    with args.output.open("x", encoding="utf-8") as f:
        f.write(json.dumps(result, indent=2, allow_nan=False))
    if plan:
        with args.output.with_suffix(".suggestions.json").open("x", encoding="utf-8") as f:
            json.dump(plan, f, indent=2, allow_nan=False)
    print("Review in the reference editor with Load edits — " + ", ".join(added))


if __name__ == "__main__":
    main()
