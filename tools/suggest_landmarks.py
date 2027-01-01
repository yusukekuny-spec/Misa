"""Propose face points on a near-frontal head, and on her outline from the left and right. Review the output with Load edits.

python3 tools/suggest_landmarks.py HEAD_DIRECTORY PROFILE_JSON NEW_JSON [--all]
python3 tools/suggest_landmarks.py --score NEW.suggestions.json REVIEWED_PROFILE_JSON

The front view comes first. Bright eye whites and a dark iris are required.
Pupil proposals are image landmarks, not a gaze or pose estimate. NEW_JSON gets the pupils; with --all also eye corners,
nose, mouth and chin, and from the sides nose tip, lips and chin (NEW.left.suggestions.json, NEW.right.suggestions.json). NEW.suggestions.json keeps what was proposed, how sure it is, and why a point is missing. It is
never changed afterwards: --score compares it with the reviewed profile and writes the corrections beside it.
"""
import argparse
import copy
import hashlib
import io
import json
import math
from pathlib import Path


ZOOMS = (1, 1.2, 1.4, 1.6, 1.8, 2, 2.2, 2.4)


def pupil_pair(image):
    """Return normalized pupil points in anatomical order, or an empty dict if uncertain.

    One size of the picture is not enough: small eyes blur, and a brow or an ear can look like an eye at a single size.
    So the search runs at several sizes, and a place counts only if sizes agree and there is white beside the iris."""
    import numpy as np
    if min(image.size) < 128 or image.width != image.height:
        return {}
    image, width, groups = image.convert("RGBA"), image.width, []
    votes = {}                  # the best place at a size counts full, the others a quarter
    for middle in (.38, .46):
        for zoom in ZOOMS:
            side = int(width/zoom)
            if side < 128:
                continue
            left, top = (width-side)//2, int(np.clip(middle*width-side/2, 0, width-side))
            for rank, pair in enumerate(pairs_at_one_size(image.crop((left, top, left+side, top+side)))):
                found = np.array(pair)*side/width+[left/width, top/width]
                for group in groups:
                    if np.hypot(*(np.median(group, axis=0)-found).T).max() < .09*(found[1, 0]-found[0, 0]):
                        group.append(found)
                        votes[id(group)] += .25 if rank else 1
                        break
                else:
                    groups.append([found])
                    votes[id(groups[-1])] = .25 if rank else 1
    rated = []
    for group in groups:
        pair = np.median(group, axis=0)
        white = white_beside(image, pair) if len(group) > 1 else 0
        if white > .8:
            rated.append((white*votes[id(group)], white, len(group), pair))
    rated.sort(key=lambda r: -r[0])
    if not rated:
        return {}
    _, white, seen, best = rated[0]
    for _, other, times, pair in rated[1:]:
        # Spots inside one eye are no second face.
        if other > .85*white and times > .4*seen and np.hypot(*(pair-best).T).max() > .35*(best[1, 0]-best[0, 0]):
            return {}                       # two places are as good as each other
    return {name: [float(v) for v in point] for name, point in zip(("Right pupil", "Left pupil"), best)}


def white_beside(image, pair):
    """How much white lies on the four sides of two irises, 0 to 4: pale and with less colour than the skin below."""
    import numpy as np
    from PIL import Image
    span = float(np.hypot(*(pair[1]-pair[0])))
    # Only the surroundings of the eyes, 180 pixels from one to the other.
    side = max(8, int(2.4*span*image.width))
    left, top = (int(v) for v in pair.mean(axis=0)*image.width-side/2)
    part = image.crop((left, top, left+side, top+side))
    pair, size = (pair*image.width-[left, top])/side, 432
    flat = Image.new("RGBA", part.size, (128, 128, 128, 255))
    flat.alpha_composite(part)
    small = flat.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    skin = skin_tone(small, {"Right pupil": pair[0], "Left pupil": pair[1]})
    if skin is None:
        return 0
    tone = lab(small)
    colour, base = np.hypot(tone[..., 1], tone[..., 2]), max(1, np.hypot(*skin[1:]))
    total = 0
    for x, y in (pair*size).astype(int):
        for way in (-1, 1):
            run, runs = [], []
            for step in range(10, 80, 3):
                at = slice(max(0, y-5), y+6), slice(max(0, x+way*step-3), max(0, x+way*step+4))
                pale = 1-colour[at].mean()/base if tone[at].size and tone[at][..., 0].mean() > skin[0]-12 else 0
                if pale > .2:
                    run.append(pale)
                elif run:
                    runs, run = [*runs, run], []
            # White that goes on and on is the backdrop beside an ear, not an eye.
            total += max((max(r) for r in runs if len(r) < 15), default=0)
    return float(total)


def pairs_at_one_size(image):
    """Pairs of dark spots that could be pupils with the picture at 400 pixels, best first, as ((x, y), (x, y)) from 0 to 1."""
    import numpy as np
    from PIL import Image
    size = 400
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
    chosen = []
    for score, x, y, X, Y, _ in sorted(pairs, reverse=True):
        if score >= .38 and all(max(math.hypot(x-a, y-b), math.hypot(X-A, Y-B)) > .15*(X-x) for a, b, A, B in chosen):
            chosen.append((x, y, X, Y))
    return [(((x+.5)/size, (y+.5)/size), ((X+.5)/size, (Y+.5)/size)) for x, y, X, Y in chosen[:4]]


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

    mouths = [r for r in rows if .15 < r["wide"] < 1.05 and r["high"] < .8*r["wide"] and .55 < r["v"] < 1.5 and abs(r["u"]) < .4]
    # A shaded nose is as wide as a small mouth. With something below where a mouth can be, the upper mark is the nose.
    nose = [r for r in mouths if r["v"] < .78 and any(.12 < o["v"]-r["v"] and o["v"] > .8 and o["wide"] > .5*r["wide"] for o in mouths)]
    mouths = [r for r in mouths if not any(r is n for n in nose)]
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
    noses = nose if len(nose) == 1 else [r for r in rows if r["wide"] < .2 and r["high"] < .25 and .25 < r["v"] < top and abs(r["u"]) < .3]
    if len(noses) == 1:
        found["Nose tip"] = norm(noses[0]["x"].mean(), noses[0]["y"].mean()), .4
    else:
        missing["Nose tip"] = "no single mark where the nose is" if noses else "no nose is drawn that stands out from the skin"
    return found, missing


SIDE = ("Nose tip", "Upper lip", "Lower lip", "Chin")


def skin_tone(image, pair):
    """Lab colour of the face below the eyes in the front picture."""
    import numpy as np
    a, b = (np.array(pair[k]) for k in ("Right pupil", "Left pupil"))
    d, size = np.linalg.norm(a-b), image.width
    if d*size < 8:
        return None
    out = []
    for middle in (a, b):
        x, y = (middle+[0, .42*d])*size
        r = max(1, int(.08*d*size))
        out.append(np.asarray(lab(image))[int(y)-r:int(y)+r+1, int(x)-r:int(x)+r+1].reshape(-1, 3))
    out = np.concatenate(out)
    return np.median(out, axis=0) if len(out) else None


def lab(image):
    """CIE Lab of an sRGB picture."""
    import numpy as np
    c = np.asarray(image.convert("RGB"), float)/255
    c = np.where(c <= .04045, c/12.92, ((c+.055)/1.055)**2.4)
    xyz = c@np.array([[.4124, .2126, .0193], [.3576, .7152, .1192], [.1805, .0722, .9505]])/[.9505, 1, 1.089]
    f = np.where(xyz > .008856, np.cbrt(xyz), 7.787*xyz+16/116)
    return np.stack((116*f[..., 1]-16, 500*(f[..., 0]-f[..., 1]), 200*(f[..., 1]-f[..., 2])), -1)


def side_features(image, view, tone):
    """Points on the outline of a face seen exactly from her left or right: ({name: (normalized point, confidence)}, {name: why not}).

    Nose tip and lips are where the outline stands out furthest. That spot belongs to this direction of view: turned a
    little, another place of the skin takes its part, so do not treat it as one fixed point of the mesh. The chin is
    where the outline turns under the jaw, as in the front view."""
    import numpy as np
    from scipy.ndimage import gaussian_filter1d, label
    lost = lambda why, names=SIDE: ({}, {k: why for k in names})
    size = image.width
    if size < 256 or image.height != size:
        return lost("the head is too small in the picture")
    if tone is None:
        return lost("the skin colour is not known; the front view needs both pupils")
    pic = image.convert("RGBA")
    if view == "right":                                          # she looks to the left from here on
        pic = pic.transpose(0)
    alpha, colour = np.asarray(pic)[..., 3], lab(pic)
    if alpha.min() > 250:                                        # a flat background
        edge = np.concatenate((colour[0], colour[-1], colour[:, 0]))
        back = np.median(edge, axis=0)
        solid = np.linalg.norm(colour-back, axis=2) > 9
    else:
        solid = alpha > 127
    parts, count = label(solid)
    if not count:
        return lost("nothing in the picture")
    solid = parts == np.bincount(parts[parts > 0]).argmax()
    rows = np.flatnonzero(solid.any(1))
    edge = np.full(size, np.nan)
    edge[rows] = solid[rows].argmax(1)
    # Which rows have skin just behind the outline? Light changes how bright it is, less its hue.
    skin = np.zeros(size, bool)
    turn = np.arctan2(tone[2], tone[1])
    for r in rows:
        x = int(edge[r])
        c = np.median(colour[r, x+max(2, size//170):x+max(5, size//60)], axis=0)
        far = abs(np.angle(np.exp(1j*(np.arctan2(c[2], c[1])-turn))))
        skin[r] = np.hypot(*c[1:]) > .45*np.hypot(*tone[1:]) and far < .75 and c[0] > .4*tone[0]
    runs, count = label(np.convolve(skin, np.ones(1+2*(size//80)), "same") > 0)
    if not count:
        return lost("no bare skin along the outline")
    # The run with the nose: the one that stands out furthest and then goes back on both sides.
    x = gaussian_filter1d(np.interp(np.arange(size), rows, edge[rows]), size/250)
    best = None
    for i in range(1, count+1):
        r = np.flatnonzero((runs == i) & np.isfinite(edge))
        if len(r) < .18*size:
            continue
        # A hanging strand is a jump of the outline, not a slope: stay between jumps.
        cuts = np.flatnonzero(np.abs(np.diff(edge[r])) > .05*size)
        for piece in np.split(r, cuts+1):
            if len(piece) < .15*size:
                continue
            tip = [k for k in range(piece[0]+int(.03*size), piece[-1]-int(.08*size)) if x[k] <= x[max(0, k-size//20):k+size//20+1].min()+1e-9]
            for k in tip:
                up, down = x[max(piece[0], k-size//7):k].max()-x[k], x[k:k+size//9].max()-x[k]
                if min(up, down) > .025*size and (best is None or up+down > best[0]):
                    best = (up+down, k, piece)
    if best is None:
        return lost("no nose stands out from the outline: covered, or not seen from the side")
    _, nose, piece = best
    size_of = lambda k: [float((size-1-x[k] if view == "right" else x[k])+.5)/size, float(k+.5)/size]
    found, missing = {"Nose tip": (size_of(nose), .7)}, {}
    # Below it the outline goes back under the nose, then lips and chin stand out one after the other.
    line = x[nose:piece[-1]+1]
    # Under the jaw it goes back for good; the notches at the lips come forward again.
    reach, after = int(.03*size), int(.12*size)
    under = next((k for k in range(int(.08*size), len(line)-reach) if line[k+reach]-line[k] > .035*size
                  and line[k+reach:k+after].min() > line[k]+.03*size), None)
    # Take away the slope of the face, so that a receding chin still counts.
    end = under or len(line)-1
    fall = (line[end]-line[0])/end
    line = line[:end+1]
    limit = .0016*size
    level = line-fall*np.arange(len(line))
    bumps, low, high, going = [], 0, 0, "back"
    for k in range(1, len(level)):
        if going == "back":
            if level[k] > level[high]:
                high = k
            elif level[high]-level[k] > limit:
                going, low = "out", k
        else:
            if level[k] < level[low]:
                low = k
            elif level[k]-level[low] > limit:
                bumps.append(low)
                going, high = "back", k
    if under is None:
        missing["Chin"] = "the outline does not turn under the jaw"
    else:
        # Its lowest place: follow the underside away from the outline until it rises again or meets the neck.
        r = nose+under
        lowest = (r, x[r])
        for c in range(int(x[r])+1, min(size, int(x[r]+.12*size))):
            column = solid[r-size//50:, c]
            end = r-size//50+(int(np.argmin(column)) if not column.all() else size)
            if end > lowest[0]+.03*size or end < lowest[0]-.004*size:
                break
            if end >= lowest[0]:
                lowest = (end, c)
        found["Chin"] = [((size-1-lowest[1] if view == "right" else lowest[1])+.5)/size, lowest[0]/size], .5
    bumps = [b for b in bumps if .035*size < b < end-.01*size]
    if len(bumps) in (2, 3) and under is not None and not (.27 < bumps[0]/(lowest[0]-nose) < .52 and .42 < bumps[1]/(lowest[0]-nose) < .75):
        return lost("what stands out along the outline does not sit like nose, lips and chin")
    if len(bumps) in (2, 3):
        found["Upper lip"], found["Lower lip"] = (size_of(nose+bumps[0]), .6), (size_of(nose+bumps[1]), .6)
    else:
        missing.update({k: "the outline does not show two separate lips" for k in ("Upper lip", "Lower lip")})
    return found, missing


def head_picture(directory, profile, view="front"):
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
    for name, one in manifest["views"].items():
        ref = profile["views"][name]
        if one["source_sha256"] != ref["sha256"] or one["source_pixels"] != ref["pixels"]:
            raise ValueError("Source changed for " + name)
    if view not in manifest["views"]:
        raise ValueError("The head pack has no view from the "+view)
    row = manifest["views"][view]
    # Only read a sibling PNG. A manifest cannot supply an arbitrary path.
    file = row["file"]
    if Path(file).name != file or not file.endswith("_"+view+".png"):
        raise ValueError("Invalid image name")
    path = directory / file
    if path.is_symlink() or path.stat().st_size > 80 << 20:
        raise ValueError("Expected a local head image under 80 MiB")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError("The head crop changed")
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


def from_the_side(directory, profile, view):
    """Like suggest() for the pictures of her left and right. The skin colour comes from the front view."""
    front, (x, y, side, _), (w, h), _ = head_picture(directory, profile)
    marks = profile["views"]["front"]["landmarks"]
    names = ("Right pupil", "Left pupil")
    pair = {k: [(marks[k][0]*w-x)/side, (marks[k][1]*h-y)/side] for k in names if k in marks}
    if len(pair) < 2:
        pair = pupil_pair(front) if front is not None else {}
    tone = skin_tone(front, pair) if pair and front is not None else None
    pic, (x, y, side, _), (w, h), digest = head_picture(directory, profile, view)
    found, missing = side_features(pic, view, tone) if pic is not None else ({}, {k: "the head is too small in the picture" for k in SIDE})
    out = dict(schema=1, identity=profile["identity"], view=view, picture_sha256=digest, proposed={}, missing=missing)
    for k, (p, sure) in found.items():
        out["proposed"][k] = dict(point=[(x+p[0]*side)/w, (y+p[1]*side)/h], confidence=sure)
    return out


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
    # From the side the eye distance cannot be seen; the pictures show her equally large.
    front = profile["views"]["front"]
    if not all(k in front["landmarks"] for k in ("Right pupil", "Left pupil")):
        raise ValueError("Mark both pupils first")
    far = lambda a, b, w=w, h=h: math.hypot((a[0]-b[0])*w, (a[1]-b[1])*h)
    d = far(front["landmarks"]["Right pupil"], front["landmarks"]["Left pupil"], *front["pixels"])*h/front["pixels"][1]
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
    sides = {}
    if plan and args.all:
        for view in ("left", "right"):
            if view in result["views"]:
                sides[view] = from_the_side(args.directory, profile, view)
                points = result["views"][view].setdefault("landmarks", {})
                for k, v in sides[view]["proposed"].items():
                    if k not in points and all(0 <= t <= 1 for t in v["point"]):
                        points[k] = v["point"]
                        added.append(k+" from her "+view)
    for name, one in {"": plan or {"missing": {}}, **sides}.items():
        for k, why in one["missing"].items():
            print(f"{k}{' from her '+name if name else ''}: {why}")
    if not added:
        print("No reliable additional pair. Original profile unchanged. No file written.")
        return
    with args.output.open("x", encoding="utf-8") as f:
        f.write(json.dumps(result, indent=2, allow_nan=False))
    if plan:
        with args.output.with_suffix(".suggestions.json").open("x", encoding="utf-8") as f:
            json.dump(plan, f, indent=2, allow_nan=False)
    for view, one in sides.items():
        with args.output.with_suffix("."+view+".suggestions.json").open("x", encoding="utf-8") as f:
            json.dump(one, f, indent=2, allow_nan=False)
    print("Review in the reference editor with Load edits — " + ", ".join(added))


if __name__ == "__main__":
    main()
