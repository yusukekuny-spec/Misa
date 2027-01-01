"""Tests for near-frontal pupil proposals. No private art is used."""
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest

try:
    import numpy as np
except ImportError:
    np = None

tool = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tools"/"suggest_landmarks.py"))


class PupilProposal(unittest.TestCase):
    def setUp(self):
        try:
            import numpy
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest("Optional Pillow and NumPy")
        self.image, self.draw = Image, ImageDraw

    def illustration(self, points=((159,208),(227,207))):
        img = self.image.new("RGB", (400,400), "#d9b085")
        brush = self.draw.Draw(img)
        for x,y in points:
            for w,h,color in [(17,9,"white"), (7,7,"#91600f"), (4,4,"black")]:
                brush.ellipse((x-w,y-h,x+w,y+h),fill=color)
        return img

    def test_anatomical_sides(self):
        pair = tool["pupil_pair"](self.illustration())
        for label,expected in [("Right pupil",159), ("Left pupil",227)]:
            self.assertAlmostEqual(pair[label][0]*400, expected+.5, delta=1.5)

    def test_weak_ambiguous_and_unpaired(self):
        for points in [[], [(159,208)], [(159,191),(227,213)], [(159,181),(227,181),(159,228),(227,228)]]:
            self.assertEqual(tool["pupil_pair"](self.illustration(points)), {})
        blank = self.illustration().convert("RGBA")
        blank.putalpha(0)
        self.assertEqual(tool["pupil_pair"](blank), {})

    def pack(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        path = root/"hero_front.png"
        self.illustration().save(path)
        row = dict(source_pixels=[800,1000], source_sha256="a"*64, source_box_xywh=[100,20,400,400],
                   file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),pixels=[400,400])
        meta = dict(identity="hero", total_height_m=1.85)
        (root/"head.json").write_text(json.dumps(dict(schema="misa-head-1",views=dict(front=row),**meta)))
        v = dict(pixels=row["source_pixels"], sha256=row["source_sha256"], landmarks={"Chin":[.35,.36]})
        return root, dict(schema=1,views=dict(front=v),coordinates="normalized image xy, origin top left", **meta)

    def test_mapped_to_original_manual_priority(self):
        root, profile = self.pack()
        manual = profile["views"]["front"]["landmarks"]
        manual["Left pupil"] = [.41,.227]
        updated, added = tool["propose"](root,profile)
        self.assertEqual(added, ["Right pupil"])
        self.assertNotIn("Right pupil", manual)
        points = updated["views"]["front"]["landmarks"]
        self.assertAlmostEqual(points["Right pupil"][0],259.5/800,delta=.002)
        self.assertAlmostEqual(points["Right pupil"][1],228.5/1000,delta=.002)
        self.assertEqual(points["Left pupil"], manual["Left pupil"])
        self.assertEqual(tool["propose"](root,updated), (updated,[]))
        manual["Left pupil"] = [.33,.26]
        self.assertEqual(tool["propose"](root,profile), (profile,[]))

    def test_stale_reference(self):
        root, profile = self.pack()
        with self.assertRaises(ValueError):
            tool["propose"](root,dict(profile,identity="another"))
        (root/"hero_front.png").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError,"changed"):
            tool["propose"](root,profile)


def person(size=600, turn=0., cover=None, mouth="closed", liner=False, freckle=False, collar=False, tilt=0.):
    """A drawn face and the true places of its points. turn: share of the eye distance everything moves sideways."""
    from PIL import Image, ImageDraw
    k = 3
    img = Image.new("RGBA", (size*k, size*k))
    d = ImageDraw.Draw(img)
    s = size*k/600
    el = lambda x, y, w, h, c: d.ellipse(((x-w)*s, (y-h)*s, (x+w)*s, (y+h)*s), fill=c)
    skin, shade = "#d9b085", "#b98a62"
    d.rectangle((250*s, 400*s, 350*s, 560*s), fill=shade)
    d.polygon([(x*s, y*s) for x, y in ((170, 200), (430, 200), (425, 360), (370, 430), (300, 470), (230, 430), (175, 360))], fill=skin)
    d.pieslice((160*s, 60*s, 440*s, 340*s), 180, 360, fill="#3a2838")
    m = 300+turn*60
    truth = {}
    for side, x in (("Right", m-55*(1-abs(turn)*.2)), ("Left", m+55*(1-abs(turn)*.2))):
        if liner:
            el(x, 295, 31, 17, "#181014")
        el(x, 296, 26, 13, "white")
        el(x, 296, 11, 11, "#91600f")
        el(x, 296, 6, 6, "black")
        truth[side+" pupil"] = x, 296
    if freckle:
        el(m-95, 335, 5, 5, "#a02050")
    if mouth == "open":
        el(m, 392, 30, 16, "#7a2f30")
        truth.update({"Upper lip": (m, 376), "Lower lip": (m, 408), "Right mouth corner": (m-30, 392), "Left mouth corner": (m+30, 392)})
    elif mouth:
        d.rectangle(((m-28)*s, 390*s, (m+28)*s, 394*s), fill="#7a2f30")
        truth.update({"Right mouth corner": (m-28, 392), "Left mouth corner": (m+28, 392)})
    if collar:
        d.rectangle((200*s, 440*s, 400*s, 600*s), fill="#203040")
    else:
        truth["Chin"] = 300, 470
    if cover:
        x = truth[cover+" pupil"][0]
        d.rectangle(((x-28)*s, 100*s, (x+28)*s, 420*s), fill="#3a2838")
    return img.resize((size, size), Image.Resampling.LANCZOS), {n: (x/600, y/600) for n, (x, y) in truth.items()}


class SmallHead(unittest.TestCase):
    def setUp(self):
        try:
            import scipy
            from tools import suggest_landmarks
        except ImportError:
            self.skipTest("Optional Pillow, NumPy and SciPy")
        self.tool = suggest_landmarks

    def small_head(self, brow=True, white="white", smile=False, size=1000):
        """A head that fills a third of the picture, with heavy brows close over the eyes, a shaded nose and a shaded lower lip."""
        from PIL import Image, ImageDraw
        k = 3
        img = Image.new("RGB", (1000*k, 1000*k), "#dcdce4")
        d = ImageDraw.Draw(img)
        el = lambda x, y, w, h, c: d.ellipse(((x-w)*k, (y-h)*k, (x+w)*k, (y+h)*k), fill=c)
        for x in (355, 645):
            el(x, 420, 22, 42, "#e0a878")
            el(x, 420, 8, 24, "#8a5030")
        el(500, 430, 140, 180, "#eab88c")
        d.pieslice((350*k, 230*k, 650*k, 480*k), 180, 360, fill="#3a2c28")
        d.rectangle((400*k, 330*k, 600*k, 420*k), fill="#eab88c")
        for x in (435, 565):
            if brow:
                d.rectangle(((x-32)*k, 362*k, (x+32)*k, 378*k), fill="#2c2420")
            el(x, 397, 27, 13, "#241a18")
            el(x, 400, 24, 11, white)
            el(x, 399, 11, 11, "#6a4430")
            el(x, 399, 6, 6, "#1a1010")
        el(500, 480, 22, 8, "#b87850")
        half = 62 if smile else 40
        d.rectangle(((500-half)*k, 516*k, (500+half)*k, 520*k), fill="#6a3428")
        el(500, 540, 20, 4, "#c48a62")
        out = Image.new("RGB", (1000, 1000), "#dcdce4")
        out.paste(img.resize((size, size), Image.Resampling.LANCZOS), ((1000-size)//2, 400-int(.4*size)))
        return out

    def test_small_eyes_under_heavy_brows(self):
        for size in (1000, 750):
            pair = self.tool.pupil_pair(self.small_head(size=size))
            for name, way in (("Right pupil", -1), ("Left pupil", 1)):
                self.assertAlmostEqual(pair[name][0], .5+way*.065*size/1000, delta=.005)
                self.assertAlmostEqual(pair[name][1], .399, delta=.005)

    def test_without_white_nothing_is_an_eye(self):
        self.assertEqual(self.tool.pupil_pair(self.small_head(white="#eab88c")), {})

    def test_a_shaded_nose_and_lip_are_no_mouth(self):
        for smile in (False, True):
            image = self.small_head(smile=smile)
            found, missing = self.tool.features(image, {"Right pupil": [.435, .399], "Left pupil": [.565, .399]})
            half = .062 if smile else .04
            self.assertAlmostEqual(found["Right mouth corner"][0][0], .5-half, delta=.008)
            self.assertAlmostEqual(found["Left mouth corner"][0][1], .518, delta=.008)
            self.assertAlmostEqual(found["Nose tip"][0][1], .48, delta=.01)


class OtherPoints(unittest.TestCase):
    """A front view, turned a little, one eye behind hair, one mark on a cheek, strong eyeliner, open mouth."""
    def setUp(self):
        try:
            import scipy
            from tools import suggest_landmarks
        except ImportError:
            self.skipTest("Optional Pillow, NumPy and SciPy")
        self.tool = suggest_landmarks

    def look(self, **kinds):
        image, truth = person(**kinds)
        pair = self.tool.pupil_pair(image)
        self.assertTrue(pair)
        found, missing = self.tool.features(image, pair)
        points = {**pair, **{k: v[0] for k, v in found.items()}}
        self.assertFalse(set(found) & set(missing))
        self.assertEqual(set(found) | set(missing), set(self.tool.FEATURES))
        d = truth["Left pupil"][0]-truth["Right pupil"][0]
        return points, missing, {k: float(np.hypot(points[k][0]-p[0], points[k][1]-p[1]))/d for k, p in truth.items() if k in points}, truth

    def test_faces(self):
        for kinds in ({}, dict(turn=.5), dict(freckle=True), dict(liner=True), dict(mouth="open")):
            with self.subTest(**kinds):
                points, missing, off, truth = self.look(**kinds)
                self.assertEqual(set(truth)-set(points), set())
                self.assertLess(max(off.values()), .05, off)

    def test_a_covered_eye_gives_no_points_at_all(self):
        for side in ("Right", "Left"):
            self.assertEqual(self.tool.pupil_pair(person(cover=side)[0]), {})

    def test_missing_points_say_why(self):
        points, missing, *_ = self.look(collar=True, mouth=None)
        self.assertNotIn("Chin", points)
        self.assertIn("mouth line", missing["Upper lip"])
        points, missing, *_ = self.look(collar=True)
        self.assertIn("covers the end of the chin", missing["Chin"])
        self.assertIn("nose", missing["Nose tip"])

    def pack(self, root, **kinds):
        image, truth = person(**kinds)
        image.save(root/"hero_front.png")
        row = dict(source_pixels=[1000, 1200], source_sha256="a"*64, source_box_xywh=[200, 100, 600, 600], file="hero_front.png",
                   sha256=hashlib.sha256((root/"hero_front.png").read_bytes()).hexdigest(), pixels=[600, 600])
        meta = dict(identity="hero", total_height_m=1.85)
        (root/"head.json").write_text(json.dumps(dict(schema="misa-head-1", views=dict(front=row), **meta)))
        profile = dict(schema=1, views=dict(front=dict(pixels=[1000, 1200], sha256="a"*64, landmarks={})),
                       coordinates="normalized image xy, origin top left", **meta)
        (root/"profile.json").write_text(json.dumps(profile))
        return profile, {k: [(200+600*x)/1000, (100+600*y)/1200] for k, (x, y) in truth.items()}

    def test_proposals_stay_apart_from_corrections(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            profile, truth = self.pack(root)
            call = [sys.executable, str(Path(__file__).resolve().parents[1]/"tools"/"suggest_landmarks.py")]
            subprocess.run([*call, d, str(root/"profile.json"), str(root/"few.json")], check=True, capture_output=True)
            few = json.loads((root/"few.json").read_text())["views"]["front"]["landmarks"]
            self.assertEqual(set(few), {"Right pupil", "Left pupil"})
            subprocess.run([*call, d, str(root/"profile.json"), str(root/"new.json"), "--all"], check=True, capture_output=True)
            new = json.loads((root/"new.json").read_text())
            plan = (root/"new.suggestions.json").read_bytes()
            self.assertIn("Chin", new["views"]["front"]["landmarks"])
            marks = new["views"]["front"]["landmarks"] = dict(truth)
            marks["Nose tip"] = [.5, .3]
            del marks["Left mouth corner"]
            (root/"reviewed.json").write_text(json.dumps(new))
            subprocess.run([*call, "--score", str(root/"new.suggestions.json"), str(root/"reviewed.json")], check=True, capture_output=True)
            self.assertEqual((root/"new.suggestions.json").read_bytes(), plan)
            result = json.loads((root/"new.corrections.json").read_text())
            self.assertIn("Left mouth corner", result["not_marked_by_the_reviewer"])
            self.assertIn("Nose tip", result["missed"])
            self.assertLess(result["worst"], .05)
            self.assertEqual(result["compared"]["Chin"]["reviewed"], truth["Chin"])
            with self.assertRaises(ValueError):
                self.tool.score(json.loads(plan), dict(profile, identity="other"))


def profile_picture(size=600, chin=True, lips=True, strand=False, flat=False):
    """A face from her left, looking to the left, and where its points are."""
    from PIL import Image, ImageDraw
    from scipy.interpolate import PchipInterpolator
    #  forehead, bridge, nose, under the nose, upper lip, mouth, lower lip, dent, chin, under it
    y = [150, 240, 300, 318, 340, 352, 364, 380, 405, 430]
    x = [205, 210, 160 if not flat else 206, 200, 184, 196, 190, 203, 200, 222]
    if not lips:
        x[4:7] = [201, 202, 203]
    r = np.arange(150, 431)
    edge = PchipInterpolator(y, x)(r)
    k = 3
    img = Image.new("RGB", (size*k, size*k), "#d0d0d0")
    d = ImageDraw.Draw(img)
    scale = lambda pts: [(a*k*size/600, b*k*size/600) for a, b in pts]
    d.ellipse([v*k*size/600 for v in (190, 50, 480, 330)], fill="#3a2838")
    d.polygon(scale([*zip(edge, r), (250, 442), (330, 420), (330, 150)]), fill="#d9b085")
    d.polygon(scale([(315, 300), (420, 300), (420, 600), (315, 600)] if chin else [(150, 390), (420, 390), (420, 600), (150, 600)]), fill="#d9b085" if chin else "#203040")
    if strand:
        d.polygon(scale([(150, 100), (215, 100), (190, 420), (140, 420)]), fill="#3a2838")
    return img.resize((size, size), Image.Resampling.LANCZOS), {"Nose tip": (160, 300), "Upper lip": (184, 340), "Lower lip": (190, 364), "Chin": (250, 442)}


class FromTheSide(OtherPoints):
    def look(self, turned=False, **kinds):
        image, truth = profile_picture(**kinds)
        tone = self.tool.lab(__import__("PIL.Image").Image.new("RGB", (1, 1), "#d9b085"))[0, 0]
        if turned:
            image, truth = image.transpose(0), {k: (600-x, y) for k, (x, y) in truth.items()}
        found, missing = self.tool.side_features(image, "right" if turned else "left", tone)
        self.assertEqual(set(found) | set(missing), set(self.tool.SIDE))
        return {k: np.hypot(p[0]*600-truth[k][0], p[1]*600-truth[k][1]) for k, (p, _) in found.items()}, missing

    def test_faces(self):
        for turned in (False, True):
            off, missing = self.look(turned)
            self.assertFalse(missing)
            self.assertLess(max(off.values()), 6, off)

    def test_a_covered_eye_gives_no_points_at_all(self):
        """Here: a strand over the whole outline."""
        self.assertEqual(self.look(strand=True)[0], {})
        self.assertEqual(self.look(flat=True)[0].keys()-{"Chin"}, set())

    def test_missing_points_say_why(self):
        off, missing = self.look(lips=False)
        self.assertEqual(set(missing), {"Upper lip", "Lower lip"})
        off, missing = self.look(chin=False)
        self.assertIn("Chin", missing)
        self.assertEqual(self.tool.side_features(profile_picture()[0], "left", None)[0], {})

    def test_proposals_stay_apart_from_corrections(self):
        plan = dict(schema=1, identity="a", view="left", proposed={"Nose tip": dict(point=[.27, .5], confidence=.7)}, missing={})
        row = dict(landmarks={"Right pupil": [.4, .4], "Left pupil": [.6, .4]}, pixels=[100, 100])
        profile = dict(identity="a", views=dict(front=row, left=dict(landmarks={"Nose tip": [.26, .5]}, pixels=[100, 100])))
        self.assertAlmostEqual(self.tool.score(plan, profile)["worst"], .05)


if __name__ == "__main__":
    unittest.main()
