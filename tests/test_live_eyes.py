import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

if not importlib.util.find_spec("numpy"):
    raise unittest.SkipTest("Requires NumPy")

import numpy as np
from PIL import Image

HAVE = importlib.util.find_spec("scipy")
ROOT = Path(__file__).parent.parent
if HAVE:
    from tools import face_paint, live_eyes, refine
    spec = importlib.util.spec_from_file_location("face_asset", Path(__file__).parent/"fake"/"face_asset.py")
    fake = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fake)


class Glb:
    """Just enough of a reader for files with several meshes."""
    def __init__(self, blob):
        import struct
        n = struct.unpack_from("<I", blob, 12)[0]
        self.doc, self.bin = json.loads(blob[20:20+n]), blob[28+n:]

    def read(self, i):
        a = self.doc["accessors"][i]
        v = self.doc["bufferViews"][a["bufferView"]]
        kind = {5126: "<f4", 5125: "<u4", 5123: "<u2", 5121: "u1"}[a["componentType"]]
        cols = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[a["type"]]
        return np.frombuffer(self.bin, kind, a["count"]*cols, v["byteOffset"]).reshape(-1, cols)

    def mesh(self, name):
        return next(m for m in self.doc["meshes"] if m.get("name") == name)["primitives"][0]


@unittest.skipUnless(HAVE, "Requires SciPy")
class LiveEyes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = tempfile.TemporaryDirectory()
        cls.addClassCleanup(d.cleanup)
        cls.root = Path(d.name)
        cls.asset = fake.write(cls.root/"asset")
        face_paint.run(cls.asset, cls.root/"paint", size=2048)
        cls.done = cls.call(cls.asset, cls.root/"paint", cls.root/"eyes")
        cls.report = json.loads((cls.root/"eyes"/"report.json").read_text())
        cls.old = refine.Model((cls.root/"paint"/"face-preview.glb").read_bytes())
        cls.new = Glb((cls.root/"eyes"/"eyes-preview.glb").read_bytes())

    @classmethod
    def call(cls, *args):
        return subprocess.run([sys.executable, str(ROOT/"tools"/"live_eyes.py"), *map(str, args)], capture_output=True, text=True)

    def test_opening_is_measured_on_the_picture(self):
        self.assertEqual(self.done.returncode, 0, self.done.stderr)
        shapes = json.loads((self.root/"eyes"/"eyes.json").read_text())
        box = json.loads((self.root/"paint"/"detail.json").read_text())["align"]["box"]
        for side, mark in (("R", "Right pupil"), ("L", "Left pupil")):
            x, y = np.array(fake.MARKS[mark])-box[:2]
            s = shapes[side]
            np.testing.assert_allclose([s["corner_a"][0], s["corner_b"][0]], [x-16, x+16], atol=3.5)
            top, low = live_eyes.edge(s, [.5], "upper")[0, 1], live_eyes.edge(s, [.5], "lower")[0, 1]
            np.testing.assert_allclose([top, low], [y-5, y+9], atol=3.5)
            np.testing.assert_allclose(s["iris"][:2], [x, y], atol=2.5)
            self.assertAlmostEqual(s["iris"][2], 7, delta=2)

    def test_lids_close_and_never_touch_the_ball(self):
        self.assertFalse(self.report["visual_approval"])
        for name, e in self.report["eyes"].items():
            with self.subTest(name):
                self.assertGreater(e["smallest_clearance_mm"], .1)
                self.assertLess(e["corner_travel_mm"], .01)
                shown = [e["ball_pixels"][str(b)]["opening"] for b in (0, .25, .5, .75, 1)]
                self.assertGreater(shown[0], 2000)
                self.assertTrue(all(a > b for a, b in zip(shown, shown[1:])), shown)
                self.assertEqual(e["ball_pixels"]["1"], dict(opening=0, minus_35=0, plus_35=0))

    def test_the_ball_shows_the_picture_itself(self):
        # Iris, pupil and white keep the place, size and colour they have in the picture, eyes at rest.
        with Image.open(self.root/"paint"/"face-only.png") as im:
            rgb = np.asarray(im.convert("RGB"))
        shapes = json.loads((self.root/"eyes"/"eyes.json").read_text())
        images = self.new.doc["images"]
        import io
        for name, side in (("RightEye", "R"), ("LeftEye", "L")):
            material = next(m for m in self.new.doc["materials"] if m.get("name") == name+"ball")
            view = self.new.doc["bufferViews"][images[self.new.doc["textures"][material["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]]["bufferView"]]
            ball = np.asarray(Image.open(io.BytesIO(self.new.bin[view["byteOffset"]:view["byteOffset"]+view["byteLength"]]))).astype(float)
            x, y, r = shapes[side]["iris"]
            middle = ball[506:518, 506:518].mean((0, 1))
            np.testing.assert_allclose(middle, rgb[round(y)-1:round(y)+2, round(x)-1:round(x)+2].mean((0, 1)), atol=22)
            across = ball[505:519].mean(0)
            gold = np.flatnonzero(across[:, 0]-across[:, 2] > 90)
            angle = (gold.max()-gold.min())/1024*np.pi
            radius = self.report["eyes"][name]["radius_mm"]/1000
            self.assertAlmostEqual(angle*radius*fake.SCALE, 14, delta=4)
            np.testing.assert_allclose(self.new.doc["materials"][-1]["pbrMetallicRoughness"]["metallicFactor"], 0)

    def test_an_eye_half_under_hair_is_completed_from_the_other(self):
        picture = fake.picture(fringe=False)
        d = fake.D
        shapes = {k: live_eyes.measure(picture, np.array(fake.MARKS[m], float), d) for k, m in (("R", "Right pupil"), ("L", "Left pupil"))}
        self.assertIsNone(live_eyes.whole(picture, shapes, d)[2])
        hidden = picture.copy()
        x, y = fake.MARKS["Right pupil"]
        hidden[y-22:y+16, x-26:x-6] = fake.SKIN
        broken = dict(shapes, R=dict(shapes["R"], upper=[-15., 0], lower=[4., 0]))
        out, done, which = live_eyes.whole(hidden, broken, d)
        self.assertEqual(which, "R")
        for key in ("corner_a", "corner_b"):
            np.testing.assert_allclose(done["R"][key], shapes["R"][key], atol=2.5)
        before, after = (np.abs(a[y-12:y+12, x-22:x+22].astype(float)-picture[y-12:y+12, x-22:x+22]).mean() for a in (hidden, out))
        self.assertLess(after, .35*before)
        self.assertTrue(np.array_equal(out[:, x+30:], hidden[:, x+30:]))
        near = live_eyes.whole(hidden, broken, d, .7)[1]["R"]
        self.assertGreater(near["corner_a"][0], done["R"]["corner_a"][0]+3)
        live_eyes.check_shape(near, d)

    def test_sides_are_independent(self):
        prim = self.new.mesh("Lids")
        xyz = self.new.read(prim["attributes"]["POSITION"])
        names = next(m for m in self.new.doc["meshes"] if m.get("name") == "Lids")["extras"]["targetNames"]
        self.assertEqual(names, ["blink_L", "blink_R", "brows_up", "smile_L", "smile_R"])
        middle = (fake.MID+6-fake.W/2)/fake.SCALE
        for name, target in zip(names[:2], prim["targets"]):
            moved = np.linalg.norm(self.new.read(target["POSITION"]), axis=1) > 1e-7
            self.assertGreater(moved.sum(), 100)
            # The character's left is the picture's right.
            self.assertTrue(((xyz[moved, 0] > middle) == (name == "blink_L")).all())

    def test_body_only_loses_the_cut_triangles(self):
        body = self.new.doc["meshes"][0]["primitives"][0]
        for name, i in self.old.attrs.items():
            acc = self.old.doc["accessors"][i]
            np.testing.assert_array_equal(self.old.read(i, acc["type"], (acc["componentType"],)), self.new.read(body["attributes"][name]))
        left = {tuple(t) for t in self.new.read(body["indices"]).reshape(-1, 3).tolist()}
        before = {tuple(t) for t in self.old.faces.tolist()}
        self.assertTrue(left < before)
        self.assertEqual(len(before)-len(left), sum(e["triangles_cut"] for e in self.report["eyes"].values()))
        self.assertEqual(self.new.doc["animations"][:-1], self.old.doc["animations"])

    def test_the_face_clip_blinks_each_eye_alone_and_ends_neutral(self):
        clip = self.new.doc["animations"][-1]
        nodes = self.new.doc["nodes"]
        moved = {(nodes[c["target"]["node"]]["name"], c["target"]["path"]): self.new.read(clip["samplers"][c["sampler"]]["output"]) for c in clip["channels"]}
        self.assertEqual(clip["name"], "face-check")
        self.assertEqual(set(moved), {("Lids", "weights"), ("Body", "weights"), ("LeftEye", "rotation"), ("RightEye", "rotation")})
        both = moved["Lids", "weights"].reshape(-1, 5)
        np.testing.assert_array_equal(both[:, 2:], moved["Body", "weights"].reshape(-1, 3))
        lids = both[:, :2].tolist()
        for shape in ([0, 0], [1, 0], [0, 1], [1, 1]):
            self.assertIn(shape, lids)
        for values in moved.values():
            n = 1 if values.shape[1] == 4 else 5 if len(values) == len(both)*5 else 3
            np.testing.assert_allclose(values[:n], values[-n:], atol=1e-6)

    def test_brows_and_smile_push_skin_only(self):
        mesh = self.new.doc["meshes"][0]
        self.assertEqual(mesh["extras"]["targetNames"], ["brows_up", "smile_L", "smile_R"])
        xyz = self.new.read(mesh["primitives"][0]["attributes"]["POSITION"])
        shift = [self.new.read(t["POSITION"]) for t in mesh["primitives"][0]["targets"]]
        size = len(fake.sheet(fake.MID-140, fake.MID+140, fake.EYE-170, fake.EYE+190, 2, fake.head)[0])
        middle = (fake.MID+6-fake.W/2)/fake.SCALE
        for name, d in zip(mesh["extras"]["targetNames"], shift):
            with self.subTest(name):
                moved = np.linalg.norm(d, axis=1) > 5e-4
                self.assertGreater(moved.sum(), 50)
                self.assertGreater(d[moved, 1].min(), 0)                    # everything goes up
                self.assertLess(np.linalg.norm(d, axis=1).max(), .15*fake.D/fake.SCALE)
                self.assertFalse(moved[size:].any())                       # never the fringe
        self.assertGreater(xyz[np.linalg.norm(shift[1], axis=1) > 5e-4, 0].min(), middle-.003)
        self.assertLess(xyz[np.linalg.norm(shift[2], axis=1) > 5e-4, 0].max(), middle+.003)
        self.assertLessEqual(max(v["flipped"] for v in self.report["expressions"].values()), 2)

    def test_a_fold_is_noticed(self):
        from tools import expressions
        xyz = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
        faces = np.array([[0, 1, 2]])
        self.assertEqual(expressions.flips(xyz, xyz+[0, 0, 1], faces), 0)
        self.assertEqual(expressions.flips(xyz, xyz*[-1, 1, 1], faces), 1)
        self.assertEqual(expressions.flips(xyz, xyz*[.05, 1, 1], faces), 1)

    def test_skin_near_an_eye_follows_the_head_alone(self):
        model = refine.Model((self.root/"paint"/"face-preview.glb").read_bytes())
        n = len(model.xyz)
        joints, weights = np.zeros((n, 4), "u1"), np.zeros((n, 4), "<f4")
        joints[:, 1], weights[:, 0], weights[:, 1] = 1, .9, .1
        joints[::2, 0], weights[::2] = 1, [1, 0, 0, 0]                  # half of them do not know the head at all
        model.attrs["JOINTS_0"] = model.append_array(joints, "VEC4", 5121)
        model.attrs["WEIGHTS_0"] = model.append_array(weights, "VEC4", 5126)
        eye = model.xyz[len(model.xyz)//3].astype(float)
        new_joints, new, ids = live_eyes.settle(model, model.xyz.astype(float), [eye])
        far = np.linalg.norm(model.xyz-eye, axis=1)
        head = np.where(new_joints == 0, new, 0).sum(1)
        np.testing.assert_allclose(new.sum(1), 1, atol=1e-6)
        np.testing.assert_allclose(head[far < .043], 1, atol=1e-6)
        self.assertGreater((far < .043).sum(), 50)
        np.testing.assert_array_equal(new[far > .071], weights[far > .071])
        self.assertTrue((far[ids] < .071).all())

    def test_eye_bones_follow_the_head(self):
        doc = self.new.doc
        skin, = doc["skins"]
        names = [doc["nodes"][j]["name"] for j in skin["joints"]]
        self.assertEqual(names, ["Head", "Neck", "LeftEye", "RightEye"])
        world = live_eyes.globals_of(doc)
        inverse = self.new.read(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        skinning = [world[j]@inverse[i] for i, j in enumerate(skin["joints"])]
        for m in skinning[2:]:
            np.testing.assert_allclose(m, skinning[0], atol=1e-6)      # at rest an eye moves exactly as the head does
        for name in ("LeftEye", "RightEye"):
            prim = self.new.mesh(name+"ball")
            centre = np.linalg.inv(inverse[names.index(name)])[:3, 3]
            r = np.linalg.norm(self.new.read(prim["attributes"]["POSITION"])-centre, axis=1)
            self.assertLess(np.ptp(r), 1e-5)                           # it turns about its own middle
            self.assertEqual(set(self.new.read(prim["attributes"]["JOINTS_0"])[:, 0]), {names.index(name)})

    def test_refusals(self):
        out = self.root/"never"
        self.assertIn("new output", self.call(self.asset, self.root/"paint", self.root/"eyes").stderr)
        shapes = json.loads((self.root/"eyes"/"eyes.json").read_text())
        shapes["L"]["upper"], shapes["L"]["lower"] = shapes["L"]["lower"], shapes["L"]["upper"]
        (self.root/"bad.json").write_text(json.dumps(shapes))
        self.assertIn("reviewed --shapes", self.call(self.asset, self.root/"paint", out, "--shapes", self.root/"bad.json").stderr)
        plain = np.full((200, 200, 3), fake.SKIN, np.uint8)
        with self.assertRaisesRegex(ValueError, "white"):
            live_eyes.measure(plain, (100, 100), 60)
        self.assertFalse(out.exists())
