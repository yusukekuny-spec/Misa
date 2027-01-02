import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

if not importlib.util.find_spec("numpy"):
    raise unittest.SkipTest("Requires NumPy")

import numpy as np
from PIL import Image

HAVE = importlib.util.find_spec("scipy")
if HAVE:
    from tools import face_paint, face_probe, normal_rebuild, refine
    spec = importlib.util.spec_from_file_location("face_asset", Path(__file__).parent/"fake"/"face_asset.py")
    fake = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fake)


def temp(case):
    d = tempfile.TemporaryDirectory()
    case.addCleanup(d.cleanup) if isinstance(case, unittest.TestCase) else case.addClassCleanup(d.cleanup)
    return Path(d.name)


@unittest.skipUnless(HAVE, "Requires SciPy")
class OlderAssets(unittest.TestCase):
    """Characters made by earlier versions: a hair clip on the fringe, no recorded input hashes, an outline that fits less."""

    def test_clip_stays_and_missing_hashes_are_told(self):
        root = temp(self)
        asset = fake.write(root/"asset", clip=True)
        spec = json.loads((asset/"spec.json").read_text())
        del spec["raw_sha256"], spec["view_sha256"]
        (asset/"spec.json").write_text(json.dumps(spec))
        cam = json.loads((asset/"review"/"camera.json").read_text())
        cam["views"]["front"]["upper_23pct_iou"] = .84
        (asset/"review"/"camera.json").write_text(json.dumps(cam))
        report = face_paint.run(asset, root/"out", size=2048)
        self.assertTrue(report["accessory_left_alone"])
        self.assertTrue(report["unrecorded_inputs"])
        self.assertEqual(report["placed_on"], "shape")
        old = refine.Model((asset/"exports"/"made_up_001_rigged.glb").read_bytes())
        new = refine.Model((root/"out"/"face-preview.glb").read_bytes())
        box = face_probe.face_box(fake.MARKS, 1.75)
        a, b = (face_probe.layers(m, cam["views"]["front"], box, 2)["rgb"] for m in (old, new))
        (x0, y0), (x1, y1) = fake.CLIP
        part = np.s_[int(y0+14-box[1])*2:int(y1-6-box[1])*2, int(x0+5-box[0])*2:int(x1-5-box[0])*2]
        np.testing.assert_allclose(a[part].reshape(-1, 3).mean(0), fake.GOLD, atol=4)
        np.testing.assert_allclose(b[part].astype(int), a[part], atol=6)
        x, y = fake.MARKS["Left pupil"]                                 # the face itself is still repainted
        i, j = int((y-5-box[1])*2), int((x+6-box[0])*2)
        self.assertLess(np.median(b[i-2:i+3, j-2:j+3].reshape(-1, 3), axis=0).max(), 60)

    def test_a_wrong_hash_is_still_refused(self):
        root = temp(self)
        asset = fake.write(root/"asset")
        spec = json.loads((asset/"spec.json").read_text())
        spec["view_sha256"]["front"] = "0"*64
        (asset/"spec.json").write_text(json.dumps(spec))
        with self.assertRaisesRegex(ValueError, "Stale front picture"):
            face_paint.run(asset, root/"out", size=2048)

    def test_flat_camera_fit_stays_flat(self):
        from tools import calibrate_views as cal
        xyz = np.array([[-.3, 0, -.1], [.3, 0, -.1], [.3, 1.6, .1], [-.3, 1.6, .1]], float)
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        target = np.zeros((200, 120), bool)
        target[20:180, 30:90] = True
        row, _ = cal.fit(xyz, faces, target, "front", (120, 200), flat=True)
        self.assertEqual(row["equivalent_fov_deg"], 0)
        np.testing.assert_allclose(np.array(row["projection"])[2], [0, 0, 0, 1], atol=1e-9)


@unittest.skipUnless(HAVE, "Requires SciPy")
class WholePass(unittest.TestCase):
    """One repaint of a made-up head whose shape, picture and old paint disagree by known amounts."""

    @classmethod
    def setUpClass(cls):
        root = temp(cls)
        cls.asset = fake.write(root/"asset")
        cls.before = {p: p.read_bytes() for p in cls.asset.rglob("*") if p.is_file()}
        cls.out = root/"trial"
        cls.report = face_paint.run(cls.asset, cls.out, size=2048)
        cls.old = refine.Model((cls.asset/"exports"/"made_up_001_rigged.glb").read_bytes())
        cls.new = refine.Model((cls.out/"face-preview.glb").read_bytes())
        view = json.loads((cls.asset/"review"/"camera.json").read_text())["views"]["front"]
        cls.box = face_probe.face_box(fake.MARKS, 1.75)
        cls.a, cls.b = (face_probe.layers(m, view, cls.box, 2) for m in (cls.old, cls.new))

    def colour(self, found, x, y, r=2):
        i, j = int((y-self.box[1])*2), int((x-self.box[0])*2)
        return np.median(found["rgb"][i-r:i+r+1, j-r:j+r+1].reshape(-1, 3), axis=0)

    def test_features_land_on_the_shape(self):
        # The shape was built 6 px right and 5 px up from the picture; the old paint is 4 right and 8 down.
        self.assertEqual(self.report["placed_on"], "shape")
        for name, found in self.report["anchors"].items():
            np.testing.assert_allclose(found["offset_px"], [6, -5], atol=2, err_msg=name)
        x, y = fake.MARKS["Left pupil"]
        self.assertLess(self.colour(self.b, x+6, y-5).max(), 60)
        np.testing.assert_allclose(self.colour(self.b, x+6, y+14), fake.SKIN, atol=14)

    def test_hair_patch_beside_the_brow_is_gone(self):
        x, y = fake.MID+68, fake.EYE-20
        np.testing.assert_allclose(self.colour(self.a, x, y), fake.HAIR, atol=6)
        np.testing.assert_allclose(self.colour(self.b, x, y), fake.SKIN, atol=8)

    def test_no_face_paint_on_the_fringe(self):
        i, j = int(fake.EYE-100-self.box[1])*2, int(fake.MID-60-self.box[0])*2
        hair = self.b["island"] == self.b["island"][i, j]
        # The outermost two picture pixels may still blend with what lies behind them.
        from scipy import ndimage as nd
        hair = nd.binary_erosion(hair, iterations=6)
        rgb = self.b["rgb"][hair].astype(float)
        self.assertGreater(hair.sum(), 5000)
        self.assertLess(np.linalg.norm(rgb-fake.HAIR, axis=1).max(), 25)

    def test_only_the_pictures_change(self):
        a, b = self.old, self.new
        for name, i in a.attrs.items():
            acc = a.doc["accessors"][i]
            args = (acc["type"], (acc["componentType"],))
            np.testing.assert_array_equal(a.read(i, *args), b.read(b.attrs[name], *args), err_msg=name)
        self.assertEqual(set(b.attrs)-set(a.attrs), {"TANGENT"})
        np.testing.assert_array_equal(a.faces, b.faces)
        for key in ("nodes", "skins", "animations", "materials"):
            self.assertEqual(a.doc[key], b.doc[key])
        old, new = refine.texture(a)[0], refine.texture(b)[0]
        # Chin and below, and everything outside the painted box, stays as it was.
        np.testing.assert_array_equal(old[int(.93*2048):], new[int(.93*2048):])

    def test_record(self):
        r = json.loads((self.out/"detail.json").read_text())
        self.assertFalse(r["visual_approval"])
        self.assertEqual(r["original"], self.old.digest)
        self.assertEqual(r["candidate"], self.new.digest)
        self.assertEqual(self.before, {p: p.read_bytes() for p in self.asset.rglob("*") if p.is_file()})
        with self.assertRaisesRegex(ValueError, "new output"):
            face_paint.run(self.asset, self.out)

    def test_stale_or_unready_inputs(self):
        for name, change in (("rig.json", dict(verdict="needs work")), ("rig.json", dict(source_sha256="0")),
                             ("spec.json", dict(raw_sha256="0"))):
            path = self.asset/name
            keep = path.read_text()
            path.write_text(json.dumps(dict(json.loads(keep), **change)))
            try:
                with self.assertRaises(ValueError):
                    face_paint.run(self.asset, self.out.parent/"never")
            finally:
                path.write_text(keep)
        self.assertFalse((self.out.parent/"never").exists())


@unittest.skipUnless(HAVE, "Requires SciPy")
class Labels(unittest.TestCase):
    marks = None if not HAVE else {k: np.array(v, float) for k, v in fake.MARKS.items()}

    def classify(self, skin, hair, **kw):
        rgb = fake.picture(skin, hair)
        return face_paint.classify(rgb, np.ones(rgb.shape[:2], bool), self.marks, **kw)[0]

    def test_other_appearances(self):
        for skin, hair in (((226, 170, 140), (80, 70, 130)), ((92, 60, 46), (225, 205, 160)),
                           ((205, 200, 215), (190, 40, 45)), ((120, 80, 60), (30, 25, 30))):
            with self.subTest(skin=skin, hair=hair):
                label = self.classify(skin, hair)
                x, y = fake.MID, fake.EYE
                self.assertEqual(label[y+55, x-60], 1)       # cheek
                self.assertEqual(label[y-120, x-60], 3)      # fringe
                self.assertEqual(label[y, x+40], 2)          # pupil
                self.assertNotEqual(label[y-30, x+40], 3)    # brow

    def test_close_colours_need_a_reviewed_mask(self):
        skin, hair = (120, 80, 60), (125, 88, 66)
        with self.assertRaisesRegex(ValueError, "reviewed"):
            self.classify(skin, hair)
        mask = np.zeros((fake.H, fake.W, 3), np.uint8)
        mask[:fake.EYE-40] = (255, 0, 0)
        mask[fake.EYE-40:] = (0, 255, 0)
        label = self.classify(skin, hair, reviewed=mask)
        self.assertEqual(set(np.unique(label[:fake.EYE-40])), {3})
        self.assertEqual(set(np.unique(label[fake.EYE-40:])), {1})

    def test_backdrop_is_not_the_figure(self):
        rgba = np.dstack((fake.picture(), np.full((fake.H, fake.W), 255, np.uint8)))
        solid = face_paint.subject(rgba)
        self.assertFalse(solid[5, 5])
        self.assertTrue(solid[fake.EYE, fake.MID])


@unittest.skipUnless(HAVE, "Requires SciPy")
class Guards(unittest.TestCase):
    def test_overlapping_atlas_is_found(self):
        a, b = fake.build(), fake.build(overlap=True)
        self.assertEqual(face_paint.owners(a[2].astype(float), a[3], 1024)[1], 0)
        clash, share = face_paint.owners(b[2].astype(float), b[3], 1024)
        self.assertGreater(share, .05)
        # Texels claimed twice are marked where the two islands meet, not elsewhere.
        self.assertFalse(clash[:, :200].any())

    def test_a_shared_picture_is_refused(self):
        xyz, nrm, uv, faces = fake.build()
        flat = np.full((64, 64, 3), 128, np.uint8)
        m = refine.Model(fake.glb(xyz, nrm, uv, faces, flat, flat))
        self.assertEqual(face_paint.alone(m.doc, m.prim), 0)
        m.doc["materials"][0]["emissiveTexture"] = dict(index=0)
        with self.assertRaisesRegex(ValueError, "shared"):
            face_paint.alone(m.doc, m.prim)

    def test_second_layer(self):
        xy = np.array([[0, 0], [8, 0], [0, 8]]*2, float)
        tri, _, z = face_probe.rasterize(xy, np.array([1, 1, 1, 2, 2, 2.]), np.array([[3, 4, 5], [0, 1, 2]]), (8, 8))
        self.assertEqual((tri[1, 1], z[1, 1]), (1, 1))
        behind, _, z2 = face_probe.rasterize(xy, np.array([1, 1, 1, 2, 2, 2.]), np.array([[3, 4, 5], [0, 1, 2]]), (8, 8),
                                             behind=z, gap=.5)
        self.assertEqual((behind[1, 1], z2[1, 1]), (0, 2))
        self.assertEqual(tri[7, 7], -1)


@unittest.skipUnless(HAVE, "Requires SciPy")
class Normals(unittest.TestCase):
    def quad(self, turn=0, mirror=False):
        """A flat square facing the viewer whose texture is turned or mirrored."""
        xyz = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float)
        uv = np.array([[0, 1], [1, 1], [0, 0], [1, 0]], float)*.9+.05
        c, s = np.cos(turn), np.sin(turn)
        uv = (uv-.5)@np.array([[c, s], [-s, c]])*.7+.5
        if mirror:
            uv[:, 0] = 1-uv[:, 0]
        return xyz, np.tile([0, 0, 1.], (4, 1)), uv, np.array([[0, 1, 2], [2, 1, 3]])

    def test_tangent_convention(self):
        # Upright picture: u runs right, and the bitangent of a glTF tangent points up the picture.
        for mirror in (False, True):
            xyz, n, uv, f = self.quad(mirror=mirror)
            t = normal_rebuild.tangents(xyz, n, uv, f)
            np.testing.assert_allclose(t[:, :3], np.tile([-1. if mirror else 1., 0, 0], (4, 1)), atol=1e-9)
            up = np.cross(n, t[:, :3])*t[:, 3:]
            np.testing.assert_allclose(up, np.tile([0, 1., 0], (4, 1)), atol=1e-9)

    def test_relief_survives_other_islands(self):
        # One world direction everywhere, stored in a layout turned by 70 degrees, must come out the same in ours.
        world = np.array([.4, .2, .9])
        world /= np.linalg.norm(world)
        def model(turn, mirror, relief):
            xyz, n, uv, f = self.quad(turn, mirror)
            t = normal_rebuild.tangents(xyz, n, uv, f)
            image = np.full((128, 128, 3), (128, 128, 255), np.uint8)
            if relief:
                t[:, 3] *= -1    # The reconstruction's own convention: green runs down the picture.
                frame = np.array([t[0, :3], np.cross(n[0], t[0, :3])*t[0, 3], n[0]])
                image[:] = np.rint((frame@world+1)*127.5)
            a = [v.astype("<f4") for v in (xyz, n, uv)]
            return refine.Model(fake.glb(*a, f.astype("<u4"), image, image, t if relief else None))
        raw, rig = model(np.deg2rad(70), True, True), model(0, False, False)
        report = normal_rebuild.rebuild(rig, raw, np.zeros(3), reach=.05)
        self.assertGreater(report["matched"], .99)
        rebuilt = refine.Model(rig.encode())
        out = normal_rebuild.surface_normals(rebuilt)[2]
        self.assertGreater((out@world).min(), .999)

    def test_raw_without_directions_is_refused(self):
        xyz, n, uv, f = self.quad()
        flat = np.full((32, 32, 3), (128, 128, 255), np.uint8)
        a = [v.astype("<f4") for v in (xyz, n, uv)]
        m = refine.Model(fake.glb(*a, f.astype("<u4"), flat, flat))
        with self.assertRaisesRegex(ValueError, "no tangents"):
            normal_rebuild.surface_normals(m)
