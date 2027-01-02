import importlib.util
from pathlib import Path
import unittest

if not all(importlib.util.find_spec(m) for m in ("numpy", "PIL", "scipy")):
    raise unittest.SkipTest("Requires NumPy, Pillow and SciPy")     # Misa's own Python has them, the system's may not

import numpy as np

from tools import hairstyle, lod, refine
from tests.test_hairstyle import character


def plate(n=21, seam=False, bump=0.):
    """A flat square of n by n points, 1 m wide, with a texture seam down the middle if asked."""
    g = np.linspace(0, 1, n)
    x, y = np.meshgrid(g, g)
    points = np.column_stack((x.ravel(), y.ravel(), bump*np.exp(-((x-.5)**2+(y-.5)**2)/.01).ravel()))
    i = np.arange(n*n).reshape(n, n)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    faces = np.concatenate((np.column_stack((a, b, c)), np.column_stack((a, c, d))))
    wedge = faces.copy()
    if seam:
        right = points[faces][:, :, 0].mean(1) > .5
        on = points[faces][:, :, 0] == .5
        wedge[right[:, None] & on] += n*n
    return points, faces, wedge


class Lod(unittest.TestCase):
    def run_plate(self, limit=.001, fixed=None, **k):
        p, f, w = plate(**k)
        n = len(p)
        return p, w, lod.simplify(p, f, w, limit, np.ones(n), np.zeros(n, bool) if fixed is None else fixed)

    def area(self, p, faces):
        q = p[faces % len(p)]
        return np.cross(q[:, 1]-q[:, 0], q[:, 2]-q[:, 0])/2

    def test_a_flat_plate_becomes_few_triangles_and_keeps_its_shape(self):
        p, _, left = self.run_plate()
        self.assertLess(len(left), 30)
        area = self.area(p, left)
        self.assertAlmostEqual(area[:, 2].sum(), 1, places=9)
        self.assertTrue((area[:, 2] > 0).all())

    def test_texture_seam_stays_closed_and_on_its_side(self):
        p, before, left = self.run_plate(seam=True)
        n = len(p)
        self.assertLess(len(left), 60)
        self.assertTrue(set(left.ravel()) <= set(before.ravel()))
        for t in left:
            x = p[t % n][:, 0]
            if (t >= n).any():
                self.assertGreaterEqual(x.min(), .5)
            elif (x == .5).any():
                self.assertLessEqual(x.max(), .5)
        self.assertAlmostEqual(self.area(p, left)[:, 2].sum(), 1, places=9)

    def test_a_bump_larger_than_the_limit_stays(self):
        p, _, left = self.run_plate(bump=.05)
        self.assertGreater(p[left.ravel(), 2].max(), .04)
        p, before, left = self.run_plate(bump=.05, limit=.002)
        self.assertLess(np.quantile(lod.distance(p, before, p, left)[1], .99), .01)

    def test_fixed_points_stay(self):
        fixed = np.zeros(21*21, bool)
        fixed[[100, 205, 333]] = True
        _, _, left = self.run_plate(fixed=fixed)
        self.assertTrue({100, 205, 333} <= set(left.ravel()))

    def test_distance_is_measured_to_the_surface(self):
        p, f, _ = plate(3)
        q = p+[0, 0, .01]
        np.testing.assert_allclose(lod.distance(p, f, q, f)[1], .01, atol=1e-9)

    def test_character_keeps_rig_and_cut_edge(self):
        blob, _ = hairstyle.scalp(character())
        out, report = lod.build(blob)
        self.assertEqual(lod.build(blob)[0], out)
        l1, l2 = report["levels"]["LOD1"], report["levels"]["LOD2"]
        self.assertGreater(sum(report["full"].values()), 2*l1["triangles"])
        self.assertGreater(l1["triangles"], l2["triangles"])
        self.assertLess(0, l1["from_metres"])
        self.assertLess(l1["from_metres"], l2["from_metres"])
        for name in ("Body", "Hair", "Scalp"):
            a, b = refine.Model(blob, name), refine.Model(out, name)
            np.testing.assert_array_equal(a.xyz, b.xyz)
            np.testing.assert_array_equal(a.faces, b.faces)
            light = refine.Model(out, name+"_LOD2")
            node = light.doc["nodes"][light.node]
            self.assertEqual(node["extras"]["from_metres"], l2["from_metres"])
            self.assertEqual(node["skin"], light.doc["nodes"][a.node]["skin"])
            # Every point is one of the originals with all it had.
            rows = lambda m: {tuple(r) for r in np.concatenate([m.read(m.attrs[k], m.doc["accessors"][m.attrs[k]]["type"], (5126, 5121)).astype(float)
                                                                for k in ("POSITION", "NORMAL", "TEXCOORD_0", "JOINTS_0", "WEIGHTS_0")], axis=1)}
            self.assertTrue(rows(light) <= rows(a))
        with self.assertRaisesRegex(ValueError, "already"):
            lod.build(out)


class Blinks(unittest.TestCase):
    def test_shapes_keep_moving_in_the_distance(self):
        from tests.test_outfits import character as pieces
        from tools import assemble
        m = refine.Model(pieces(), "Face")
        assemble.face_clip(m)
        out, report = lod.build(m.encode(), ((.0004, "LOD1"), (.002, "LOD2"), (.02, "LOD3"))[:2])
        self.assertEqual(list(report["levels"]), ["LOD1", "LOD2"])
        doc = refine.Model(out, "Face").doc
        clip = next(a for a in doc["animations"] if a["name"] == "face-check")
        moved = {doc["nodes"][c["target"]["node"]]["name"]: c["sampler"] for c in clip["channels"] if c["target"]["path"] == "weights"}
        self.assertEqual(set(moved), {"Face", "Face_LOD1", "Face_LOD2"})
        self.assertEqual(len(set(moved.values())), 1)


if __name__ == "__main__":
    unittest.main()
