import importlib.util
import unittest

from tools.neck_seam import neck_loop


def ring(offset=0):
    top = [(0, 1, 3), (1, 2, 3), (2, 0, 3)]
    bottom = [(1, 0, 4), (2, 1, 4), (0, 2, 4)]
    return [tuple(v + offset for v in face) for face in top + bottom]


class NeckSeamTests(unittest.TestCase):
    def test_welded(self):
        self.assertEqual(neck_loop(ring(), range(3)), [0, 1, 2])

    def test_coincident_but_separate_indices(self):
        with self.assertRaisesRegex(ValueError, "no welded"):
            neck_loop(ring()[:3] + ring(5)[3:], range(3))

    def test_gap(self):
        with self.assertRaisesRegex(ValueError, "closed"):
            neck_loop(ring()[:-1], range(3))

    def test_reversed_triangle(self):
        mesh = ring()
        mesh[-1] = mesh[-1][::-1]
        with self.assertRaisesRegex(ValueError, "winding"):
            neck_loop(mesh, range(3))

    def test_duplicate_triangle(self):
        with self.assertRaisesRegex(ValueError, "nonmanifold"):
            neck_loop(ring() + ring()[-1:], range(3))

    def test_multiple_loops(self):
        with self.assertRaisesRegex(ValueError, "closed"):
            neck_loop(ring() + ring(5), [0, 1, 2, 6, 7, 8])


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Requires NumPy")
class TaperedNeckTests(unittest.TestCase):
    def setUp(self):
        from tools.neck_seam import neck_changes

        self.points = [(x*r, y*r, z) for z, r in ((-1, 1.2), (0, 1), (1, .9))
                       for x, y in ((1, 0), (0, 1), (-1, 0), (0, -1))]
        faces = []
        for base in (0, 4):
            for i in range(4):
                a, b = base+i, base+(i+1)%4
                faces.extend([(a, b, b+4), (a, b+4, a+4)])
        self.compare = lambda fitted: neck_changes(self.points, fitted, faces, range(8, 16))

    def test_translation_and_uniform_scale(self):
        result = self.compare([(2*x, 2*y, 2*z+1) for x, y, z in self.points])
        self.assertEqual(result["faces_checked"], 16)
        self.assertAlmostEqual(result["min_area_ratio"], 4)
        self.assertAlmostEqual(result["max_area_ratio"], 4)
        self.assertLess(result["max_normal_change_deg"], .00001)

    def test_folded_head(self):
        fitted = self.points.copy()
        fitted[8:] = [(x, y, -.5) for x, y, z in fitted[8:]]
        result = self.compare(fitted)
        self.assertGreater(result["max_normal_change_deg"], 150)
        self.assertGreaterEqual(result["worst_normal_face"], 8)
        self.assertLess(result["min_area_ratio"], .6)

    def test_invalid_geometry(self):
        for point in (self.points[5], (float("nan"), 0, 0)):
            fitted = self.points.copy()
            fitted[4] = point
            with self.assertRaises(ValueError):
                self.compare(fitted)
