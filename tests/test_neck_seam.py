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
