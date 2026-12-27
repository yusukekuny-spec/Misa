import unittest
import numpy as np

from tools.hair_contact import first_contact
from tools.hair_patch import Patch


def patch(points, ids):
    points = np.asarray(points, float)
    faces = np.arange(len(points)).reshape(-1, 3)
    return Patch(points, faces, np.array(ids), np.arange(len(faces)))


class Contact(unittest.TestCase):
    def setUp(self):
        self.base = patch([[0,0,0],[1,0,0],[0,1,0]], range(3))

    def test_nonadjacent_crossing_and_coplanar_overlap(self):
        for points in ([[.2,.2,-1],[.2,.2,1],[2,2,1]],
                       [[.2,.2,0],[.4,.2,0],[.2,.4,0]],
                       [[0,0,0],[-1,0,1],[0,-1,1]]):
            other = patch(points, range(3,6))
            for a,b in ((self.base,other),(other,self.base)):
                self.assertEqual(first_contact(a,b), (0,0))

    def test_root_does_not_hide_crossing(self):
        for end, expected in (([0,-1,0], None), ([.2,.2,0], (0,0))):
            other = patch([[1,0,0],[0,0,0],end], [1,0,3])
            self.assertEqual(first_contact(self.base,other), expected)
        other = patch([[0,0,0],[.5,.5,1],[.5,.5,-1]], [0,3,4])
        self.assertEqual(first_contact(self.base,other), (0,0))

    def test_bounds_and_scale(self):
        far = self.base.vertices + [5,6,0]
        near = self.base.vertices * .1 + [.8,.8,0]
        other = patch(np.vstack([far]*64+[near]), range(3,198))
        self.assertIsNone(first_contact(self.base,other))
        other.vertices[-3:] -= [.6,.6,0]
        for factor in (1e-5, 1e10):
            for obj in (self.base, other):
                obj.vertices *= factor
            self.assertEqual(first_contact(self.base,other), (0,64))

    def test_degenerate_rejected_even_outside_bounds(self):
        with self.assertRaisesRegex(ValueError, "invalid contact triangle"):
            first_contact(self.base,patch([[5,5,5]]*3,range(3,6)))
