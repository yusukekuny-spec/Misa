import unittest

import numpy as np

from tools.hair_patch import split_hair


class HairPatchTests(unittest.TestCase):
    def setUp(self):
        # Vertices 0 and 4 coincide but carry separate attribute indices.
        self.xyz = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                             [0, 0, 1], [0, 0, 0]], dtype=np.float32)
        self.faces = np.array([[0, 1, 2], [1, 3, 2], [4, 2, 3], [0, 3, 1]])

    def test_all_partitions_round_trip(self):
        for mask in range(1, 15):
            ids = [i for i in reversed(range(4)) if mask & (1 << i)]
            hair, rest = split_hair(self.xyz, self.faces, ids)
            np.testing.assert_array_equal(hair.source_faces, sorted(ids))
            rebuilt = np.full_like(self.faces, -1)
            for patch in (hair, rest):
                rebuilt[patch.source_faces] = patch.source_vertices[patch.faces]
                np.testing.assert_array_equal(patch.vertices, self.xyz[patch.source_vertices])
                np.testing.assert_array_equal(np.unique(patch.faces), np.arange(len(patch.vertices)))
            np.testing.assert_array_equal(rebuilt, self.faces)

    def test_shared_points_are_independent(self):
        hair, rest = split_hair(self.xyz, self.faces, [0])
        hair.vertices[:] = 7
        hair.faces[:] = 0
        self.assertEqual(self.xyz.max(), 1)
        self.assertEqual(rest.vertices.max(), 1)
        np.testing.assert_array_equal(self.faces[0], [0, 1, 2])

    def test_bad_labels(self):
        for ids in ([], [0, 1, 2, 3], [1, 1], [-1], [4], [1.5], [True], [[1]]):
            with self.assertRaises(ValueError):
                split_hair(self.xyz, self.faces, ids)

    def test_bad_mesh(self):
        for value in (-1, 5):
            self.faces[0, 0] = value
            with self.assertRaises(ValueError):
                split_hair(self.xyz, self.faces, [1])
        self.xyz[2, 0] = np.nan
        with self.assertRaises(ValueError):
            split_hair(self.xyz, self.faces[1:], [1])
