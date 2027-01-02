import unittest

import importlib.util

if not importlib.util.find_spec("numpy"):
    raise unittest.SkipTest("Requires NumPy")

import numpy as np

from tools.hair_components import components, select
from tools.hair_patch import cap_scalp, split_with_attributes


class HairComponents(unittest.TestCase):
    def setUp(self):
        self.xyz = np.array([[1,0,0],[0,1,0],[-1,0,0],[0,-1,0],
                             [0,0,2],[0,0,-2],[1,0,0],[0,1,0],[0,0,2],
                             [0,1,3],[1,1,3]], float)
        top = [[i,(i+1)%4,4] for i in range(4)]
        self.faces = np.array([[b,a,5] for a,b,_ in top] + top +
                              [[6,7,8], [8,9,10]])
        self.uv = np.arange(60).reshape(10,3,2)
        self.parts = split_with_attributes(
            self.xyz, self.faces, [9,8,7,6,5,4],
            point={"weights":np.eye(11)}, face={"material":np.arange(10)},
            corner={"uv":self.uv})

    def test_islands_and_attachment(self):
        cap, tuft, strand = components(*self.parts)
        self.assertEqual((cap.key,tuft.key,strand.key), (4,8,9))
        self.assertEqual(cap.roots, (0,1,2,3))
        self.assertEqual(cap.scalp_edges, ((0,1),(0,3),(1,2),(2,3)))
        self.assertFalse(tuft.roots or strand.roots)
        hair, _ = select(*self.parts, [4])
        xyz, faces = cap_scalp(hair, self.parts[1][0])
        self.assertEqual((len(xyz),len(faces)), (6,8))

    def test_subsets_preserve_provenance(self):
        for keys in ([4], [8,4], [9,4], [9,4,8]):
            hair, channels = select(*self.parts, keys)
            ids = hair.source_faces
            np.testing.assert_array_equal(hair.source_vertices[hair.faces], self.faces[ids])
            np.testing.assert_array_equal(hair.vertices, self.xyz[hair.source_vertices])
            np.testing.assert_array_equal(channels["corner"]["uv"], self.uv[ids])
            np.testing.assert_array_equal(channels["face"]["material"], ids)
            np.testing.assert_array_equal(channels["point"]["weights"], np.eye(11)[hair.source_vertices])
            channels["corner"]["uv"][:] = -1
            hair.vertices[:] = 0
        self.assertTrue(self.parts[0][0].vertices.any())
        self.assertTrue((self.parts[0][1]["corner"]["uv"] >= 0).all())

    def test_explicit_labels_and_open_extraction(self):
        labels = [2,2,3,3,7,7]
        a,b,c = components(*self.parts, labels=labels)
        self.assertEqual((a.neighbors,b.neighbors,c.source_faces), ((3,),(2,),(8,9)))
        with self.assertRaisesRegex(ValueError, "opens"):
            select(*self.parts, [2,7], labels=labels)
        piece, _ = select(*self.parts, [7], labels=labels, allow_open=True)
        self.assertEqual(len(piece.vertices),5)
        self.assertEqual(piece.source_faces.tolist(), [8,9])

    def test_validation(self):
        for keys in ([], [8], [4,4], [4.0], [4,11]):
            with self.assertRaises(ValueError):
                select(*self.parts, keys)
        for labels in ([0], [-1]*6, [1.5]*6):
            with self.assertRaises(ValueError):
                components(*self.parts, labels=labels)
        self.parts[0][0].faces[4] = [0,4,5]
        with self.assertRaisesRegex(ValueError, "nonmanifold"):
            components(*self.parts)
