import unittest

import importlib.util

if not importlib.util.find_spec("numpy"):
    raise unittest.SkipTest("Requires NumPy")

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


class ScalpLoopTests(unittest.TestCase):
    def loops(self, faces, labels):
        from tools.hair_patch import scalp_loops

        t = np.arange(10)
        points = np.column_stack((t, t**2, t**3))
        return scalp_loops(*split_hair(points, faces, labels))

    def test_multiple_cuts_in_hair_winding(self):
        tetra = np.array([[2, 0, 1], [1, 0, 3], [2, 1, 3], [0, 2, 3]])
        faces = np.vstack((tetra, tetra[:, ::-1] + 4))
        self.assertEqual(self.loops(faces, [4, 0]), [[0, 1, 2], [4, 6, 5]])

    def test_detached(self):
        self.assertEqual(self.loops([[0, 1, 2], [3, 4, 5]], [0]), [])

    def test_unsafe_contacts(self):
        for reason, other in [
            ("point contact", [[0, 3, 4]]),
            ("open cut", [[1, 0, 3]]),
            ("winding", [[0, 1, 3]]),
            ("nonmanifold", [[1, 0, 3], [1, 0, 4]]),
        ]:
            with self.assertRaisesRegex(ValueError, reason):
                self.loops([[0, 1, 2]] + other, [0])

    def test_pinched_loops(self):
        faces = [[0, 1, 2], [2, 1, 0], [0, 3, 4], [4, 3, 0]]
        with self.assertRaisesRegex(ValueError, "branching"):
            self.loops(faces, [0, 2])


class ScalpCapTests(unittest.TestCase):
    def patches(self, ring):
        n = len(ring)
        vertices = list(ring) + [[0, 0, 2], [0, 0, -2]]
        faces = [[i, (i + 1) % n, n] for i in range(n)]
        faces += [[b, a, n + 1] for a, b, _ in faces]
        return split_hair(vertices, faces, range(n))

    def test_closed_oriented_cap(self):
        from collections import Counter
        from tools.hair_patch import cap_scalp

        for sign in (1, -1):
            ring = [[sign*x, y, .25*x] for x, y in ((1, 0), (0, 1), (-1, 0), (0, -1))]
            hair, rest = self.patches(ring)
            vertices, faces = cap_scalp(hair, rest)
            np.testing.assert_array_equal(vertices[:-1], rest.vertices)
            np.testing.assert_array_equal(vertices[-1], [0, 0, 0])
            np.testing.assert_array_equal(faces[:4], rest.faces)
            self.assertEqual(faces.shape, (8, 3))
            edges = Counter((u, v) for face in faces for u, v in zip(face, np.roll(face, -1)))
            for (u, v), count in edges.items():
                self.assertEqual((count, edges[v, u]), (1, 1))

    def test_unsafe_rings(self):
        from tools.hair_patch import cap_scalp

        t = np.arange(5) * 4 * np.pi / 5
        star = np.column_stack((np.cos(t), np.sin(t), np.zeros(5)))
        for ring in (star, [[0, 0, 0], [2, 0, 0], [.5, .5, 0], [0, 2, 0]],
                     [[0, 0, 0], [1, 0, 0], [1, 1, .1], [0, 1, 0]],
                     [[0, 0, 0], [1, 0, 0], [2, 0, 0]]):
            with self.assertRaises(ValueError):
                cap_scalp(*self.patches(ring))

    def test_cap_clearance(self):
        from tools.hair_patch import cap_scalp

        ring = [[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]]
        for tri, collision in [
            ([[-2, 0, 0], [2, 0, 0], [0, 2, 0]], True),
            ([[0, 0, -1], [0, 0, 1], [2, 0, 1]], True),
            ([[0, 0, 0], [0, 0, 1], [2, 0, 1]], True),
            ([[2, 0, -1], [2, 0, 1], [3, 0, 1]], False),
            ([[0, 0, .01], [0, 1, .01], [1, 0, .01]], False),
        ]:
            hair, rest = self.patches(ring)
            rest.vertices = np.vstack((rest.vertices, tri))
            rest.faces = np.vstack((rest.faces, [5, 6, 7]))
            rest.source_vertices = np.r_[rest.source_vertices, 6:9]
            if collision:
                with self.assertRaisesRegex(ValueError, "intersects"):
                    cap_scalp(hair, rest)
            else:
                cap_scalp(hair, rest)

    def test_contact_through_shared_vertex(self):
        from tools.hair_patch import cap_scalp

        hair, rest = self.patches([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]])
        rest.vertices = np.vstack((rest.vertices, [[0, 0, 1], [0, 0, -2]]))
        rest.faces = np.vstack((rest.faces, [0, 5, 6]))
        rest.source_vertices = np.r_[rest.source_vertices, 6:8]
        with self.assertRaisesRegex(ValueError, "intersects"):
            cap_scalp(hair, rest)


class HairAttributeTests(unittest.TestCase):
    def setUp(self):
        from tools.hair_patch import split_with_attributes
        self.split = split_with_attributes
        self.vertices = np.eye(4, 3)
        self.faces = [[0, 1, 2], [1, 3, 2], [3, 0, 2]]

    def test_shared_points_and_uv_seams(self):
        uv = np.arange(18, dtype=np.float32).reshape(3, 3, 2)
        weights = np.eye(4, dtype=np.float32)
        materials = np.array([7, 3, 8], dtype=np.uint16)
        hair, rest = self.split(self.vertices, self.faces, [2, 0],
                                point={"weights": weights}, face={"material": materials},
                                corner={"uv": uv})
        for (patch, attrs), rows in ((hair, [0, 2]), (rest, [1])):
            np.testing.assert_array_equal(attrs["corner"]["uv"], uv[rows])
            np.testing.assert_array_equal(attrs["face"]["material"], materials[rows])
            self.assertEqual(attrs["face"]["material"].dtype, materials.dtype)
            np.testing.assert_array_equal(attrs["point"]["weights"][patch.faces],
                                          weights[np.asarray(self.faces)[rows]])
        hair[1]["point"]["weights"][:] = 0
        np.testing.assert_array_equal(weights, np.eye(4))
        np.testing.assert_array_equal(rest[1]["point"]["weights"], weights[[1, 2, 3]])

    def test_invalid_domains(self):
        for domain, data in (("point", [1, 2, 3]), ("face", [1, 2, np.nan]),
                             ("corner", np.zeros((3, 2, 2))), ("point", ["x"] * 4)):
            with self.assertRaises(ValueError):
                self.split(self.vertices, self.faces, [1], **{domain: {"bad": data}})
