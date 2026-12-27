import unittest
import numpy as np

from tools.hair_patch import split_with_attributes
from tools.hair_preview import build_preview
from tools.patch_motion import check_motion


class Preview(unittest.TestCase):
    def setUp(self):
        ring = [[1,0,0],[0,2,0],[-1,0,0],[0,-2,0]]
        faces = [[i,(i+1)%4,4] for i in range(4)]
        faces += [[b,a,5] for a,b,_ in faces]
        self.parts = split_with_attributes(
            ring + [[0,0,2],[0,0,-2]], faces, range(4),
            point={"weights": [[.75,.25]]*4 + [[1,0],[0,1]]},
            corner={"uv": np.arange(48).reshape(8,3,2)/48},
            face={"material": [2]*4 + [3]*4})

    def test_preservation_and_motion(self):
        hair, head = build_preview(*self.parts, scalp_material=4)
        np.testing.assert_array_equal(head.material, [3]*4 + [4]*4)
        np.testing.assert_array_equal(head.uv[:4], self.parts[1][1]["corner"]["uv"])
        np.testing.assert_array_equal(head.weights[-1], [.75,.25])
        hair.vertices[:] = 0
        self.assertTrue(self.parts[0][0].vertices.any())
        poses = np.tile(np.eye(3,4), (2,2,1,1))
        poses[1,0,0,3] = .3
        self.assertEqual(check_motion(*self.parts, poses, tolerance=1e-7,
                         center_weights=head.weights[-1], scalp=True,
                         contacts=True, containment=True), 0)

    def test_tilted_uv(self):
        for patch, _ in self.parts:
            patch.vertices = patch.vertices.astype(float)
            patch.vertices[:,2] += .5*patch.vertices[:,0]
        _, head = build_preview(*self.parts, scalp_material=4)
        uv = head.uv[4:]
        self.assertTrue((uv >= .01999).all() and (uv <= .98001).all())
        np.testing.assert_allclose(uv[:,2], .5)
        np.testing.assert_array_equal(uv[:,1], np.roll(uv[:,0], -1, axis=0))
        self.assertTrue((np.linalg.det(uv[:,:2] - .5) > 0).all())

    def test_bad_channels(self):
        for material in (2,3,-1,True):
            with self.assertRaises(ValueError):
                build_preview(*self.parts, scalp_material=material)
        self.parts[1][1]["point"]["weights"][0] = [2,-1]
        with self.assertRaises(ValueError):
            build_preview(*self.parts, scalp_material=4)

    def test_binary_roundtrip(self):
        import json
        import struct
        from tools.hair_preview import preview_glb
        surfaces = build_preview(*self.parts, scalp_material=4)
        pose = np.tile(np.eye(3,4), (2,1,1))
        pose[0,0,3] = .5
        blob = preview_glb(*surfaces, pose=pose)
        magic, version, length, size, kind = struct.unpack_from("<4sIII4s", blob)
        self.assertEqual((magic,version,length,kind), (b"glTF",2,len(blob),b"JSON"))
        doc = json.loads(blob[20:20+size])
        self.assertEqual([n["name"] for n in doc["nodes"]], ["Hair","Head"])
        self.assertEqual(struct.unpack_from("<I4s", blob, 20+size),
                         (len(blob)-28-size,b"BIN\0"))

        def read(index, width):
            acc = doc["accessors"][index]
            view = doc["bufferViews"][acc["bufferView"]]
            start = 28+size+view["byteOffset"]
            self.assertEqual(view["byteLength"], acc["count"]*width*4)
            return np.frombuffer(blob, "<f4", acc["count"]*width, start).reshape(-1,width)

        for node, surface in zip(doc["nodes"], surfaces):
            expected = surface.vertices.astype(float)
            expected[:,0] += surface.weights[:,0]*.5
            primitives = doc["meshes"][node["mesh"]]["primitives"]
            self.assertEqual(len(primitives), len(np.unique(surface.material)))
            for prim in primitives:
                slot = doc["materials"][prim["material"]]["name"]
                mask = surface.material == int(slot.split("_")[1])
                attrs = prim["attributes"]
                np.testing.assert_allclose(read(attrs["POSITION"],3),
                                           expected[surface.faces[mask]].reshape(-1,3))
                np.testing.assert_allclose(read(attrs["TEXCOORD_0"],2),
                                           surface.uv[mask].reshape(-1,2))
        with self.assertRaises(ValueError):
            preview_glb(*surfaces, pose=pose[:1])

    def test_root_mismatch_and_float32_collapse(self):
        from tools.hair_preview import preview_glb
        surfaces = build_preview(*self.parts, scalp_material=4)
        pose = np.tile(np.eye(3,4), (2,1,1))
        pose[:,:,3] = 1e10
        with self.assertRaisesRegex(ValueError, "collapsed preview"):
            preview_glb(*surfaces, pose=pose)
        self.parts[0][1]["point"]["weights"][0] = [.5,.5]
        with self.assertRaisesRegex(ValueError, "mismatched hair roots"):
            build_preview(*self.parts, scalp_material=4)
