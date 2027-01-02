import unittest
import importlib.util

if not importlib.util.find_spec("numpy"):
    raise unittest.SkipTest("Requires NumPy")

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

    def test_shared_skin_rotation(self):
        import json
        import struct
        from tools.hair_preview import PreviewRig, preview_glb
        surfaces = build_preview(*self.parts, scalp_material=4)
        bind = np.tile(np.eye(4), (2,1,1))
        bind[:,1,3] = [-1,.5]
        bind[0,:2,:2] = [[0,-1],[1,0]]
        rig = PreviewRig(("Neck","Skull"), (-1,0), bind)
        blob = preview_glb(*surfaces, rig=rig)
        size = struct.unpack_from("<I", blob, 12)[0]
        doc = json.loads(blob[20:20+size])
        skin, = doc["skins"]
        self.assertEqual(skin["joints"], [2,3])
        self.assertEqual(doc["nodes"][2]["children"], [3])
        root, child = [np.array(n["matrix"]).reshape(4,4).T for n in doc["nodes"][2:]]
        np.testing.assert_allclose(root @ child, bind[1])

        def read(index):
            acc = doc["accessors"][index]
            view = doc["bufferViews"][acc["bufferView"]]
            dtype = {5123:"<u2",5126:"<f4"}[acc["componentType"]]
            start = 28+size+view["byteOffset"]
            return np.frombuffer(blob[start:start+view["byteLength"]], dtype).reshape(acc["count"],-1)

        inverse = read(skin["inverseBindMatrices"]).reshape(-1,4,4).transpose(0,2,1)
        world = bind.copy()
        world[1,:2,:2] = [[0,-1],[1,0]]
        transforms = world @ inverse
        for node, surface in zip(doc["nodes"][:2], surfaces):
            self.assertEqual(node["skin"], 0)
            for prim in doc["meshes"][node["mesh"]]["primitives"]:
                attrs = prim["attributes"]
                joints = read(attrs["JOINTS_0"])
                weights = read(attrs["WEIGHTS_0"])
                xyz = read(attrs["POSITION"])
                pts = np.column_stack((xyz,np.ones(len(xyz))))
                actual = np.einsum("ni,nijk,nk->nj", weights, transforms[joints], pts)
                mat = int(doc["materials"][prim["material"]]["name"].split("_")[1])
                ids = surface.faces[surface.material == mat].ravel()
                expected = xyz.copy()
                expected[:,0] = .5 - xyz[:,1]
                expected[:,1] = .5 + xyz[:,0]
                blend = surface.weights[ids,1:2]
                np.testing.assert_allclose(actual[:,:3], xyz*(1-blend)+expected*blend)

    def test_rig_rejections(self):
        from tools.hair_preview import PreviewRig, preview_glb
        surfaces = build_preview(*self.parts, scalp_material=4)
        bind = np.tile(np.eye(4), (2,1,1))
        for names, parents in [(("a","a"),(-1,0)), (("a","b"),(-1,1)),
                               (("a","b"),(-1,-1))]:
            with self.assertRaises(ValueError):
                preview_glb(*surfaces, rig=PreviewRig(names,parents,bind))
        bind[0,1,1] = 0
        with self.assertRaisesRegex(ValueError, "rigid"):
            preview_glb(*surfaces, rig=PreviewRig(("a","b"),(-1,0),bind))
        for surface in surfaces:
            surface.weights = np.full((len(surface.vertices),5), .2)
        with self.assertRaisesRegex(ValueError, "four influences"):
            preview_glb(*surfaces, rig=PreviewRig(tuple("abcde"),(-1,0,1,2,3),
                                                 np.tile(np.eye(4),(5,1,1))))

    def test_shared_rotation_clock(self):
        import json
        import struct
        from tools.hair_preview import PreviewRig, RotationClip, preview_glb
        surfaces = build_preview(*self.parts, scalp_material=4)
        rig = PreviewRig(("Neck","Skull"), (-1,0), np.tile(np.eye(4),(2,1,1)))
        identity = [0,0,0,1]
        end = [0,0,-.5,-np.sqrt(.75)]
        clip = RotationClip([0,1,3], {"Neck":[identity]*3,"Skull":[identity,end,end]},4)
        blob = preview_glb(*surfaces,rig=rig,clip=clip)
        size = struct.unpack_from("<I",blob,12)[0]
        doc = json.loads(blob[20:20+size])
        def read(i):
            acc = doc["accessors"][i]
            view = doc["bufferViews"][acc["bufferView"]]
            start = 28+size+view["byteOffset"]
            return np.frombuffer(blob[start:start+view["byteLength"]],"<f4")
        a,b = doc["animations"][0]["samplers"]
        self.assertEqual(a["input"],b["input"])
        np.testing.assert_allclose(read(a["input"]),[0,.25,.5,.75,1,1.5,2,2.5,3])
        q = read(b["output"]).reshape(-1,4)
        np.testing.assert_allclose(q[:,2], np.sin(np.minimum(np.arange(9),4)*np.pi/24))
        self.assertNotIn("matrix",doc["nodes"][3])
        self.assertEqual(doc["nodes"][3]["rotation"],identity)
        for bad in (RotationClip([0,1],{"Other":[identity,end]}),
                    RotationClip([0,1],{"Neck":[end,identity]}),
                    RotationClip([0,1],{"Neck":[identity,[0]*4]}),
                    RotationClip([0,1,1+1e-9],clip.tracks),
                    RotationClip([0,1],{"Neck":[identity,end]},0)):
            with self.assertRaises(ValueError):
                preview_glb(*surfaces,rig=rig,clip=bad)
