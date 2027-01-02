import importlib.util
from pathlib import Path
import runpy
import unittest

if not importlib.util.find_spec("numpy"):
    raise unittest.SkipTest("Requires NumPy")

import numpy as np

from tools.refine import Model, rig, frames

make_glb = runpy.run_path(str(Path(__file__).parent/"fake"/"glb_tools.py"))["make_glb"]


def sample():
    m = Model(make_glb(bones=["Head","Neck"]))
    m.doc["nodes"][0]["skin"] = 0
    weights = np.tile([.9,.1,0,0],(len(m.xyz),1)).astype("<f4")
    weights[(m.xyz==m.xyz[0]).all(1),:2] = [.1,.9]
    j = np.tile([0,1,0,0],(len(weights),1)).astype("u1")
    m.attrs["WEIGHTS_0"] = m.append_array(weights,"VEC4",5126)
    m.attrs["JOINTS_0"] = m.append_array(j,"VEC4",5121)
    m.doc["skins"][0]["inverseBindMatrices"] = m.append_array(
        np.tile(np.eye(4),(2,1,1)).astype("<f4"),"MAT4",5126)
    t = m.append_array(np.array([0,1],"<f4"),"SCALAR",5126)
    xy = m.append_array(np.array([[0,0,0],[4,0,0]],"<f4"),"VEC3",5126)
    m.doc["animations"] = [dict(name="bend",samplers=[dict(input=t,output=xy)],
                                channels=[dict(sampler=0,target=dict(node=2,path="translation"))])]
    return Model(m.encode())


@unittest.skipUnless(importlib.util.find_spec("scipy"),"Requires SciPy")
class Refine(unittest.TestCase):
    def test_bad_mesh(self):
        for kw in (dict(nan=True),dict(truncate=1),dict(bad_index=True)):
            with self.assertRaises(ValueError):
                Model(make_glb(**kw))

    def test_scan_and_candidate(self):
        m = sample()
        blob = m.encode()
        before = rig(m)["before"]
        self.assertEqual(m.encode(),blob)
        result = rig(m,True)
        self.assertTrue(result["changed"])
        after = rig(Model(m.encode()))["before"]
        self.assertLess(after["bend"]["peak"],before["bend"]["peak"])
        self.assertEqual(after,result["after"])
        np.testing.assert_array_equal(Model(blob).xyz,m.xyz)

    def test_unsupported(self):
        m = sample()
        m.doc["animations"][0]["samplers"][0]["interpolation"] = "CUBICSPLINE"
        with self.assertRaises(ValueError):
            list(frames(m))

    def test_rigid(self):
        m = sample()
        m.read(m.attrs["WEIGHTS_0"],"VEC4")[:] = [1,0,0,0]
        result = rig(m,True)
        self.assertFalse(result["changed"])
        self.assertAlmostEqual(result["before"]["bend"]["peak"],1)


class Hair(unittest.TestCase):
    def test_split_retains_skin_and_uv(self):
        from tools.refine import separate
        m = sample()
        parts = {"Fringe":[0,1],"Locks":[4,5]}
        report = separate(m,dict(source_sha256=m.digest,parts=parts))
        self.assertEqual(len(m.doc["meshes"]),3)
        self.assertEqual(len(m.doc["skins"]),1)
        self.assertEqual(sum(x["triangles"] for x in report["parts"].values()),len(m.faces))
        for node in m.doc["nodes"]:
            if "mesh" not in node:
                continue
            self.assertEqual(node["skin"],0)
            prim = m.doc["meshes"][node["mesh"]]["primitives"][0]
            faces = m.read(prim["indices"],"SCALAR",(5125,)).ravel()
            rows = parts.get(node["name"],[2,3,6,7,8,9,10,11])
            for key,ref in prim["attributes"].items():
                kind = m.doc["accessors"][ref]["type"]
                new = m.read(ref,kind,(5126,5121))
                old = m.read(m.attrs[key],kind,(5126,5121))
                np.testing.assert_array_equal(new[faces],old[m.faces[rows].ravel()])

    def test_reject_invalid_selections(self):
        from tools.refine import separate
        for parts in ({"A":[0,0]},{"A":[0],"B":[0]},{"Hair":[-1]},
                      {"A":[True]},{"A":list(range(12))},{"Hair":[12]}):
            m = Model(make_glb())
            with self.assertRaises(ValueError):
                separate(m,dict(source_sha256=m.digest,parts=parts))
        with self.assertRaises(ValueError):
            separate(m,dict(source_sha256="wrong",parts={"Hair":[0]}))

    def test_texture_and_cleanup(self):
        from tools.refine import hair_proposal,clean_selection
        m = Model(make_glb())
        box = [-1,-1,-1,1,2,1]
        ids = hair_proposal(m,["808080"],255,box)
        self.assertEqual(len(ids),12)
        self.assertEqual(clean_selection(m,[0],box,1),[])
        self.assertEqual(len(clean_selection(m,ids[1:],box,1)),12)


class Face(unittest.TestCase):
    def test_matching(self):
        from tools.refine import feature_offset
        image = np.random.default_rng(44).integers(0,255,(64,64),dtype=np.uint8)
        ok = np.ones(image.shape,bool)
        for dx,dy in ((-4,2),(3,-2),(0,0)):
            paint = np.roll(image,(dy,dx),(0,1))
            row = feature_offset(image,paint,ok,30,30,8,6)
            self.assertEqual(row["offset_px"],[dx,dy])
        ok[30,30] = False
        self.assertNotIn("offset_px",feature_offset(image,image,ok,30,30,8,6))

    def test_no_forced_match(self):
        from tools.refine import feature_offset
        flat = np.zeros((64,64))
        ok = np.ones(flat.shape,bool)
        for data in (flat,np.indices(flat.shape)[0]%2*255):
            self.assertNotIn("offset_px",feature_offset(data,data,ok,30,30,8,6))
        image = np.random.default_rng(1).integers(0,255,(64,64))
        self.assertEqual(feature_offset(image,np.roll(image,6,1),ok,30,30,8,6)["status"],
                         "search boundary")

    def test_orthographic_depth(self):
        from tools.refine import paint_crop
        m = Model(make_glb())
        view = dict(projection=[[20,0,0,20],[0,-20,0,30],[0,0,0,1]],azimuth_deg=0)
        paint,valid = paint_crop(m,view,(0,0,40,40))
        self.assertTrue(valid[20,20])
        self.assertFalse(valid[0,0])
        self.assertTrue(paint[20,20].any())
