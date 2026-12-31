import importlib.util
from pathlib import Path
import runpy
import unittest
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
