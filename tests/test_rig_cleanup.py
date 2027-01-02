import json
import struct
import unittest
import importlib.util

if not importlib.util.find_spec("numpy"):
    raise unittest.SkipTest("Requires NumPy")

import numpy as np

from tools.audit_neck_blender import inspect_mesh
from tools.prune_rig import prune


def fixture(movable=False):
    data = bytearray()
    views, accessors = [], []
    def add(array, kind, component):
        views.append(dict(byteOffset=len(data),byteLength=array.nbytes))
        data.extend(array.tobytes())
        accessors.append(dict(bufferView=len(views)-1,count=len(array),type=kind,
                              componentType=component))
    add(np.array([[0,0,0],[0,1,0],[1,0,0],[0,0,0]],"<f4"),"VEC3",5126)
    add(np.array([[1,0,0,0]]*3+[[0,1,0,0] if movable else [1,0,0,0]],"<f4"),"VEC4",5126)
    add(np.array([0,1,2,0,1,3],"<u2"),"SCALAR",5123)
    prim = dict(attributes=dict(POSITION=0,WEIGHTS_0=1),indices=2)
    doc = dict(buffers=[dict(byteLength=len(data))],bufferViews=views,accessors=accessors,
               meshes=[dict(primitives=[prim])])
    raw=json.dumps(doc).encode()
    raw+=b" "*(-len(raw)%4)
    return struct.pack("<4sIII4s",b"glTF",2,28+len(raw)+len(data),len(raw),b"JSON")+raw+struct.pack("<I4s",len(data),b"BIN\0")+data


class RigCleanup(unittest.TestCase):
    def test_movable_and_permanent(self):
        original = fixture(True)
        self.assertEqual(prune(original),(original,0))
        cleaned,n=prune(fixture())
        self.assertEqual(n,1)
        self.assertEqual(prune(cleaned),(cleaned,0))
        self.assertEqual(struct.unpack("<3H",cleaned[-8:-2]),(0,1,2))

    def test_neck_split_and_area(self):
        rest=np.array([[0,0,0],[0,1,0],[1,0,0],[0,0,0]],float)
        moved=rest.copy()
        moved[3,0]=.1
        result=inspect_mesh(rest,np.ones(4,bool),np.array([[0,1,2],[0,1,3]]),[rest,moved])
        self.assertAlmostEqual(result["max_split"],.1)
        self.assertEqual(result["degenerate_bind"],1)
        self.assertEqual(result["opened"],1)
        self.assertEqual(result["collapsed"],0)
