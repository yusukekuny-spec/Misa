import unittest
import importlib.util

if not importlib.util.find_spec("numpy"):
    raise unittest.SkipTest("Requires NumPy")

import numpy as np
from tools.neck_diagonal import repair


class Diagonal(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[0,0,0],[1,0,0],[.5,1e-6,0],[.5,-1,0]])
        self.uv = self.x[:,:2].copy()
        self.uv[2,1] = 1e-7
        self.faces = np.array([[0,1,2],[1,0,3]])
        self.mask = np.array([True,False,False,False])

    def test_preserve_boundary_and_winding(self):
        for scale in (1e-4,1,1e4):
            out,n = repair(self.x*scale,self.uv,self.faces,self.mask)
            self.assertEqual(n,1)
            np.testing.assert_array_equal(out,[[2,3,1],[3,2,0]])
            self.assertEqual(repair(self.x*scale,self.uv,out,self.mask)[1],0)
        np.testing.assert_array_equal(self.faces,[[0,1,2],[1,0,3]])

    def test_skip_ambiguous_cuts(self):
        for faces in (self.faces[:1],np.array([[0,1,2],[0,1,3]]),
                      np.vstack((self.faces,[2,3,1]))):
            self.assertEqual(repair(self.x,self.uv,faces,self.mask)[1],0)
        self.assertEqual(repair(self.x,self.uv,self.faces,~np.ones(4,bool))[1],0)
        self.uv[2,1]=.1
        self.assertEqual(repair(self.x,self.uv,self.faces,self.mask)[1],0)

    def test_preserve_crease(self):
        self.x[2,2]=1e-5
        self.assertEqual(repair(self.x,self.uv,self.faces,self.mask)[1],0)
