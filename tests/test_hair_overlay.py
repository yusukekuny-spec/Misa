import unittest
import importlib.util

if not importlib.util.find_spec("numpy"):
    raise unittest.SkipTest("Requires NumPy")

import numpy as np
from tools.hair_overlay import inspect_layers


class Overlay(unittest.TestCase):
    def test_ignore_missing_and_allow_bangs(self):
        rgb = np.zeros((1,6,3),np.uint8)
        hair = np.array([[False,True,True,False,False,False]])
        depth = np.array([[1,1,3,np.nan,np.inf,0]])
        out, counts = inspect_layers(rgb,hair,np.ones_like(hair),depth,
                                     np.full(depth.shape,2),margin=.1)
        self.assertEqual(counts,dict(unexpected_cover=1,hidden_hair=1,valid=3,excluded=3))
        self.assertFalse(rgb.any())
        self.assertEqual(np.flatnonzero(out.any(axis=2)).tolist(),[0,2])
