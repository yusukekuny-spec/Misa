"""tools/camera_proof.py on a small made-up character. Run: python3 -m unittest tests.test_camera_proof"""
import importlib.util
import unittest

if not all(importlib.util.find_spec(m) for m in ("numpy", "PIL", "scipy")):
    raise unittest.SkipTest("Requires NumPy, Pillow and SciPy")     # Misa's own Python has them, the system's may not

import numpy as np

from tests.test_outfits import character
from tools import calibrate_views as cal, camera_proof as proof


class Proof(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.points,cls.faces = proof.surface(character())
        # Not the same from every side, or no outline could tell how far she is turned.
        cls.points = cls.points*[1,1,.6]+np.column_stack((.04*np.sin(9*cls.points[:,1]),0*cls.points[:,1],0*cls.points[:,1]))
        cls.head = cls.points[:,1]>cls.points[:,1].max()-.13*np.ptp(cls.points[:,1])

    def test_truth_is_no_error(self):
        a = proof.truth(self.points,"left",turn=2,fov=30)
        self.assertEqual(proof.error(self.points,self.head,a,a)["figure_worst"],0)
        b = a.copy()
        b[0] += 3*b[2]
        e = proof.error(self.points,self.head,a,b)
        self.assertAlmostEqual(e["figure_worst"],3000/np.ptp(cal.project(self.points,a)[:,1]),places=5)
        self.assertLess(e["inside_head_worst"],1e-6)

    def test_fine_search_is_closer(self):
        camera = dict(turn=2.3,fov=27.,size=.95,dx=5.,dy=-4.)
        coarse,_ = proof.trial(self.points,self.faces,self.head,"front",**camera)
        fine,_ = proof.trial(self.points,self.faces,self.head,"front",fine=True,**camera)
        self.assertGreater(fine["overlap"],coarse["overlap"])
        self.assertLess(fine["figure_worst"],coarse["figure_worst"])
        self.assertLess(fine["figure_worst"],4)

    def test_wrong_shape_only_changes_the_head(self):
        w = proof.wide_jaw(self.points,self.points[:,1].max(),np.ptp(self.points[:,1]))
        changed = (w!=self.points).any(1)
        self.assertTrue(changed.any())
        self.assertGreater(self.points[changed,1].min(),self.points[:,1].max()-.13*np.ptp(self.points[:,1]))


if __name__=="__main__":
    unittest.main()
