import unittest
from pathlib import Path
import runpy

try:
    import numpy as np
    import scipy
    import PIL
except ImportError:
    np = None
else:
    face = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tools"/"fit_face.py"))


@unittest.skipIf(np is None, "Requires NumPy, Pillow and SciPy")
class LocalFit(unittest.TestCase):
    def setUp(self):
        # Nearby disconnected sheet stands in for a hair strand.
        y, x = np.mgrid[0:15,0:15]
        p = np.stack([x.ravel()*.002, .80+y.ravel()*.002, np.zeros(x.size)],axis=1)
        self.p = np.vstack([p,p+[0,0,-.001],[[0,0,0],[0,1,0]]])
        f = [[a,b,c] for i in range(210) if i%15<14
             for a,b,c in ((i,i+1,i+15),(i+15,i+1,i+16))]
        self.f = np.vstack([f,np.asarray(f)+225])
        self.obs = {"Chin":dict(usable=True,inliers=["front","right"],xyz=[.014,.814,.001])}

    def test_disconnected_strand_kept(self):
        out, report = face["fit"](self.p,self.f,self.obs)
        self.assertGreater(out[112,2],0)
        np.testing.assert_array_equal(out[225:], self.p[225:])
        gap = report["surface_gaps"]["Chin"]
        self.assertLess(gap["after_m"],gap["before_m"])

    def test_wrong_position_and_missing_evidence(self):
        for changes in (dict(xyz=[.02,.8,.02]),dict(usable=False),dict(inliers=["front","front"]),
                        dict(xyz=[float("nan"),.81,0]),dict(xyz=[.02,.2,.001])):
            with self.assertRaises(ValueError):
                face["fit"](self.p,self.f,{"Chin":dict(self.obs["Chin"], **changes)})

    def test_edge_solution(self):
        q, _ = face["closest"](self.p,self.f,np.array([.035,.81,.01]))
        np.testing.assert_allclose(q,[.028,.81,0],atol=1e-10)
