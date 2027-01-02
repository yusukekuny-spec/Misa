import unittest

import importlib.util

if not importlib.util.find_spec("numpy"):
    raise unittest.SkipTest("Requires NumPy")

import numpy as np

from tools.face_profile import FEATURES, propose


class FaceProfile(unittest.TestCase):
    def setUp(self):
        self.bands = dict(zip(FEATURES, [(0,1/3),(1/3,2/3),(2/3,1)]))
        self.mask = np.zeros((75,100), bool)
        for i, amplitude in enumerate((12,6,9)):
            for y in range(25):
                end = 50 + int(amplitude * max(0, 1-abs(y-12)/8))
                self.mask[i*25+y,10:end] = True

    def test_mirror_and_normalization(self):
        a = propose(self.mask, "right", self.bands)["candidates"]
        b = propose(self.mask[:,::-1], "left", self.bands)["candidates"]
        for i,name in enumerate(FEATURES):
            x,y = a[name]
            self.assertAlmostEqual(x+b[name][0], 1)
            self.assertEqual(y, b[name][1])
            self.assertLessEqual(abs(y*75-(12.5+i*25)),1)
            self.assertLessEqual(abs(x*100-(62,56,59)[i]),2)

    def test_abstains_per_feature(self):
        self.mask[12] = False
        self.mask[29,99] = True
        self.mask[60,93] = True
        result = propose(self.mask,"right",self.bands)
        self.assertFalse(result["candidates"])
        self.assertEqual([r["status"] for r in result["diagnostics"].values()],
                         ["missing_rows","clipped","multiple_contours"])

    def test_slope_spike_and_ambiguous_peaks(self):
        mask = np.arange(100)[None,:] < (20+np.arange(75))[:,None]
        mask[12,:60] = True
        mask[25:50] = False
        mask[25:50,:40] = True
        for y in (30,40):
            mask[y:y+3,:50] = True
        report = propose(mask, "right", self.bands)
        self.assertEqual(report["diagnostics"]["Nose tip"]["status"], "weak_contour")
        self.assertEqual(report["diagnostics"]["Upper lip"]["status"], "ambiguous_peak")
        self.assertFalse(report["candidates"])

    def test_invalid_or_insufficient(self):
        for bad in ({"Nose tip":[0,2]}, {"Unknown":[0,1]},
                    {"Chin":[.1,.3],"Upper lip":[.2,.5]}, {"Chin":[0,np.nan]}):
            with self.assertRaises(ValueError):
                propose(self.mask,"right",bad)
        with self.assertRaises(ValueError):
            propose(self.mask.astype(float),"right",self.bands)
        result = propose(self.mask,"left",{"Chin":[0,.03]})
        self.assertEqual(result["diagnostics"]["Chin"]["status"],"insufficient_resolution")


class Review(unittest.TestCase):
    def setUp(self):
        import hashlib
        fixture = FaceProfile()
        fixture.setUp()
        self.mask = fixture.mask
        self.bands = fixture.bands
        self.mask[37] = False
        self.review = dict(side="right", pixels=[100,75], source="blind_manual",
                           mask_sha256=hashlib.sha256(self.mask.astype("uint8").tobytes()).hexdigest(),
                           landmarks={"Nose tip":[.57,12.5/75],"Upper lip":[.55,.5],"Chin":None})

    def test_miss_and_unexpected(self):
        from tools.face_profile import compare_review
        results = compare_review(self.mask,"right",self.bands,self.review)
        self.assertEqual(results["Upper lip"]["status"],"miss")
        self.assertEqual(results["Chin"]["status"],"unexpected_proposal")
        self.assertGreater(results["Nose tip"]["dx_px"],2)
        self.review["landmarks"]["Upper lip"]=None
        self.assertEqual(compare_review(self.mask,"right",self.bands,self.review)["Upper lip"]["status"],
                         "correct_abstention")

    def test_wrong_evidence(self):
        from tools.face_profile import compare_review
        for attr,value in [("source","automatic"),("mask_sha256","stale"),("pixels",[75,100]),
                           ("side","left"),("landmarks",{})]:
            with self.assertRaises(ValueError):
                compare_review(self.mask,"right",self.bands,{**self.review,attr:value})
