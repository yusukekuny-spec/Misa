import unittest
from unittest.mock import patch
import importlib.util

if not importlib.util.find_spec("numpy"):
    raise unittest.SkipTest("Requires NumPy")

import numpy as np
from tools import face_detail as detail


class FaceDetail(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(5).integers(0,255,(200,200),dtype=np.uint8)
        self.valid = np.ones_like(self.image,dtype=bool)
        self.points = np.array([[70,70],[130,70],[100,106],[100,125]])

    def test_translation_not_mistaken_for_local_distortion(self):
        shifted = np.roll(self.image,(8,5),axis=(0,1))
        offsets,_ = detail.fit_offsets(self.image,shifted,self.valid,self.points,60)
        np.testing.assert_array_equal(offsets,[[5,8]]*4)

    def test_no_confident_match(self):
        for image in (np.zeros_like(self.image),np.roll(self.image,18,axis=1)):
            with self.assertRaises(ValueError):
                detail.fit_offsets(self.image,image,self.valid,self.points,60)

    def test_missing_eye_blocks_paint(self):
        self.valid[70,70] = False
        with self.assertRaises(ValueError):
            detail.fit_offsets(self.image,self.image,self.valid,self.points,60)

    def test_conflicting_matches(self):
        values = [dict(status="matched",correlation=.93,offset_px=[x,0]) for x in (0,1,0,12)]
        with patch.object(detail.refine,"feature_offset",side_effect=values):
            with self.assertRaisesRegex(ValueError,"Inconsistent"):
                detail.fit_offsets(self.image,self.image,self.valid,self.points,60)
