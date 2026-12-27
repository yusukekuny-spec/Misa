import unittest

import numpy as np

from tools.hair_patch import split_with_attributes
from tools.patch_motion import check_motion


class MotionTests(unittest.TestCase):
    def setUp(self):
        ring = [[1,0,0], [0,1,0], [-1,0,0], [0,-1,0]]
        faces = [[i, (i+1)%4, 4] for i in range(4)]
        faces += [[b,a,5] for a,b,_ in faces]
        self.parts = split_with_attributes(
            ring + [[0,0,2], [0,0,-2]], faces, range(4),
            point={"weights": [[.5,.5]]*4 + [[1.,0.], [0.,1.]]})
        self.frames = np.tile(np.eye(3,4), (2,2,1,1))

    def check(self, scalp=True):
        return check_motion(*self.parts, self.frames, tolerance=1e-7, scalp=scalp)

    def test_neck_rotation(self):
        self.frames[1,0,:2,:2] = [[0,-1],[1,0]]
        self.assertEqual(self.check(False), 0)
        self.assertEqual(self.check(), 0)
        self.parts[1][1]["point"]["weights"][0] = [1,0]
        with self.assertRaisesRegex(ValueError, "sample 1: seam gap"):
            self.check(False)

    def test_contact_despite_closed_seam(self):
        self.frames[1,1,2,3] = 4
        self.assertEqual(self.check(False), 0)
        with self.assertRaisesRegex(ValueError, "sample 1: scalp cap intersects"):
            self.check()

    def test_export_center(self):
        self.frames[1,1,0,3] = .5
        def trial(weights):
            return check_motion(*self.parts, self.frames, tolerance=1e-7,
                                scalp=True, center_weights=weights)
        self.assertEqual(trial([.5,.5]), 0)
        with self.assertRaisesRegex(ValueError, "sample 1: skinned cap center drift"):
            trial([1,0])
        with self.assertRaisesRegex(ValueError, "normalized"):
            trial([.5,.6])

    def test_invalid_evidence(self):
        for poses in ([], self.frames[:0], self.frames * np.nan):
            with self.assertRaises(ValueError):
                check_motion(*self.parts, poses, tolerance=0)
        for row in ([0,0], [-1,2], [1,np.inf]):
            self.parts[0][1]["point"]["weights"][0] = row
            with self.assertRaises(ValueError):
                self.check()
