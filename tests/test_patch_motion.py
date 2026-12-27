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

    def test_cap_contact_within_drift_tolerance(self):
        # The ring moves halfway to joint 1. Its rebuilt fan clears the
        # lower pole by .01 while the joint-0 center touches that pole.
        self.frames[1,1,2,3] = .02
        self.parts[1][0].vertices = self.parts[1][0].vertices.astype(float)
        self.parts[1][0].vertices[-1,2] = -.02
        self.assertEqual(self.check(), 0)
        with self.assertRaisesRegex(ValueError, "sample 1: scalp cap intersects"):
            check_motion(*self.parts, self.frames, tolerance=.025, scalp=True,
                         center_weights=[1,0])

    def test_folded_center_even_with_large_tolerance(self):
        self.frames[1,1,0,3] = 3
        with self.assertRaisesRegex(ValueError, "sample 1: folded fan"):
            check_motion(*self.parts, self.frames, tolerance=2, scalp=True,
                         center_weights=[1,0])

    def test_neck_collapse_without_gap(self):
        # Halfway between identity and a half-turn the entire ring collapses.
        self.frames[1,0,:2,:2] = -np.eye(2)
        with self.assertRaisesRegex(ValueError, "sample 1: collapsed seam triangle"):
            self.check(False)

    def test_safe_nonuniform_skinning(self):
        self.frames[1,1,2,3] = .02
        self.assertEqual(check_motion(*self.parts, self.frames, tolerance=.025,
                                      scalp=True, center_weights=[1,0]), 0)

    def test_between_key_contact(self):
        from tools.patch_motion import check_clip
        frame = self.frames[0].copy()

        def sample(t):
            frame[1,2,3] = 16*t*(1-t)
            return frame

        def check(n):
            return check_clip(*self.parts, sample, [0,1], subdivisions=n,
                              tolerance=1e-7, scalp=True, center_weights=[.5,.5])
        self.assertEqual(check(1)["max_gap"], 0)
        with self.assertRaisesRegex(ValueError, "time 0.5: sample 2: scalp cap intersects"):
            check(4)

    def test_clip_samples_each_key_once(self):
        from tools.patch_motion import check_clip
        calls = []

        def sample(t):
            calls.append(t)
            return self.frames[0]

        result = check_clip(*self.parts, sample, [1,2,4], subdivisions=2, tolerance=0)
        self.assertEqual(result["samples"], 5)
        self.assertEqual(calls, [1,1.5,2,3,4])
        for keys, n in (([0,0],2), ([1,0],1), ([0,1],0), ([0,1],True)):
            with self.assertRaises(ValueError):
                check_clip(*self.parts, sample, keys, subdivisions=n, tolerance=0)

    def test_midpoint_neck_gap(self):
        from tools.patch_motion import check_clip
        self.parts[1][1]["point"]["weights"][0] = [1,0]

        def sample(t):
            pose = self.frames[0].copy()
            pose[0,0,3] = t*(1-t)
            return pose

        with self.assertRaisesRegex(ValueError, "time 0.5: sample 1: seam gap"):
            check_clip(*self.parts, sample, [0,1], subdivisions=2, tolerance=.01)

    def test_swap_preserves_donor_and_rebinds_root(self):
        from copy import deepcopy
        from tools.patch_motion import prepare_swap
        donor = deepcopy(self.parts)
        donor[0][0].vertices[-1,2] = 3
        donor[0][1]["point"]["weights"][0] = [1,0]
        # Donor tip has the same numeric ID as the recipient's lower pole.
        donor[0][0].source_vertices[-1] = 9
        self.parts[1][0].source_vertices[-1] = 9
        hair = prepare_swap(donor, self.parts, [(i,i) for i in range(4)], tolerance=0)
        self.assertNotIn(9, hair[0].source_vertices)
        self.assertEqual(hair[0].vertices[-1,2], 3)
        self.assertEqual(donor[0][1]["point"]["weights"][0,0], 1)
        self.frames[1,0,0,3] = .2
        self.assertEqual(check_motion(hair, self.parts[1], self.frames,
                                      tolerance=0, scalp=True), 0)

    def test_swap_rejects_partial_reversed_and_shifted_maps(self):
        from tools.patch_motion import prepare_swap
        for ids in ([0,1,2], [0,0,2,3], [0,3,2,1], [1,2,3,0]):
            with self.assertRaises(ValueError):
                prepare_swap(self.parts, self.parts, list(enumerate(ids)), tolerance=0)

    def test_contact_between_keys_away_from_roots(self):
        from tools.patch_motion import check_clip
        def sample(t):
            pose = self.frames[0].copy()
            pose[0,2,3] = -16*t*(1-t)
            return pose
        def check(n):
            return check_clip(*self.parts, sample, [0,1], subdivisions=n,
                              tolerance=0, contacts=True)
        self.assertEqual(check(1)["max_gap"], 0)
        with self.assertRaisesRegex(ValueError, "time 0.5: sample 1: surface contact"):
            check(2)

    def volume(self):
        return check_motion(*self.parts, self.frames, tolerance=0, scalp=True,
                            contacts=True, containment=True, center_weights=[.5,.5])

    def test_cap_and_inside_motion(self):
        self.parts[1][0].vertices[-1,2] = -6
        self.assertEqual(self.volume(), 0)
        # A moving tip reaches the fan before reaching the retained shell.
        self.frames[1,0,2,3] = -4
        with self.assertRaisesRegex(ValueError, "sample 1: hair touches scalp fan"):
            self.volume()
        self.frames[1,0,2,3] = -5
        with self.assertRaisesRegex(ValueError, "sample 1: enclosed hair"):
            self.volume()

    def test_volume_requires_surface_checks(self):
        with self.assertRaisesRegex(ValueError, "requires"):
            check_motion(*self.parts, self.frames, tolerance=0, containment=True)

    def test_detached_strand_in_closed_head(self):
        hair, attrs = self.parts[0]
        hair.vertices = np.vstack((hair.vertices, [[0,0,-.4],[.1,0,-.4],[0,.1,-.4]]))
        hair.faces = np.vstack((hair.faces, [5,6,7]))
        hair.source_vertices = np.append(hair.source_vertices, [10,11,12])
        hair.source_faces = np.append(hair.source_faces, 8)
        attrs["point"]["weights"] = np.vstack((attrs["point"]["weights"], [[1,0]]*3))
        with self.assertRaisesRegex(ValueError, "enclosed hair at local face 4"):
            self.volume()
        hair.vertices[-3:,2] = 3
        self.assertEqual(self.volume(), 0)
