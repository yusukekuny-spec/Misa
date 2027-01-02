import importlib.util
from pathlib import Path
import unittest

if not importlib.util.find_spec("numpy"):
    raise unittest.SkipTest("Requires NumPy")

import numpy as np

HAVE = importlib.util.find_spec("scipy")
if HAVE:
    from tools import face_compare as fc, face_probe as probe, refine
    spec = importlib.util.spec_from_file_location("face_asset", Path(__file__).parent/"fake"/"face_asset.py")
    fake = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fake)

VIEW = dict(projection=[[1500., 0, 0, 320], [0, -1500., 0, 2260], [0, 0, 0, 1]], azimuth_deg=0)


def face(share, step=2, lift=0.):
    """A bent sheet with an even pattern of 2 mm bumps, of which `share` is kept, moved forward by `lift` metres."""
    def depth(x, y):
        return -((x-320)/900)**2+share*.002*np.sin(x/3.5)*np.sin(y/3.5)+lift
    xyz, _, _, faces = fake.sheet(170, 470, 160, 540, step, depth)
    return xyz, faces


@unittest.skipUnless(HAVE, "Requires SciPy")
class Compare(unittest.TestCase):
    def test_lost_relief_is_measured(self):
        found = {"master": face(1), "same": face(1), "half": face(.5, lift=.001), "none": face(0)}
        found["same"] = (found["same"][0], found["same"][1][:, ::-1])     # winding must not matter
        report, _ = fc.compare(found, VIEW, fake.MARKS, 2)
        self.assertEqual(len(report["regions"]), 8)
        for name in ("lips", "left cheek", "nose"):
            for view in ("front", "yaw_+45"):
                row = report["regions"][name][view]["stages"]
                with self.subTest(region=name, view=view):
                    self.assertAlmostEqual(row["same"]["relief_kept"], 1, places=6)
                    self.assertAlmostEqual(row["half"]["relief_kept"], .5, delta=.06)
                    self.assertAlmostEqual(row["none"]["relief_kept"], 0, delta=.06)
                    self.assertLess(row["same"]["p95_mm"], 1e-6)
                    self.assertAlmostEqual(row["half"]["signed_mm"], 1, delta=.35)

    def test_a_strand_in_front_is_not_the_face(self):
        a = face(1)
        lock = fake.sheet(364, 400, 300, 360, 2, lambda x, y: 0*x+.03)
        both = (np.concatenate((a[0], lock[0])), np.concatenate((a[1], lock[3]+len(a[0]))))
        report, _ = fc.compare({"master": both, "game": a}, VIEW, fake.MARKS, 2)
        row = report["regions"]["left eye"]["front"]
        self.assertLess(row["share"], .7)
        self.assertGreater(row["stages"]["game"]["relief_kept"], .97)

    def test_wrong_raw_model_is_refused(self):
        class M:
            pass
        a, b = M(), M()
        a.xyz = face(1)[0]
        b.xyz = a.xyz*1.8+[0, .2, .1]
        s, shift = fc.placement(a, b)
        np.testing.assert_allclose(a.xyz*s+shift, b.xyz, atol=1e-9)
        b.xyz = b.xyz+np.random.default_rng(1).normal(0, .01, b.xyz.shape)
        with self.assertRaisesRegex(ValueError, "does not match"):
            fc.placement(a, b)
