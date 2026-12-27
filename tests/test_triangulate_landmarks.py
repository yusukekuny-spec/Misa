"""Offline reconstruction checks using synthetic editor annotations."""
from pathlib import Path
import runpy
import unittest

try:
    import numpy as np
    import PIL
except ImportError:
    np = None
else:
    tools = Path(__file__).resolve().parents[1]/"tools"
    solve = runpy.run_path(str(tools/"triangulate_landmarks.py"))["triangulate"]
    calibrate = runpy.run_path(str(tools/"calibrate_views.py"))


@unittest.skipIf(np is None, "Requires NumPy")
class Triangulation(unittest.TestCase):
    def setUp(self):
        self.cams = dict(schema=1, mesh_sha256="a"*64, views={},
                         coordinates="glTF world XYZ1 to homogeneous pixel xyw, top-left origin, pixel centres at .5")
        self.profile = dict(schema=1, identity="hero", views={}, coordinates="normalized image xy, origin top left")
        self.xyz = np.array([.14, .82, .16])

    def add(self, view, yaw, fov=0, offset=0.):
        box = np.array([[-.4, 0, -.2], [.4,1,.2]])
        p = calibrate["projection"](box, yaw, fov)
        p[:2] = 650*p[:2] + np.array([[400.],[500.]])*p[2]
        uv = calibrate["project"](self.xyz[None], p)[0]/[800,1000] + offset
        meta = dict(pixels=[800,1000], sha256=str(len(self.cams["views"]))*64)
        self.cams["views"][view] = dict(meta, projection=p.tolist())
        self.profile["views"][view] = dict(meta, landmarks={"Nose tip":uv.tolist()})

    def point(self):
        return solve(self.cams, self.profile)["landmarks"]["Nose tip"]

    def test_mixed_perspective(self):
        self.add("front", 0)
        self.add("right", 270, 20)
        row = self.point()
        self.assertTrue(row["usable"])
        np.testing.assert_allclose(row["xyz"], self.xyz, atol=1e-9)
        self.assertLess(max(row["residual_px"].values()), 1e-7)

    def test_single_and_parallel(self):
        self.add("front", 0)
        self.assertIsNone(self.point()["xyz"])
        self.add("back", 180)
        self.assertFalse(self.point()["usable"])
        self.add("right", 3)
        self.assertIn("parallel", self.point()["flags"][0])

    def test_robust_exclusion(self):
        self.add("front", 0, 20)
        self.add("left", 90, 10)
        self.add("back", 180)
        self.add("right", 270, 10, .15)
        row = self.point()
        self.assertNotIn("right", row["inliers"])
        self.assertGreater(row["residual_px"]["right"], 100)
        np.testing.assert_allclose(row["xyz"], self.xyz)

    def test_joint_fit_resolves_opposing_observation_errors(self):
        for view, yaw in (("front", 0), ("left", 90), ("right", 270)):
            self.add(view, yaw)
        # Each side disagrees by 8 px with a pair-only estimate, but both
        # are within 4 px of the least-squares solution.
        for view in ("left", "right"):
            self.profile["views"][view]["landmarks"]["Nose tip"][0] += 4/800
        self.assertEqual(len(self.point()["inliers"]), 3)
        for view in ("left", "right"):
            self.profile["views"][view]["landmarks"]["Nose tip"][0] += 20/800
        self.assertIsNone(self.point()["xyz"])

    def test_bad_pair(self):
        self.add("front", 0)
        self.add("left", 90, 0, .12)
        self.assertFalse(self.point()["usable"])

    def test_reject_mismatches(self):
        self.add("front", 0)
        self.add("left", 90)
        for key, val in (("sha256", "f"*64), ("pixels", [600,800]), ("landmarks", {"Nose tip":[0, float("nan")]})):
            view = self.profile["views"]["left"]
            before = view[key]
            view[key] = val
            with self.assertRaises(ValueError):
                self.point()
            view[key] = before


if __name__ == "__main__":
    unittest.main()
