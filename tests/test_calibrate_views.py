"""Synthetic camera and clipping checks. Do not require saved characters."""
import io
from pathlib import Path
import runpy
import unittest

try:
    import numpy as np
    from PIL import Image
except ImportError:
    np = None
else:
    cal = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tools"/"calibrate_views.py"))


@unittest.skipIf(np is None, "Requires NumPy and Pillow")
class Calibration(unittest.TestCase):
    def test_triangle_union_and_frame_clip(self):
        uv = np.array([[-5,2], [4,2], [4,7], [-5,7]], float)
        triangles = np.array([[0,1,2], [0,2,3], [3,2,0], [2,2,2]])
        expected = np.zeros((6,7),bool)
        expected[2:, :4] = True
        np.testing.assert_array_equal(cal["silhouette"](uv, triangles, expected.shape), expected)

    def test_camera_axes(self):
        points = np.array([[0.,0.,0.], [0.,1.,0.], [0.,0.,1.], [1.,0.,0.]])
        for angle, axis, sign in ((0,3,1), (90,2,-1), (180,3,-1), (270,2,1)):
            uv = cal["project"](points, cal["projection"](points, angle, 0))
            self.assertAlmostEqual(uv[axis,0]-uv[0,0], sign)
            self.assertAlmostEqual(uv[1,1]-uv[0,1], -1)

    def test_fit_and_original_pixel_matrix(self):
        points = np.array([[-.3,0,.2],[.3,0,.2],[.15,1,-.2],[-.15,1,-.2]])
        triangles = np.array([[0,1,2],[0,2,3]])
        target = cal["silhouette"](points[:, :2]*[100,-100]+[70,110], triangles, (120,160))
        row, fit = cal["fit"](points, triangles, target, "front", (480,360))
        self.assertGreaterEqual(row["fitted_iou"], row["nominal_iou"])
        self.assertGreater(row["fitted_iou"], .99)
        uv = cal["project"](points, np.array(row["projection"]))/3
        np.testing.assert_array_equal(cal["silhouette"](uv, triangles, target.shape), fit)

    def test_transparent_foreground(self):
        im = Image.new("RGBA", (80,120))
        im.paste("black", (33,20,53,100))
        f = io.BytesIO()
        im.save(f, "PNG")
        mask, size = cal["foreground"](f.getvalue())
        self.assertEqual(size,(80,120))
        self.assertEqual(mask.sum(), 1600)

    def test_reject_bad_glb(self):
        with self.assertRaises(ValueError):
            cal["mesh"](bytes(32))


if __name__ == "__main__":
    unittest.main()
