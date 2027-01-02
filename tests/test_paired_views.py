import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if not importlib.util.find_spec("numpy"):
    raise unittest.SkipTest("Requires NumPy")

import numpy as np

HAVE = importlib.util.find_spec("scipy") and importlib.util.find_spec("PIL")
if HAVE:
    from PIL import Image
    from tools import paired_views as pv
    from tests.test_hairstyle import character, MID


@unittest.skipUnless(HAVE, "Requires SciPy and Pillow")
class PairedViews(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = tempfile.TemporaryDirectory()
        cls.addClassCleanup(d.cleanup)
        cls.root = Path(d.name)
        cls.blob = character()
        cls.plan, cls.index = pv.run(cls.blob, cls.root/"a", "x", size=128, yaws=(0, 90, 200), without="Hair")

    def read(self, name, folder="a"):
        return np.array(Image.open(self.root/folder/(name+".png")))

    def test_complete_exact_and_repeatable(self):
        self.assertEqual(len(self.index["pictures"]), 6)
        self.assertLess(max(p["depth_error_mm"] for p in self.index["pictures"]), .1)
        again = pv.run(self.blob, self.root/"b", "x", size=128, yaws=(0, 90, 200), without="Hair")[1]
        self.assertEqual(again, self.index)

    def test_pictures_show_the_right_side(self):
        number = {v: int(k) for k, v in self.plan["parts"].items()}
        front, back = self.read("full-000-part"), self.read("full-200-part")
        self.assertGreater((front == number["Body"]).sum(), 3*(back == number["Body"]).sum())
        self.assertFalse((self.read("without-Hair-000-part") == number["Hair"]).any())
        # The nose points at the camera from the front, and to the right of the picture at a camera on the character's right.
        cam = self.plan["cameras"][0]
        xy, _ = pv.to_camera([MID+[0, -.011, .128]], cam)
        x, y = np.round(xy[0]).astype(int)
        normal = self.read("full-000-normal")[y, x]/127.5-1
        self.assertGreater(normal[2], .7)
        side = pv.to_camera([MID, MID+[0, 0, .128]], self.plan["cameras"][1])[0]
        self.assertLess(side[1, 0], side[0, 0])

    def test_there_and_back(self):
        r = np.random.default_rng(3)
        cam = pv.view(33, 20, [1, 2, 3], 2, 500)
        p = r.random((50, 3))
        np.testing.assert_allclose(pv.to_model(*pv.to_camera(p, cam), cam), p, atol=1e-9)

    def test_wrong_files_are_noticed(self):
        def spoil(kind, change):
            real = pv.save
            def save(folder, name, *a):
                real(folder, name, *a)
                path = folder/f"{name}-{kind}.png"
                Image.fromarray(change(np.array(Image.open(path)))).save(path)
            return patch.object(pv, "save", save)
        for i, (kind, change, why) in enumerate((("depth", lambda a: np.where(a > 0, a+300, 0).astype(np.uint16), "off the surface"),
                                                 ("part", lambda a: np.roll(a, 3, 1), "disagree"), ("normal", lambda a: a//2, "length one"))):
            out = self.root/f"bad{i}"
            with spoil(kind, change), self.assertRaisesRegex(ValueError, why):
                pv.run(self.blob, out, "x", size=128, yaws=(0,))
            self.assertTrue((out/"plan.json").exists())
            with self.assertRaisesRegex(ValueError, "never finished"):
                pv.verify(out)

    def test_a_finished_set_is_guarded(self):
        pv.run(self.blob, self.root/"c", "x", size=64, yaws=(0,))
        pv.verify(self.root/"c")
        self.assertFalse(json.loads((self.root/"c"/"plan.json").read_text())["training_allowed"])
        (self.root/"c"/"full-000-colour.png").unlink()
        with self.assertRaisesRegex(ValueError, "missing or changed"):
            pv.verify(self.root/"c")


if __name__ == "__main__":
    unittest.main()
