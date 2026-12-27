"""Synthetic reference-pack checks. Optional imaging dependencies are not needed for transform tests."""
import copy
import hashlib
import io
import json
from pathlib import Path
import runpy
import tempfile
import unittest
import zipfile

head = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "head_inputs.py"))


class IndexMapping(unittest.TestCase):
    def test_crop_projection_round_trip(self):
        v = dict(plane=[.4, -.3, -1.2, 1.3], pixels=[384, 512], flags=[], sha256="",
                 landmarks={"Chin": [.45, .25]}, masks={"Face": [[.45,.25], [.4,.22], [.44,.23]]})
        row = head["mapping"](v, (119,-7,152), 768)
        x,y = row["landmarks"]["Chin"]
        self.assertEqual([x,y], row["masks"]["Face"][0])
        a,b,c,d = row["plane"]
        self.assertAlmostEqual(a*x+b, .45*.4-.3)
        self.assertAlmostEqual(c*y+d, -.25*1.2+1.3)
        for axis, (old, new) in enumerate([(.45*384-.5, x*768-.5), (.25*512-.5, y*768-.5)]):
            forward = row["source_to_crop_index"][axis]
            backward = row["crop_to_source_index"][axis]
            self.assertAlmostEqual(forward[axis]*old+forward[2], new)
            self.assertAlmostEqual(backward[axis]*new+backward[2], old)


class HeadInputs(unittest.TestCase):
    def setUp(self):
        try:
            import numpy
            from PIL import Image
        except ImportError:
            self.skipTest("Optional Pillow and NumPy")
        self.image = Image
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name)/"kit.zip"
        self.out = Path(tmp.name)/"cropped"
        with zipfile.ZipFile(self.src, "w") as z:
            for name, x in [("front", 6), ("right", 45)]:
                im = Image.new("RGBA", (128,256))
                im.paste("red", (x,2,x+30,244))
                stream = io.BytesIO()
                im.save(stream, format="PNG")
                z.writestr("hero_"+name+".png", stream.getvalue())
        self.profile = head["reference"]["build"](head["reference"]["pictures"](self.src), "hero", 1.8)
        self.profile["views"]["front"]["landmarks"]["Chin"] = [.16,.16]

    def run_prep(self, identity="hero"):
        return head["prepare"](self.src, self.profile, self.out, identity, 256)

    def test_identity_and_input_validation(self):
        with self.assertRaisesRegex(ValueError, "Identity"):
            self.run_prep("villain")
        self.profile["views"]["front"]["sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "Changed"):
            self.run_prep()
        self.assertFalse(self.out.exists())

    def test_reject_invalid_points(self):
        self.profile["views"]["front"]["landmarks"]["Chin"] = [0,float("nan")]
        with self.assertRaisesRegex(ValueError,"landmark"):
            self.run_prep()

    def test_coordinates_and_existing_pack(self):
        self.profile["views"]["front"]["box"] = None
        before = copy.deepcopy(self.profile)
        pack = self.run_prep()
        self.assertEqual(self.profile, before)
        self.assertEqual(pack, json.loads((self.out/"head.json").read_text()))
        self.assertEqual(pack["missing"], ["left","back"])
        front = pack["views"]["front"]
        self.assertEqual(front["source_box_xywh"][2:], pack["views"]["right"]["source_box_xywh"][2:])
        self.assertLess(front["source_box_xywh"][0], 0)
        path = self.out/front["file"]
        with self.image.open(path) as tile:
            self.assertEqual(tile.size,(256,256))
            self.assertEqual(tile.getpixel((0,0))[3],0)
            x,y = front["landmarks"]["Chin"]
            self.assertEqual(tile.getpixel((int(256*x),int(256*y))), (255,0,0,255))
        with self.assertRaises(FileExistsError):
            self.run_prep()
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), front["sha256"])


if __name__ == "__main__":
    unittest.main()
