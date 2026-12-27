"""Tests for near-frontal pupil proposals. No private art is used."""
import hashlib
import json
from pathlib import Path
import runpy
import tempfile
import unittest

tool = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tools"/"suggest_landmarks.py"))


class PupilProposal(unittest.TestCase):
    def setUp(self):
        try:
            import numpy
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest("Optional Pillow and NumPy")
        self.image, self.draw = Image, ImageDraw

    def illustration(self, points=((159,208),(227,207))):
        img = self.image.new("RGB", (400,400), "#d9b085")
        brush = self.draw.Draw(img)
        for x,y in points:
            for w,h,color in [(17,9,"white"), (7,7,"#91600f"), (4,4,"black")]:
                brush.ellipse((x-w,y-h,x+w,y+h),fill=color)
        return img

    def test_anatomical_sides(self):
        pair = tool["pupil_pair"](self.illustration())
        for label,expected in [("Right pupil",159), ("Left pupil",227)]:
            self.assertAlmostEqual(pair[label][0]*400, expected+.5, delta=1.5)

    def test_weak_ambiguous_and_unpaired(self):
        for points in [[], [(159,208)], [(159,191),(227,213)], [(159,181),(227,181),(159,228),(227,228)]]:
            self.assertEqual(tool["pupil_pair"](self.illustration(points)), {})
        blank = self.illustration().convert("RGBA")
        blank.putalpha(0)
        self.assertEqual(tool["pupil_pair"](blank), {})

    def pack(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        path = root/"hero_front.png"
        self.illustration().save(path)
        row = dict(source_pixels=[800,1000], source_sha256="a"*64, source_box_xywh=[100,20,400,400],
                   file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),pixels=[400,400])
        meta = dict(identity="hero", total_height_m=1.85)
        (root/"head.json").write_text(json.dumps(dict(schema="misa-head-1",views=dict(front=row),**meta)))
        v = dict(pixels=row["source_pixels"], sha256=row["source_sha256"], landmarks={"Chin":[.35,.36]})
        return root, dict(schema=1,views=dict(front=v),coordinates="normalized image xy, origin top left", **meta)

    def test_mapped_to_original_manual_priority(self):
        root, profile = self.pack()
        manual = profile["views"]["front"]["landmarks"]
        manual["Left pupil"] = [.41,.227]
        updated, added = tool["propose"](root,profile)
        self.assertEqual(added, ["Right pupil"])
        self.assertNotIn("Right pupil", manual)
        points = updated["views"]["front"]["landmarks"]
        self.assertAlmostEqual(points["Right pupil"][0],259.5/800,delta=.002)
        self.assertAlmostEqual(points["Right pupil"][1],228.5/1000,delta=.002)
        self.assertEqual(points["Left pupil"], manual["Left pupil"])
        self.assertEqual(tool["propose"](root,updated), (updated,[]))
        manual["Left pupil"] = [.33,.26]
        self.assertEqual(tool["propose"](root,profile), (profile,[]))

    def test_stale_reference(self):
        root, profile = self.pack()
        with self.assertRaises(ValueError):
            tool["propose"](root,dict(profile,identity="another"))
        (root/"hero_front.png").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError,"changed"):
            tool["propose"](root,profile)


if __name__ == "__main__":
    unittest.main()
