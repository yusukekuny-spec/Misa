import hashlib
from pathlib import Path
import runpy
import tempfile
import unittest

try:
    import numpy
    from PIL import Image
except ImportError:
    Image = None

lab = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tools"/"character_lab.py"))


@unittest.skipIf(Image is None, "Needs Pillow and NumPy")
class Lab(unittest.TestCase):
    def test_head_plan_is_a_separate_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"head"
            root.mkdir()
            manifest = dict(total_height_m=1.8, views={})
            for i, view in enumerate(("front","left","back","right")):
                file = root/("actor_"+view+".png")
                im = Image.new("RGBA",(200,200))
                im.paste("blue",(44,18,150+i,181))
                im.save(file)
                manifest["views"][view] = dict(file=file.name, plane=[.2,0,-.3,.95],
                                             sha256=hashlib.sha256(file.read_bytes()).hexdigest())
            _, args, plan = lab["head_plan"](root,manifest,0,"bf16")
            self.assertEqual(args.variants,["pixal3d:bf16"])
            self.assertEqual(plan["seeds"],[0])
            self.assertAlmostEqual(plan["height"],.4374,places=3)
            self.assertFalse(args.output.exists())
            manifest["views"]["left"]["sha256"] = "0"*64
            with self.assertRaises(ValueError):
                lab["head_plan"](root,manifest,1,"int8")
