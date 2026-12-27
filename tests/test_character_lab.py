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

    def test_holdout_keeps_original(self):
        profile = {"views":{"left":{"landmarks":{"Chin":[.5,.6]},"pixels":[500,500]}}}
        trial = lab["exclude_marks"](profile,"left")
        self.assertEqual(trial["views"]["left"],{"landmarks":{},"pixels":[500,500]})
        self.assertIn("Chin",profile["views"]["left"]["landmarks"])
        with self.assertRaises(ValueError):
            lab["exclude_marks"](profile,"right")

    def test_no_cancellation_across_regions(self):
        target = numpy.ones((10,2),dtype=bool)
        a,b = target.copy(),target.copy()
        a[0,0] = b[-1,0] = False
        result = lab["scores"](target,a,b)
        self.assertEqual(result["full"],dict(corrected=1,regressed=1))
        self.assertEqual(result["upper"],dict(corrected=1,regressed=0))

    def test_profile_outer_edges_and_missing_rows(self):
        uv = numpy.array([[1., 0], [9., 0], [1., 10], [9., 10]])
        marks = {"Chin": [.2, .5], "Upper lip": [.8, .5], "Nose tip": [.5, 1.]}
        def measure(side):
            return lab["profile_errors"](side, marks, [10, 10], [[0, 1, 2], [1, 2, 3]],
                                         uv, uv + [1., 0])
        self.assertEqual(measure("left")["Chin"]["delta_px"], -1.)
        self.assertEqual(measure("right")["Upper lip"]["delta_px"], 1.)
        self.assertEqual(measure("right")["Nose tip"]["status"], "missing_contour")
