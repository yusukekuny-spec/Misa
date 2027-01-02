"""tools/hair_pilot.py without training: drawing, plan, measures and cost. Run: python3 -m unittest tests.test_hair_pilot"""
import json
import tempfile
import importlib.util
import unittest
from pathlib import Path

if not all(importlib.util.find_spec(m) for m in ("numpy", "PIL", "scipy")):
    raise unittest.SkipTest("Requires NumPy, Pillow and SciPy")     # Misa's own Python has them, the system's may not

import numpy as np

from tools import hair_pilot as pilot


class Pilot(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)/"run"

    def test_drawing_is_repeatable_and_pairs_match(self):
        a,b = pilot.draw(3,0),pilot.draw(3,0)
        for x,y in zip(a,b):
            np.testing.assert_array_equal(x,y)
        self.assertFalse(np.array_equal(a[0],pilot.draw(4,0)[0]))
        bare = pilot.draw(3,0,hair=False)
        self.assertTrue((a[1]==2).any())
        self.assertFalse((bare[1]==2).any())
        # Away from the hair both pictures show the same; the noise is drawn from the same numbers.
        from scipy.ndimage import binary_dilation
        other = ~binary_dilation(a[1]==2,iterations=2)
        # (A strand thinner than half a pixel shows a little without being the largest part of it.)
        self.assertLess((a[0][other]!=bare[0][other]).any(1).mean(),.005)

    def test_plan_is_frozen_and_people_do_not_mix(self):
        p = pilot.plan(self.folder,40,2,3,0)
        self.assertEqual(p,pilot.read_plan(self.folder))
        out = pilot.render(self.folder)
        self.assertEqual(out["pictures"],120)
        sets = {s:set(pilot.gather(self.folder,p,s)[2]) for s in ("train","validation","test")}
        self.assertFalse(sets["train"]&sets["test"] or sets["train"]&sets["validation"] or sets["validation"]&sets["test"])
        self.assertEqual(sum(map(len,sets.values())),40)
        # One changed picture file, or one changed line of the plan, stops everything after it.
        one = next(n for n,s in p["people"].items() if s=="test")
        file = self.folder/"data"/(one+".npz")
        file.write_bytes(file.read_bytes()+b"x")
        with self.assertRaisesRegex(ValueError,"was changed"):
            pilot.gather(self.folder,p,"test")
        p["people"][one] = "train"
        (self.folder/"plan.json").write_text(json.dumps(p))
        with self.assertRaisesRegex(ValueError,"changed after"):
            pilot.read_plan(self.folder)

    def test_measures(self):
        b = np.zeros((40,40),bool)
        b[10:30,10:30] = True
        self.assertEqual(pilot.measures(b,b),dict(overlap=1.,edge=0.))
        a = np.roll(b,2,axis=1)
        m = pilot.measures(a,b)
        self.assertAlmostEqual(m["overlap"],18/22)
        self.assertLess(m["edge"],2)
        b[2:38,34:36] = True
        self.assertAlmostEqual(pilot.measures(a,b)["thin"],0)

    def test_fixed_rule_finds_plain_hair(self):
        scores = []
        for i in range(12):
            image,part,_ = pilot.draw(i,0)
            scores.append(pilot.overlap(pilot.fixed_rule(image),part==2))
        self.assertGreater(np.median(scores),.5)

    def test_cost(self):
        r = dict(price_per_kwh=.2,watts=300,hours_per_attempt=.5,accepted_share=[1,.5,.25],review_hours_per_attempt=.25,your_hour_is_worth=20,
                 equipment_price=1000,equipment_years=4,busy_hours_per_year=500)
        out = pilot.cost(r)
        self.assertAlmostEqual(out["low"]["total"],.03+.25+5)
        self.assertAlmostEqual(out["high"]["total"],4*5.28,places=2)
        self.assertEqual(out["largest_part"],"people")
        with self.assertRaisesRegex(ValueError,"Missing: watts"):
            pilot.cost({k:v for k,v in r.items() if k!="watts"})


if __name__=="__main__":
    unittest.main()
