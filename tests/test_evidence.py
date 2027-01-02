import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

if not importlib.util.find_spec("numpy"):
    raise unittest.SkipTest("Requires NumPy")

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

HAVE = importlib.util.find_spec("scipy")
if HAVE:
    from tools import evidence


def figure(turn, seed=4):
    """A lopsided doll; `turn` moves its parts the way another camera would."""
    im = Image.new("RGBA", (300, 500))
    d = ImageDraw.Draw(im)
    r = np.random.default_rng(seed)
    d.ellipse((90, 20, 210, 150), fill=(220, 170, 140, 255))
    d.rectangle((100, 140, 200, 330), fill=(60, 80, 160, 255))
    d.rectangle((105, 320, 140, 480), fill=(40, 40, 50, 255))
    d.rectangle((160, 320, 195, 480), fill=(50, 40, 40, 255))
    for _ in range(26):
        x, y = r.uniform(100, 185), r.uniform(30, 440)
        w, h = r.uniform(6, 30, 2)
        x += turn*(r.uniform(-60, 60))
        d.ellipse((x, y, x+w, y+h), fill=(*[int(c) for c in r.integers(0, 255, 3)], 255))
    return im


@unittest.skipUnless(HAVE, "Requires SciPy")
class Evidence(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.asset = self.root/"doll_001"
        (self.asset/"reference").mkdir(parents=True)
        views = {}
        for i, v in enumerate(("front", "left", "back", "right")):
            figure(i*.6, 4+i).save(self.asset/"reference"/f"{v}.png")
            views[v] = f"assets/doll_001/reference/{v}.png"
        self.spec = dict(id="doll_001", engine="pixal3d_mv", views=views,
                         view_sha256={v: evidence.sha(self.asset/"reference"/f"{v}.png") for v in views})
        self.save()

    def save(self):
        (self.asset/"spec.json").write_text(json.dumps(self.spec))

    def test_inputs_are_not_evidence(self):
        r = evidence.assess(self.asset)
        self.assertEqual(r["independent_side_evidence"], "missing")
        self.assertTrue(r["views"]["profile_left"].startswith("input only"))
        self.assertEqual(r["views"]["oblique_left"], "missing")
        self.assertIn("reconstruction", r["inputs"]["left"]["stages"])
        self.spec["engine"] = "trellis2"
        self.save()
        self.assertEqual(evidence.assess(self.asset)["inputs"]["left"]["stages"], ["texture"])

    def test_copies_are_caught(self):
        left = Image.open(self.asset/"reference"/"left.png")
        cases = dict(same=left, mirror=left.transpose(Image.Transpose.FLIP_LEFT_RIGHT), small=left.resize((180, 300)),
                     head=left.crop((70, 10, 230, 200)), washed=ImageEnhance.Color(left).enhance(.5))
        for name, im in cases.items():
            with self.subTest(name):
                p = self.root/f"{name}.png"
                im.save(p)
                r = evidence.assess(self.asset, dict(oblique_left=p))
                self.assertEqual(r["extra"]["oblique_left"]["status"], "reused")
                self.assertEqual(r["extra"]["oblique_left"]["closest"], "left")
                self.assertEqual(r["views"]["oblique_left"], "missing")

    def test_new_pictures_need_the_owner(self):
        extra = {}
        for i, v in enumerate(("oblique_left", "oblique_right")):
            extra[v] = self.root/f"{v}.png"
            figure(.3, 40+i).save(extra[v])
        r = evidence.assess(self.asset, extra)
        self.assertEqual(r["independent_side_evidence"], "candidate")
        self.assertIn("owner confirms", r["views"]["oblique_left"])
        with self.assertRaises(ValueError):
            evidence.assess(self.asset, dict(sideways=extra["oblique_left"]))

    def test_changed_input_is_reported(self):
        figure(3, 99).save(self.asset/"reference"/"back.png")
        self.assertEqual(evidence.assess(self.asset)["inputs"]["back"]["state"], "changed since")
