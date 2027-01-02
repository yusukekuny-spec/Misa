import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

if not importlib.util.find_spec("numpy"):
    raise unittest.SkipTest("Requires NumPy")

import numpy as np

HAVE = importlib.util.find_spec("scipy")
ROOT = Path(__file__).parent.parent
if HAVE:
    from tools import compose, face_paint, refine
    spec = importlib.util.spec_from_file_location("face_asset", Path(__file__).parent/"fake"/"face_asset.py")
    fake = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fake)


@unittest.skipUnless(HAVE, "Requires SciPy")
class Compose(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = tempfile.TemporaryDirectory()
        cls.addClassCleanup(d.cleanup)
        cls.root = Path(d.name)
        cls.asset = fake.write(cls.root/"asset")
        face_paint.run(cls.asset, cls.root/"paint", size=2048)
        made = cls.call("live_eyes.py", cls.asset, cls.root/"paint", cls.root/"eyes")
        assert made.returncode == 0, made.stderr
        cls.source, = (cls.asset/"exports").glob("*_rigged.glb")
        cls.model = refine.Model(cls.source.read_bytes())
        # The fringe is the separate sheet that lies in front of the face; it starts where the triangles jump.
        first = cls.fringe = len(fake.sheet(fake.MID-140, fake.MID+140, fake.EYE-170, fake.EYE+190, 2, fake.head)[3])
        cls.plan = dict(source_sha256=cls.model.digest, parts=dict(Hair=list(range(first, len(cls.model.faces)))))
        (cls.root/"hair.json").write_text(json.dumps(cls.plan))
        cls.done = cls.call("compose.py", cls.asset, cls.root/"all", "--paint", cls.root/"paint", "--eyes", cls.root/"eyes", "--hair", cls.root/"hair.json")
        assert cls.done.returncode == 0, cls.done.stderr
        cls.blob = (cls.root/"all"/"combined-preview.glb").read_bytes()
        cls.report = json.loads((cls.root/"all"/"report.json").read_text())

    @classmethod
    def call(cls, tool, *args):
        return subprocess.run([sys.executable, str(ROOT/"tools"/tool), *map(str, args)], capture_output=True, text=True)

    def test_every_triangle_keeps_its_corners(self):
        c = self.report["carried_over"]
        cut = sum(e["triangles_cut"] for e in json.loads((self.root/"eyes"/"report.json").read_text())["eyes"].values())
        self.assertEqual(c["changed"], 0)
        self.assertEqual(c["kept"], c["original_triangles"]-cut)
        self.assertEqual(self.report["parts"]["Hair"]["triangles"]+self.report["parts"]["Hair"]["cut_by_eyes"], len(self.plan["parts"]["Hair"]))

    def test_a_changed_corner_is_noticed(self):
        blob = bytearray(self.blob)
        body = refine.Model(self.blob, "Body")
        a = body.doc["accessors"][body.attrs["TEXCOORD_0"]]
        at = len(blob)-len(body.bin)+body.doc["bufferViews"][a["bufferView"]]["byteOffset"]+8*int(body.faces[0, 0])
        blob[at] ^= 1
        self.assertGreater(compose.carried_over(self.model, bytes(blob), ["Hair"])["changed"], 0)

    def test_each_layer_can_be_taken_back(self):
        back = self.report["taking_back"]
        digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        self.assertEqual(back["without anything"], digest(self.source))
        self.assertEqual(back["without hair"], digest(self.root/"eyes"/"eyes-preview.glb"))
        self.assertEqual(self.report["original"], digest(self.source))
        only = self.call("compose.py", self.asset, self.root/"only-hair", "--hair", self.root/"hair.json")
        self.assertEqual(only.returncode, 0, only.stderr)
        self.assertEqual(back["without eyes and paint"], digest(self.root/"only-hair"/"combined-preview.glb"))

    def test_motion_numbers(self):
        m = self.report["motion"]["worst"]
        self.assertEqual(set(m), {"the character's clips", "head turned further"})
        for group in m.values():
            for name in ("LeftEye", "RightEye"):
                self.assertLess(group[name+": how deep the lids enter the ball, mm"]["worst"], -.1)
            self.assertLess(group["lids: change of the distance to the skin under the rim, mm"]["worst"], .01)

    def test_a_loose_lid_and_a_sliding_root_are_noticed(self):
        """Give the lids half of the neck: rim, ball and head no longer move together."""
        names = [n.get("name") for n in self.model.doc["nodes"]]
        self.assertIn("Neck", names)
        m = refine.Model(self.blob, "Lids")
        w = m.read(m.attrs["WEIGHTS_0"], "VEC4").copy()
        w[:] = [.5, .5, 0, 0]
        m.attrs["WEIGHTS_0"] = m.append_array(w, "VEC4", 5126)
        j = np.tile(np.array([0, 1, 0, 0], "u1"), (len(w), 1))
        m.attrs["JOINTS_0"] = m.append_array(j, "VEC4", 5121)
        radius = {k: v["radius_mm"]/1000 for k, v in json.loads((self.root/"eyes"/"report.json").read_text())["eyes"].items()}
        worst = compose.motion(m.encode(), ["Hair"], True, radius)["worst"]["head turned further"]
        self.assertGreater(max(worst[b+": how deep the lids enter the ball, mm"]["worst"] for b in compose.BALLS), 1)
        self.assertGreater(worst["lids: change of the distance to the skin under the rim, mm"]["worst"], 1)

    def test_crossings(self):
        flat = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], float)
        through = np.array([[[.2, .2, -1], [.2, .2, 1], [.3, .3, 1]]], float)
        self.assertEqual(compose.crossings(flat, through), 1)
        self.assertEqual(compose.crossings(flat, through+[0, 0, 5]), 0)
        self.assertEqual(compose.crossings(flat, through+[2, 0, 0]), 0)

    def test_refusals(self):
        out = self.root/"never"
        self.assertIn("at least one", self.call("compose.py", self.asset, out).stderr)
        self.assertIn("pass its folder", self.call("compose.py", self.asset, out, "--eyes", self.root/"eyes").stderr)
        (self.root/"stale.json").write_text(json.dumps(dict(self.plan, source_sha256="0"*64)))
        self.assertIn("another rig", self.call("compose.py", self.asset, out, "--hair", self.root/"stale.json").stderr)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
