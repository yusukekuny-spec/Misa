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
    from tools import hairstyle, identity, refine
    from tests.test_hairstyle import character


@unittest.skipUnless(HAVE, "Requires SciPy")
class Identity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.blob = character()
        cls.record = dict(person="made up", identity=identity.describe(cls.blob))

    def test_hair_and_clothes_do_not_change_the_person(self):
        first, _ = hairstyle.scalp(self.blob)
        styles = [first, hairstyle.swap(first, character(shell=.121, hair=(200, 40, 40)))[0]]
        for style in styles:
            for colour in (None, .5):
                blob = style
                if colour:
                    m = refine.Model(style, "Hair")
                    m.doc["materials"][m.prim["material"]]["pbrMetallicRoughness"]["baseColorFactor"] = [colour]*3+[1]
                    blob = m.encode()
                result = identity.compare(self.record, blob)
                self.assertTrue(result["same_person"], result)
                self.assertEqual(result["look_again"], [])

    def test_order_of_points_does_not_matter(self):
        m = refine.Model(self.blob, "Body")
        r = np.random.default_rng(1)
        order = r.permutation(len(m.xyz))
        back = np.argsort(order)
        attrs = m.prim["attributes"]
        for k, ref in list(attrs.items()):
            a = m.doc["accessors"][ref]
            attrs[k] = m.append_array(m.read(ref, a["type"], (5126, 5121))[order], a["type"], a["componentType"], 34962)
        faces = back[m.faces][r.permutation(len(m.faces))]
        m.prim["indices"] = m.append_array(np.roll(faces, 1, axis=1).ravel().astype("<u4"), "SCALAR", 5125, 34963)
        self.assertEqual(identity.describe(m.encode()), self.record["identity"])

    def test_changes_are_named_with_what_follows(self):
        other = identity.compare(self.record, character(nose=.022))
        self.assertEqual((other["same_person"], other["changed"]), (False, ["face"]))
        self.assertIn("expressions", other["look_again"])
        self.assertNotIn("clothes fit", other["look_again"])
        paint = identity.compare(self.record, character(hair=(1, 2, 3)))
        self.assertEqual((paint["same_person"], paint["changed"], paint["look_again"]), (True, ["colours"], ["material approval"]))
        m = refine.Model(self.blob, "Body")
        names, _ = hairstyle.binds(m)
        data = m.read(m.doc["skins"][0]["inverseBindMatrices"], "MAT4").copy()
        data[names.index("Neck"), 13] += .01
        m.doc["skins"][0]["inverseBindMatrices"] = m.append_array(data, "MAT4", 5126)
        self.assertEqual(identity.compare(self.record, m.encode())["changed"], ["skeleton"])

    def test_snapshots(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            run = lambda *a: subprocess.run([sys.executable, str(ROOT/"tools/identity.py"), *map(str, a)], capture_output=True, text=True)
            (d/"a.glb").write_bytes(self.blob)
            (d/"b.glb").write_bytes(hairstyle.scalp(self.blob)[0])
            (d/"c.glb").write_bytes(character(nose=.022))
            self.assertEqual(run("record", "made up", d/"a.glb", d/"id.json").returncode, 0)
            names = []
            for f in "ab":
                r = run("snapshot", d/"id.json", d/(f+".glb"), d/"store")
                self.assertEqual(r.returncode, 0, r.stderr)
                names.append(json.loads(r.stdout)["kept_as"])
            self.assertEqual(run("restore", d/"store", names[0], d/"back.glb").returncode, 0)
            self.assertEqual((d/"back.glb").read_bytes(), self.blob)
            self.assertNotEqual(run("restore", d/"store", names[0], d/"back.glb").returncode, 0)      # never over a file
            self.assertNotEqual(run("snapshot", d/"id.json", d/"c.glb", d/"store").returncode, 0)
            kept = d/"store"/(names[1]+".glb")
            kept.write_bytes(kept.read_bytes()[:-4]+b"abcd")
            self.assertIn("damaged", run("restore", d/"store", names[1], d/"x.glb").stderr)
            self.assertNotEqual(run("restore", d/"store", "../a", d/"x.glb").returncode, 0)


if __name__ == "__main__":
    unittest.main()
