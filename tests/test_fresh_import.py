import copy
import importlib.util
import os
from pathlib import Path
import shutil
import tempfile
import unittest

HAVE = importlib.util.find_spec("scipy")
if HAVE:
    from tools import fresh_import
    from tests.test_motion import person


@unittest.skipUnless(HAVE, "Requires SciPy")
class FreshImport(unittest.TestCase):
    def setUp(self):
        self.want = fresh_import.expected(person())
        m = self.want["meshes"]["Body"]
        self.got = dict(meshes=dict(Body=dict(surfaces=[dict(triangles=m["triangles"], points=9, material=True, textures=dict(albedo_texture=[4, 4]), bad_normals=0, skinned=True)],
                                              shapes=[], low=m["low"], high=m["high"], skin=True)),
                        clips=dict(walk=dict(seconds=1, tracks=7, loops=True)), skeletons=[self.want["bones"]])

    def test_every_loss_is_noticed(self):
        self.assertEqual(fresh_import.compare(self.want, self.got), [])
        def body(k, v): return lambda g: g["meshes"]["Body"].update({k: v})
        def surface(k, v): return lambda g: g["meshes"]["Body"]["surfaces"][0].update({k: v})
        for change, word in ((lambda g: g["meshes"].clear(), "did not arrive"), (surface("triangles", 1), "triangles"), (surface("textures", {}), "albedo"),
                             (surface("bad_normals", 3), "bad normals"), (surface("material", False), "material"), (body("skin", False), "skeleton"),
                             (body("high", [9, 9, 9]), "size"), (body("shapes", ["x"]), "blend"), (lambda g: g["clips"].clear(), "clip missing"),
                             (lambda g: g["clips"]["walk"].update(seconds=1.25), "lasts"), (lambda g: g["clips"]["walk"].update(loops=False), "loop"),
                             (lambda g: g["skeletons"][0].pop("Head"), "Head: bone missing"), (lambda g: g["skeletons"].append({}), "2 skeletons")):
            got = copy.deepcopy(self.got)
            change(got)
            found = fresh_import.compare(self.want, got)
            self.assertTrue(any(word in x for x in found), (word, found))

    @unittest.skipUnless(os.environ.get("MISA_GODOT") or shutil.which("godot"), "Requires Godot")
    def test_real_import(self):
        with tempfile.TemporaryDirectory() as d:
            report = fresh_import.run(person(), Path(d)/"out", os.environ.get("MISA_GODOT") or shutil.which("godot"))
            self.assertTrue(report["passed"], report["problems"])
            self.assertEqual(report["bones"], [19])


if __name__ == "__main__":
    unittest.main()
