"""Which way up is a normal map? The check inside Misa's Blender step, run here without Blender."""
import ast
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

HERE = Path(__file__).parent


@unittest.skipUnless(importlib.util.find_spec("scipy"), "Requires NumPy, Pillow and SciPy")
class Relief(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import os
        import numpy as np
        from tools import normal_rebuild
        app = ast.parse(Path(os.environ.get("MISA_TARGET") or HERE.parent/"misa.py").read_text(encoding="utf-8"))
        script = next(n.value.value for n in app.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "BLENDER_SCRIPT")
        fn = next(n for n in ast.parse(script).body if getattr(n, "name", "") == "reversed_relief")
        names = dict(json=json, np=np)
        exec(compile(ast.Module([fn], []), "blender", "exec"), names)
        cls.check = staticmethod(names["reversed_relief"])
        spec = importlib.util.spec_from_file_location("face_asset", HERE/"fake"/"face_asset.py")
        cls.fake = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.fake)
        cls.mesh = cls.fake.build()
        cls.tan = normal_rebuild.tangents(*(a.astype(float) for a in cls.mesh[:3]), cls.mesh[3])
        cls.flat = np.full((16, 16, 3), 128, np.uint8)

    def model(self, tangent, normal=True):
        blob = self.fake.glb(*self.mesh, self.flat, self.flat if normal else None, tangent)
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        path = Path(d.name)/"m.glb"
        path.write_bytes(blob)
        return str(path)

    def test_standard_is_left_alone(self):
        self.assertEqual(self.check(self.model(self.tan)), ([], [1]))

    def test_reversed_is_found(self):
        self.assertEqual(self.check(self.model(self.tan*[1, 1, 1, -1])), ([1], []))

    def test_mostly_reversed_is_not_enough(self):
        mixed = self.tan.copy()
        mixed[:len(mixed)*3//4, 3] *= -1
        self.assertEqual(self.check(self.model(mixed)), ([], [1]))

    def test_nothing_to_judge(self):
        self.assertEqual(self.check(self.model(None)), ([], []))
        self.assertEqual(self.check(self.model(self.tan, normal=False)), ([], []))
