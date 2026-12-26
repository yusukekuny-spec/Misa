import os
import runpy
import unittest

m = runpy.run_path(os.environ["MISA_TARGET"])


class AMDPlanning(unittest.TestCase):
    def test_selection(self):
        for arches, expected in [(("gfx1103:xnack-", "gfx1100"), 1), (("gfx1033", "gfx1030"), 1),
                                 (("gfx1151", "gfx1103"), 0), (("", ""), 0), (("gfx1100", "gfx1030"), 0)]:
            devices = [dict(type="cuda", arch=a, vram_total=size << 20) for a, size in zip(arches, (32768, 12288))]
            hw = dict(engine_devices=dict(devices=devices))
            with self.subTest(arches=arches):
                self.assertEqual(m["best_torch_device"](hw), (expected, 2))
                self.assertEqual(m["pick_gpu"](hw)["vram_mb"], (32768, 12288)[expected])

    def detail(self, available, vendor="amd", unified=False, **overrides):
        settings = dict(m["DEFAULT_SETTINGS"], engine_3d="trellis2", **overrides)
        hw = dict(gpus=[dict(vendor=vendor, free_mb=available, unified=unified, vram_mb=24576)])
        p = m["compute_plan3d"](settings, hw, dict(free_mb=23000, vram_mode="normal"))
        return p["res"], p["texture_size"]

    def test_pressure(self):
        for free, res, tex in [(0,512,1024), (9999,512,1024), (10000,512,2048), (14000,1024,2048),
                               (19999,1024,2048), (20000,1536,2048), (None,1536,2048)]:
            with self.subTest(free=free):
                self.assertEqual(self.detail(free), (res, tex))

    def test_manual(self):
        self.assertEqual(self.detail(100, res3d=1536, texture_size_3d=2048), (1536, 2048))

    def test_exclusions(self):
        self.assertEqual(self.detail(100, unified=True), (1536, 2048))
        self.assertEqual(self.detail(100, vendor="nvidia"), (1536, 2048))


class Projection(unittest.TestCase):
    def test_blender_script(self):
        compile(m["BLENDER_SCRIPT"], "blender.py", "exec")
        compile(m["RIG_SCRIPT"], "rig.py", "exec")

    def test_depth_paths(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("requires NumPy from Blender or the test environment")
        script = m["BLENDER_SCRIPT"]
        scope = {"np": np}
        exec(script[script.index("def clear_projection("):script.index("def as_seen(")], scope)
        mask = np.zeros((7, 10), bool)
        mask[:, 4] = True
        move = np.zeros((7, 10, 2), np.float32)
        move[2, 1] = (6, 0)
        move[2, 7] = (-6, 0)
        move[3, 1] = (2, 1)
        move[4, 1] = (-2, 0)
        expected = ~mask
        expected[2, [1, 7]] = expected[4, 1] = False
        np.testing.assert_array_equal(scope["clear_projection"](mask, move), expected)

    def test_bake_retry(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("requires NumPy from Blender or the test environment")
        script = m["RIG_SCRIPT"]
        scope = {}
        exec(script[script.index("def merge_bake_pass("):script.index("def bake_textures(")], scope)
        merge = scope["merge_bake_pass"]
        first = np.array([[.5,.5,.1,1], [.5,.5,1,1], [0,0,1,0]], np.float32)
        second = np.array([[.4,.4,.9,1]] * 3, np.float32)
        best = np.zeros_like(first)
        self.assertEqual(merge(best, first, True), 1)
        self.assertEqual(merge(best, second, True), 2)
        np.testing.assert_array_equal(best[1], first[1])
        np.testing.assert_array_equal(best[[0,2]], second[[0,2]])
        self.assertEqual(merge(np.zeros_like(first), first, False), 2)


class RigQuality(unittest.TestCase):
    def test_triangle_fallback_loses_proxy_cut(self):
        check = m["rig_attachment_error"]
        report = dict(exported=True, split={"Right": 210})
        self.assertIn("right", check(report))
        self.assertIsNone(check(dict(report, quads={"faces": 28000})))
        self.assertIsNone(check(dict(exported=True)))
        self.assertIsNone(check(dict(report, exported=False)))
