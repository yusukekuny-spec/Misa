"""Regression cases do not need private character assets or a GPU."""
import ast
import math
import os
import runpy
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

app = runpy.run_path(os.environ["MISA_TARGET"])


class CharacterMenu(unittest.TestCase):
    def test_height_is_local(self):
        create = app["new_character"]
        rt = app["RT"]
        before = dict(rt.overrides)
        settings = dict(app["DEFAULT_SETTINGS"], kind_3d="object")
        with patch.dict(create.__globals__, ask=lambda *_: "1.66"):
            result = create(settings, {}, lambda *_: dict(rt.overrides))
        self.assertEqual((result["kind_3d"], result["size_axis_3d"], result["size_m"]),
                         ("character", "height", "1.66"))
        self.assertEqual(rt.overrides, before)
        self.assertEqual(settings["kind_3d"], "object")

    def test_cancel_restores_overrides(self):
        create = app["new_character"]
        before = dict(app["RT"].overrides)
        def cancel(*args):
            raise KeyboardInterrupt
        with patch.dict(create.__globals__, ask=lambda *_: "1.8"):
            with self.assertRaises(KeyboardInterrupt):
                create(app["DEFAULT_SETTINGS"], {}, cancel)
        self.assertEqual(before, app["RT"].overrides)


class Motion(unittest.TestCase):
    def test_one_bad_frame_and_fractional_key(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("needs NumPy")
        node = next(n for n in ast.parse(app["RIG_SCRIPT"]).body if getattr(n, "name", "") == "scan_motion")
        scene = NS(frame_current=12, frame_subframe=.25)
        def set_frame(t, subframe=0):
            scene.frame_current, scene.frame_subframe = t, subframe
        scene.frame_set = set_frame
        anim = NS(action=None, use_nla=True)
        act = NS(name="test", frame_range=(0, 9), fcurves=[NS(keyframe_points=[NS(co=NS(x=3.5))])])
        def positions(mesh):
            x = 4 if mesh.animated and scene.frame_current + scene.frame_subframe == 7 else 1
            return np.array([[0.,0.,0.], [x,0.,0.]])
        obj = NS(data=NS(animated=False), evaluated_get=lambda dg: NS(data=NS(vertices=[0,1], animated=True)))
        scope = dict(math=math, np=np, edges_np=lambda _: np.array([[0,1]]), verts_np=positions,
                     bpy=NS(context=NS(scene=scene, evaluated_depsgraph_get=lambda: None)))
        exec(compile(ast.Module(body=[node], type_ignores=[]), "rig", "exec"), scope)
        r = scope["scan_motion"](obj, NS(animation_data=anim), [act])["test"]
        self.assertEqual((r["samples"], r["frame"], r["worst"], r["max_count"]), (11, 7, 4, 1))
        self.assertEqual((scene.frame_current, scene.frame_subframe, anim.action, anim.use_nla),
                         (12, .25, None, True))


class MemoryTelemetry(unittest.TestCase):
    def test_missing_or_ambiguous_devices_are_not_zero_free(self):
        meter = app["MemSampler"]({})
        card = dict(type="cuda", name="GPU A", vram_total=1024 << 20)
        meter.sample({"devices": [card]}, 1)
        meter.sample({"devices": [card, card]}, 2)
        self.assertIsNone(meter.peak_used)
        for t, free in [(3, 800), (4, 100), (6, 300)]:
            meter.sample({"devices": [dict(card, vram_free=free << 20)]}, t)
        meter.sample({"devices": [dict(card, name="GPU B", vram_free=0)]}, 7)
        self.assertEqual(meter.peak_used, 924)
        info = meter.summary()
        self.assertEqual((info["samples"], info["missed"], info["longest_gap_s"]), (3, 3, 2))
        self.assertEqual(info["first_free_mib"], 800)


class PortraitTests(unittest.TestCase):
    def test_neck_framing_scales_with_character(self):
        node = next(n for n in ast.parse(app["RIG_SCRIPT"]).body if getattr(n, "name", "") == "portrait_frame")
        scope = {}
        exec(compile(ast.Module([node], []), "rig", "exec"), scope)
        frame = scope["portrait_frame"]
        for h in (1.4, 1.8, 2.0):
            z, width = frame(.81*h, h, h)
            self.assertLess(z - width/2, .81*h)
            self.assertGreater(z + width/2, h)
            self.assertAlmostEqual(width/h, .19*1.55)
            self.assertAlmostEqual(frame(.81*h+2, h+2, h)[0], z+2)

    def test_only_rig_gets_head_previews(self):
        previews = app["stage_previews"]
        self.assertEqual(len(previews("dir","test",False)), 4)
        files = previews("dir","test",True)
        self.assertEqual(len(set(files)), 8)
        for part in ("face","temple_a","temple_b","hair"):
            self.assertIn(os.path.join("dir","previews","test_rig_"+part+".png"),files)

    def test_denoising_fallback_does_not_hide_other_errors(self):
        from unittest.mock import Mock
        for script in ("BLENDER_SCRIPT", "RIG_SCRIPT"):
            node = next(n for n in ast.parse(app[script]).body if getattr(n,"name","") == "render_still")
            render = Mock(side_effect=[RuntimeError("Failed to denoise"), None, RuntimeError("disk full")])
            scope = dict(rep={}, bpy=NS(ops=NS(render=NS(render=render))))
            exec(compile(ast.Module([node], []), "render", "exec"), scope)
            scene = NS(cycles=NS(use_denoising=True))
            scope["render_still"](scene)
            self.assertFalse(scene.cycles.use_denoising)
            self.assertEqual(render.call_count, 2)
            scene.cycles.use_denoising = True
            with self.assertRaisesRegex(RuntimeError,"disk full"):
                scope["render_still"](scene)
