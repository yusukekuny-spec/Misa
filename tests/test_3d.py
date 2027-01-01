"""The 3D layer: model detection, plan, graph, memory ladder, GLB reader, assets, Godot hand-off (in-process),
then whole picture -> GLB flows with a REAL Misa process, the fake ComfyUI and fake Blender/Godot programs."""
import importlib.util, json, os, shutil, signal, subprocess, sys, tempfile, unittest
import _load as L
sys.path.insert(0, L.FAKE)
import glb_tools as G
from test_flow import free_port

A = L.load_misa()
FAKE_BLENDER = os.path.join(L.FAKE, "fake_blender.py")
FAKE_GODOT = os.path.join(L.FAKE, "fake_godot.py")
HW24 = {"fingerprint": "x", "cpu": {"name": "x"}, "ram": {"total_mb": 131072},
        "gpus": [{"name": "Radeon RX 7900 XTX", "vendor": "amd", "vram_mb": 24576, "gfx": "gfx1100"}]}


def links(graph):
    for nid, node in graph.items():
        for k, v in node["inputs"].items():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str):
                yield nid, k, v[0]


class Unit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        A.PATHS.reset(self.tmp)
        A.ensure_dirs()
        A.RT.noninteractive = True
        A.RT.overrides = {}
        A.RT.model_cache.clear()
        self.s = A.Settings()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)
        A.RT.overrides = {}

    def test_benchmark_import_verifies_bytes_and_retains_qa(self):
        from unittest.mock import patch
        aid = "bench_pixal3d_int8_41_001"
        base = os.path.join(A.PATHS.assets, aid)
        os.makedirs(os.path.join(base,"exports"))
        path = os.path.join(base,"exports",aid+".glb")
        G.make_glb(path)
        digest = A.file_sha256(path)
        report = os.path.join(base,"qa.json")
        old = dict(asset=aid,verdict="fail",fails=["Godot could not import the model: timeout"],
                   godot={"ok":False},blender={"finished":True},export_sha256=digest)
        A.save_json(report,old)
        with patch.object(A,"ensure_tool",return_value="godot"), patch.object(A,"godot_check") as check:
            self.assertFalse(A.retry_benchmark_import(self.s,aid,"wrong"))
            check.assert_not_called()
            check.return_value = {"ok":False}
            self.assertFalse(A.retry_benchmark_import(self.s,aid,digest))
            self.assertEqual(A.load_json(report,{}),old)
            check.return_value = {"ok":True}
            self.assertTrue(A.retry_benchmark_import(self.s,aid,digest))
            self.assertEqual(A.qa_state(aid)[0],"ok")
            self.assertEqual(A.file_sha256(path),digest)

    # models ---------------------------------------------------------------------------------------------
    def test_detects_the_five_roles_and_skips_them_in_picture_models(self):
        L.write_3d_set(A.PATHS.models)
        L.write_st(os.path.join(A.PATHS.models, "checkpoints", "m.safetensors"), L.SD15)
        chosen, missing = A.models_3d(self.s)
        self.assertEqual(missing, [])
        self.assertEqual(set(chosen), {"trellis2", "shape_vae", "texture_vae", "dino", "bg_removal"})
        self.assertTrue(chosen["trellis2"]["int8"])
        self.assertEqual([os.path.basename(p) for p in A.list_models()], ["m.safetensors"])

    def test_pixal3d_files_are_not_trellis2_and_shape_only_files_are_not_used(self):
        d = os.path.join(A.PATHS.models, "diffusion_models")
        L.write_st(os.path.join(d, "pixal3d.safetensors"), L.PIXAL3D)
        L.write_st(os.path.join(d, "shape_only.safetensors"), {"img2shape.t_embedder.mlp.0.weight": ("BF16", [1, 1])})
        _, missing = A.models_3d(self.s)
        self.assertIn("trellis2", missing)                    # no MoGe: auto stays on TRELLIS.2
        self.assertEqual(A.info_3d(os.path.join(d, "pixal3d.safetensors"))["role"], "pixal3d")

    def test_pixal3d_roles_and_auto_engine(self):
        L.write_3d_set(A.PATHS.models)
        self.assertEqual(A.engine_3d(self.s), "trellis2")
        L.write_3d_set(A.PATHS.models, pixal3d=True, multiview=True)
        chosen, missing = A.models_3d(self.s)
        self.assertEqual(missing, [])
        self.assertEqual(chosen["pixal3d"]["name"], "pixal3d_int8_convrot.safetensors")
        self.assertEqual(chosen["pixal3d_mv"]["name"], "pixal3d_multiview_int8_convrot.safetensors")
        self.assertEqual(chosen["moge"]["name"], "moge_2_vitl_normal_fp16.safetensors")
        self.assertTrue(chosen["pixal3d"]["int8"])
        self.assertEqual(A.engine_3d(self.s), "pixal3d")
        self.assertEqual(A.compute_plan3d(self.s, HW24, {"free_mb": 23000})["engine"], "pixal3d")
        self.s["engine_3d"] = "trellis2"
        self.assertEqual(A.engine_3d(self.s), "trellis2")
        A.RT.overrides = {"engine_3d": "pixal3d"}               # --engine3d wins
        self.assertEqual(A.engine_3d(self.s), "pixal3d")

    def test_pixal3d_set_by_hand_without_files_names_them(self):
        L.write_3d_set(A.PATHS.models)
        self.s["engine_3d"] = "pixal3d"
        _, missing = A.models_3d(self.s)
        self.assertEqual(sorted(missing), ["moge", "pixal3d"])

    def test_int8_preferred_then_the_chosen_file_wins(self):
        L.write_3d_set(A.PATHS.models)
        bf = L.write_st(os.path.join(A.PATHS.models, "diffusion_models", "a_trellis_2_bf16.safetensors"), L.TRELLIS2)
        self.assertEqual(A.models_3d(self.s)[0]["trellis2"]["name"], "trellis_2_int8_convrot.safetensors")
        self.s["model_3d"] = A.rel_to_root(bf)
        self.assertEqual(A.models_3d(self.s)[0]["trellis2"]["name"], "a_trellis_2_bf16.safetensors")

    def test_background_removal_only_needed_when_on(self):
        for f, n, t in L.SET_3D[:4]:
            L.write_st(os.path.join(A.PATHS.models, f, n), t)
        self.assertEqual(A.models_3d(self.s)[1], ["bg_removal"])
        self.s["remove_bg_3d"] = False
        self.assertEqual(A.models_3d(self.s)[1], [])

    def test_view_sets_from_names_folders_and_zips(self):
        import zipfile
        d = os.path.join(self.tmp, "deliv")
        os.makedirs(d)
        for v in ("front", "left", "back"):
            with open(os.path.join(d, f"cave_troll_{v}.png"), "wb") as f:
                f.write(G.png_bytes(8, 8))
        open(os.path.join(d, "notes.txt"), "w").close()
        name, views = A.view_set(os.path.join(d, "cave_troll_front.png"))
        self.assertEqual((name, sorted(views)), ("cave_troll", ["back", "front", "left"]))
        self.assertEqual(A.view_set(d)[0], "cave_troll")
        self.assertIsNone(A.view_set(os.path.join(d, "notes.txt")))
        z = os.path.join(self.tmp, "Cave Troll.zip")
        with zipfile.ZipFile(z, "w") as zf:
            zf.write(os.path.join(d, "cave_troll_front.png"), "inner/cave_troll_front.png")     # folders inside: base name
            zf.write(os.path.join(d, "cave_troll_back.png"), "../../evil_back.png")                 # never written outside
            zf.writestr("readme.md", "x")
        name, views = A.view_set(z)
        self.assertEqual(name, "cave_troll")
        self.assertEqual(sorted(views), ["front"])
        self.assertTrue(all(p.startswith(A.PATHS.inputs) for p in views.values()))
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "evil_back.png")))
        empty = os.path.join(self.tmp, "empty")
        os.makedirs(empty)
        self.assertIsNone(A.view_set(empty))
        bad = os.path.join(self.tmp, "bad.zip")
        open(bad, "w").write("not a zip")
        with self.assertRaises(ValueError):
            A.view_set(bad)

    def test_help_menu_shows_the_picture_prompt_on_p(self):
        import io, contextlib as cl
        old_ask, old_pause, old_ni = A.ask, A.pause, A.RT.noninteractive
        try:
            A.RT.noninteractive, A.pause = False, lambda *a, **k: None
            for answer, shown in (("p", True), ("", False)):
                A.ask = lambda *a, **k: answer
                buf = io.StringIO()
                with cl.redirect_stdout(buf):
                    A.act_help(self.s, HW24)
                self.assertEqual("[asset-name]_left.png" in buf.getvalue(), shown)
        finally:
            A.ask, A.pause, A.RT.noninteractive = old_ask, old_pause, old_ni

    # plan -----------------------------------------------------------------------------------------------
    def test_plan_follows_the_card_settings_and_overrides(self):
        p = A.compute_plan3d(self.s, HW24, {"free_mb": 23000, "vram_mode": "normal"})
        self.assertEqual((p["res"], p["texture_size"], p["remesh"], p["faces"]), (1536, 2048, 768, 20000))
        p = A.compute_plan3d(self.s, HW24, {"free_mb": 16000, "vram_mode": "normal"})
        self.assertEqual(p["res"], 1024)
        p = A.compute_plan3d(self.s, HW24, {"free_mb": 8000, "vram_mode": "normal"})
        self.assertEqual((p["res"], p["texture_size"]), (512, 1024))
        self.assertTrue(p["notes"])
        p = A.compute_plan3d(self.s, HW24, {"vram_mode": "cpu"})
        self.assertEqual((p["res"], p["texture_size"]), (512, 1024))
        self.s["res3d"], self.s["texture_3d"] = "1536", False
        p = A.compute_plan3d(self.s, HW24, {"free_mb": 8000, "vram_mode": "normal"})
        self.assertEqual(p["res"], 1536)
        self.assertFalse(p["bake"])                         # no texture, nothing to bake
        A.RT.overrides = {"res3d": "512", "faces_3d": 3000}
        p = A.compute_plan3d(self.s, HW24, {"free_mb": 23000, "vram_mode": "normal"})
        self.assertEqual((p["res"], p["faces"]), (512, 3000))

    # graph ----------------------------------------------------------------------------------------------
    def graph(self, **p3):
        L.write_3d_set(A.PATHS.models)
        models, _ = A.models_3d(self.s)
        base = {"res": 1024, "texture": True, "texture_size": 2048, "faces": 20000, "bake": True, "remove_bg": True,
                "remesh": 768, "notes": []}
        base.update(p3)
        return A.build_graph3d(models, base, "in.png", 7, prefix="misa-3d/crate_001")

    def test_graph_variants_have_no_dangling_links(self):
        for p3 in ({}, {"res": 512, "remesh": 512}, {"res": 1536}, {"texture": False, "bake": False},
                   {"bake": False}, {"remove_bg": False}):
            with self.subTest(p3):
                g = self.graph(**p3)
                for nid, k, src in links(g):
                    self.assertIn(src, g, f"{nid}.{k} -> {src}")
                self.assertEqual(g["40"]["class_type"], "SaveGLB")
                self.assertEqual(g["40"]["inputs"]["filename_prefix"], "misa-3d/crate_001")
                cls = [n["class_type"] for n in g.values()]
                self.assertEqual("Trellis2UpsampleStage" in cls, p3.get("res", 1024) >= 1024)
                self.assertEqual("ApplyTextureToMesh" in cls, p3.get("texture", True))
                self.assertEqual("BakeNormalMapFromMesh" in cls, p3.get("bake", True) and p3.get("texture", True))
                self.assertEqual("RemoveBackground" in cls, p3.get("remove_bg", True))
                self.assertEqual(g["7"]["inputs"]["unet_name"], "trellis_2_int8_convrot.safetensors")
                dec = [n for n in g.values() if n["class_type"] == "DecimateMesh"]
                self.assertEqual(len(dec), 1)

    def test_pixal3d_graph_follows_the_template(self):
        L.write_3d_set(A.PATHS.models, pixal3d=True, multiview=True)
        models, _ = A.models_3d(self.s)
        base = {"res": 1536, "texture": True, "texture_size": 2048, "faces": 20000, "bake": True, "remove_bg": True,
                "remesh": 768, "notes": [], "engine": "pixal3d"}
        g = A.build_graph3d(models, base, "in.png", 7)
        for nid, k, src in links(g):
            self.assertIn(src, g, f"{nid}.{k} -> {src}")
        self.assertEqual(g["7"]["inputs"]["unet_name"], "pixal3d_int8_convrot.safetensors")
        self.assertEqual(g["6"]["class_type"], "Pixal3DConditioning")
        self.assertEqual(g["6"]["inputs"]["camera_angle_x"], ["52", 0])
        self.assertEqual(g["51"]["inputs"]["image"], ["4", 0])          # MoGe sees the same crop as Pixal3D
        self.assertEqual(g["50"]["inputs"]["model_name"], "moge_2_vitl_normal_fp16.safetensors")
        # multi-view: one cut-out per view, the multi-view model, no MoGe (the rig's fov)
        g = A.build_graph3d(models, base, "in.png", 7, views={"front": "f.png", "right": "r.png", "back": "b.png"})
        for nid, k, src in links(g):
            self.assertIn(src, g, f"{nid}.{k} -> {src}")
        self.assertEqual(g["6"]["class_type"], "Pixal3DMultiViewConditioning")
        self.assertEqual(sorted(k for k in g["6"]["inputs"] if k in A.MV_VIEWS), ["back", "front", "right"])
        self.assertEqual(g["7"]["inputs"]["unet_name"], "pixal3d_multiview_int8_convrot.safetensors")
        loads = sorted(n["inputs"]["image"] for n in g.values() if n["class_type"] == "LoadImage")
        self.assertEqual(loads, ["b.png", "f.png", "r.png"])
        cls = [n["class_type"] for n in g.values()]
        self.assertEqual(cls.count("RemoveBackground"), 3)
        self.assertNotIn("MoGeInference", cls)
        # TRELLIS.2 ignores views
        g = A.build_graph3d(models, dict(base, engine="trellis2"), "in.png", 7, views={"front": "f.png", "back": "b.png"})
        self.assertEqual(g["6"]["class_type"], "Trellis2Conditioning")

    def test_no_background_removal_uses_the_pictures_alpha(self):
        g = self.graph(remove_bg=False)
        self.assertEqual(g["4"]["inputs"]["masks"], ["41", 0])
        self.assertEqual(g["41"], {"class_type": "InvertMask", "inputs": {"mask": ["1", 1]}})

    # memory ladder --------------------------------------------------------------------------------------
    def test_memory_ladder_cheapest_loss_first_and_respects_command_line(self):
        p3 = {"res": 1536, "texture": True, "texture_size": 2048, "bake": True}
        tried, got = set(), []
        while True:
            f = A.memory_fallback3d(self.s, p3, {"vram_mode": "normal"}, tried)
            if not f:
                break
            got.append(f[:2])
        self.assertEqual(got, [("res3d", "1024"), ("vram_mode", "low"), ("res3d", "512"), ("texture_size_3d", "1024"),
                               ("bake_3d", False)])
        A.RT.overrides = {"res3d": "1536", "texture_size_3d": "2048"}
        tried, got = set(), []
        while True:
            f = A.memory_fallback3d(self.s, p3, {"vram_mode": "low"}, tried)
            if not f:
                break
            got.append(f[0])
        self.assertEqual(got, ["bake_3d"])

    # GLB reader -----------------------------------------------------------------------------------------
    def test_glb_reader(self):
        p = os.path.join(self.tmp, "a.glb")
        G.make_glb(p)
        i = A.glb_info(p)
        self.assertTrue(i["ok"], i)
        self.assertEqual((i["triangles"], i["vertices"], i["materials"]), (12, 24, 1))
        self.assertEqual(i["size_m"], [0.6, 1.0, 0.4])
        self.assertTrue(i["textured"] and i["has_uv"] and i["has_normals"])
        self.assertEqual(i["images"][0]["size"], [8, 8])
        G.make_glb(p, scale_node=(2, 2, 2), min_y=0.5)
        i = A.glb_info(p)
        self.assertEqual(i["size_m"], [1.2, 2.0, 0.8])
        self.assertAlmostEqual(i["min_y"], 1.0)
        G.make_glb(p, textured=False, uv=False)
        i = A.glb_info(p)
        self.assertTrue(i["ok"])
        self.assertFalse(i["textured"] or i["has_uv"])
        for kw, word in (({"truncate": 30}, "cut short"), ({"nan": True}, "NaN"), ({"bad_index": True}, "past the end")):
            G.make_glb(p, **kw)
            i = A.glb_info(p)
            self.assertFalse(i["ok"])
            self.assertIn(word, " ".join(i["problems"]))
        with open(p, "wb") as f:
            f.write(b"not a glb at all")
        self.assertFalse(A.glb_info(p)["ok"])
        self.assertFalse(A.glb_info(os.path.join(self.tmp, "missing.glb"))["ok"])

    # assets + Godot -------------------------------------------------------------------------------------
    def asset(self, aid="crate_001", verdict="pass"):
        d = os.path.join(A.PATHS.assets, aid)
        os.makedirs(os.path.join(d, "exports"), exist_ok=True)
        A.save_json(os.path.join(d, "spec.json"), {"id": aid})
        G.make_glb(os.path.join(d, "exports", aid + ".glb"))
        self.seal(aid, verdict)
        return aid

    def seal(self, aid, verdict="pass"):
        glb = os.path.join(A.PATHS.assets, aid, "exports", aid + ".glb")
        A.save_json(os.path.join(A.PATHS.assets, aid, "qa.json"), {"verdict": verdict, "export_sha256": A.file_sha256(glb)})

    def test_asset_ids(self):
        self.assertEqual(A.asset_slug("Wooden Chest (v2)!"), "wooden_chest_v2")
        self.assertEqual(A.asset_slug("../.."), "asset")
        self.assertEqual(A.new_asset_id("Crate"), "crate_001")
        os.makedirs(os.path.join(A.PATHS.assets, "crate_001"))
        self.assertEqual(A.new_asset_id("crate"), "crate_002")

    def test_send_to_godot(self):
        proj = os.path.join(self.tmp, "game")
        os.makedirs(proj)
        aid = self.asset()
        self.assertIsNone(A.send_to_godot(self.s, aid))                   # no project set
        self.s["godot_project"] = proj
        self.assertIsNone(A.send_to_godot(self.s, aid))                   # no project.godot there
        open(os.path.join(proj, "project.godot"), "w").close()
        d = A.send_to_godot(self.s, aid)
        self.assertEqual(d, os.path.join(proj, "assets", "misa", "crate_001.glb"))
        self.assertEqual(A.send_to_godot(self.s, aid), d)                 # same file: nothing new
        G.make_glb(os.path.join(A.PATHS.assets, aid, "exports", aid + ".glb"), size=(1, 1, 1))
        self.assertIsNone(A.send_to_godot(self.s, aid))                   # changed after QA: not sent
        self.seal(aid)
        d2 = A.send_to_godot(self.s, aid)                                 # different: never overwritten unasked
        self.assertEqual(os.path.basename(d2), "crate_001_v2.glb")
        self.assertIsNone(A.send_to_godot(self.s, self.asset("bad_001", "fail")))   # failed QA: not without a yes
        self.s["godot_folder"] = "../outside"
        self.assertIsNotNone(A.setting_problem("godot_folder", "../outside"))

    def test_qa_fails_closed(self):
        aid = self.asset("crate_001")
        self.assertEqual(A.qa_state(aid)[0], "ok")
        self.seal(aid, "pass with notes")
        self.assertEqual(A.qa_state(aid)[0], "ok")
        for verdict in ("fail", "failed"):                                # the generate stage used to write "failed"
            self.seal(aid, verdict)
            self.assertEqual(A.qa_state(aid)[0], "fail")
        self.seal(aid, "maybe")
        self.assertEqual(A.qa_state(aid)[0], "unchecked")
        A.save_json(os.path.join(A.PATHS.assets, aid, "qa.json"), {"verdict": "pass"})        # before 0.1.1
        self.assertEqual(A.qa_state(aid)[0], "stale")
        os.remove(os.path.join(A.PATHS.assets, aid, "qa.json"))
        self.assertEqual(A.qa_state(aid)[0], "unchecked")
        with open(os.path.join(A.PATHS.assets, aid, "qa.json"), "w") as f:
            f.write("{broken")
        self.assertEqual(A.qa_state(aid)[0], "unchecked")
        self.assertEqual(A.qa_state("../crate_001")[0], "unchecked")      # not an asset name
        self.assertFalse(A.valid_asset_id("../x"))
        self.assertFalse(A.valid_asset_id("a/b"))
        self.assertTrue(A.valid_asset_id("cave_troll_001"))

    def test_cli_exit_codes_follow_qa(self):
        proj = os.path.join(self.tmp, "game")
        os.makedirs(proj)
        open(os.path.join(proj, "project.godot"), "w").close()
        self.s["godot_project"] = proj
        aid = self.asset("crate_001")
        os.remove(os.path.join(A.PATHS.assets, aid, "qa.json"))
        old = A.RT.noninteractive
        A.RT.noninteractive = True
        try:
            self.assertIsNone(A.send_to_godot(self.s, aid))               # no QA: refused on the command line
            self.assertIsNone(A.send_to_godot(self.s, "../../etc"))
        finally:
            A.RT.noninteractive = old
        self.assertFalse(os.path.exists(os.path.join(proj, "assets", "misa", aid + ".glb")))

    def test_list_assets_newest_first(self):
        self.asset("a_001")
        self.asset("b_001")
        os.utime(os.path.join(A.PATHS.assets, "a_001"), (1, 1))
        self.assertEqual([a for a, _ in A.list_assets()], ["b_001", "a_001"])

    # finish_asset with the fake tools -------------------------------------------------------------------
    def raw_asset(self, aid="crate_001", **glb):
        d = os.path.join(A.PATHS.assets, aid)
        for sub in ("raw", "work", "previews", "exports"):
            os.makedirs(os.path.join(d, sub), exist_ok=True)
        A.save_json(os.path.join(d, "spec.json"), {"id": aid, "size_m": 1.5, "triangle_budget": 20000,
                                                   "generate": {"texture_size": 2048}})
        G.make_glb(os.path.join(d, "raw", aid + "_raw.glb"), size=(0.5, 0.8, 0.3), min_y=-0.4, **glb)
        return aid

    def finish(self, aid, env=None):
        self.s["blender"], self.s["godot"] = FAKE_BLENDER, FAKE_GODOT
        old = dict(os.environ)
        os.environ.update(env or {})
        try:
            return A.finish_asset(self.s, HW24, aid, quiet=True)
        finally:
            os.environ.clear()
            os.environ.update(old)

    def test_finish_pass(self):
        qa = self.finish(self.raw_asset())
        self.assertEqual(qa["verdict"], "pass", qa)
        self.assertAlmostEqual(max(qa["export"]["size_m"]), 1.5, places=3)
        self.assertEqual(len(qa["previews"]), 4)
        self.assertTrue(qa["godot"]["ok"])
        self.assertTrue(os.path.isfile(os.path.join(A.PATHS.assets, "crate_001", "work", "crate_001.blend")))
        self.assertEqual(A.load_json(os.path.join(A.PATHS.assets, "crate_001", "qa.json"), {})["verdict"], "pass")
        self.assertEqual(os.listdir(os.path.join(A.PATHS.assets, "crate_001", "exports")), ["crate_001.glb"])

    def test_finish_when_blender_fails_keeps_the_raw_model_with_a_note(self):
        for mode in ({"crash": True}, {"error": "bpy exploded"}):
            with self.subTest(mode):
                aid = self.raw_asset()
                qa = self.finish(aid, {"FAKE_BLENDER": json.dumps(mode)})
                self.assertEqual(qa["verdict"], "pass with notes", qa)
                self.assertIn("Blender clean-up failed", " ".join(qa["warnings"]))
                self.assertEqual(qa["export"]["size_m"], [0.5, 0.8, 0.3])          # the raw model, unscaled

    def test_finish_blender_crash_after_export_keeps_the_clean_model(self):
        qa = self.finish(self.raw_asset(), {"FAKE_BLENDER": json.dumps({"crash_after_export": True})})
        self.assertEqual(qa["verdict"], "pass with notes", qa)
        self.assertIn("stopped before it finished", " ".join(qa["warnings"]))
        self.assertAlmostEqual(max(qa["export"]["size_m"]), 1.5, places=3)  # the scaled export, not the raw model
        self.assertEqual(qa["previews"], [])

    def test_finish_godot_error_fails_qa(self):
        qa = self.finish(self.raw_asset(), {"FAKE_GODOT": json.dumps({"error": "Mesh has no surfaces"})})
        self.assertEqual(qa["verdict"], "fail")
        self.assertIn("Mesh has no surfaces", " ".join(qa["fails"]))
        qa = self.finish(self.raw_asset(), {"FAKE_GODOT": json.dumps({"no_result": True})})
        self.assertEqual(qa["verdict"], "fail")

    def test_finish_broken_raw_model_fails(self):
        qa = self.finish(self.raw_asset(truncate=40))
        self.assertEqual(qa["verdict"], "fail")
        self.assertIn("broken", " ".join(qa["fails"]))

    def test_finish_untextured_when_texture_wanted_is_a_note(self):
        qa = self.finish(self.raw_asset(textured=False))
        # the fake Blender always writes a textured box, so check the raw path: no Blender
        self.s["blender"] = "/nonexistent/blender"
        qa = A.finish_asset(dict(self.s, blender="/nonexistent/blender"), HW24, self.raw_asset("plain_001", textured=False), quiet=True)
        self.assertIn("no texture", " ".join(qa["warnings"]))

    # CLI parsing ----------------------------------------------------------------------------------------
    def test_cli_parsing(self):
        c = A.parse_cli(["--make3d", "a.png", "--send"])
        self.assertEqual(c["values"], {"--make3d": "a.png"})
        self.assertIn("--send", c["flags"])
        c = A.parse_cli(["--send", "-y"])
        self.assertNotIn("--send", c["values"])
        c = A.parse_cli(["--send", "crate_001", "--godot-project", "~/game"])
        self.assertEqual(c["values"]["--send"], "crate_001")
        with self.assertRaises(ValueError):
            A.parse_cli(["--make3d"])

    def test_cli_rejects_bad_values_before_any_work(self):
        for args in (["--make3d", "a.png", "--res", "999"], ["--make3d", "a.png", "--faces", "10"],
                     ["--make3d", "a.png", "--texture-size", "300"], ["--make3d", "a.png", "--size-m", "0"],
                     ["--prompt3d", "x", "--count", "99"], ["--godot-project", self.tmp]):
            with self.subTest(args):
                self.assertEqual(A.cli_3d(self.s, HW24, A.parse_cli(args)), 2)

    # health ---------------------------------------------------------------------------------------------
    def test_health_names_missing_3d_models(self):
        rows = A.health_findings(self.s, HW24)
        text = " ".join(t for _, t in rows)
        self.assertIn("3D", text)


def sheet_png(path, figures, w=600, h=300, bg=(200, 200, 205, 255)):
    """A picture with figures (x0, x1) drawn as dark blocks on a plain or transparent background (needs Pillow)."""
    from PIL import Image, ImageDraw
    im = Image.new("RGBA", (w, h), bg)
    d = ImageDraw.Draw(im)
    for f in figures:
        x0, x1 = f[:2]
        face = f[2] if len(f) > 2 else None
        d.rectangle([x0, 30, x1, h - 40], fill=(40, 60, 90, 255))
        d.ellipse([x0 + 5, 5, x1 - 5, 40], fill=(230, 190, 160, 255))
        w2 = x1 - x0
        if face == "right":                           # a side view: the feet point where it faces
            d.rectangle([x0 + w2 // 4, h - 40, x1 + w2 // 3, h - 30], fill=(80, 50, 30, 255))
        elif face == "left":
            d.rectangle([x0 - w2 // 3, h - 40, x1 - w2 // 4, h - 30], fill=(80, 50, 30, 255))
        else:
            d.rectangle([x0, h - 40, x1, h - 30], fill=(80, 50, 30, 255))
    im.save(path)


HAVE_PIL = importlib.util.find_spec("PIL") is not None


@unittest.skipUnless(HAVE_PIL, "needs Pillow in the test Python (the real engine always has it)")
class Figures(unittest.TestCase):
    """The several-figures check runs FIGURES_SCRIPT with the engine's Pillow; here with this Python's."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_script(self, src, out=""):
        r = subprocess.run([sys.executable, "-I", "-c", A.FIGURES_SCRIPT, src] + ([out] if out else []),
                           capture_output=True, text=True, timeout=60)
        line = [x for x in r.stdout.splitlines() if x.startswith("MISA_FIGURES ")]
        self.assertTrue(line, r.stdout + r.stderr)
        return json.loads(line[0].split(" ", 1)[1])

    def test_turnaround_sheet_has_three_and_crops_the_first(self):
        src, out = os.path.join(self.tmp, "sheet.png"), os.path.join(self.tmp, "first.png")
        sheet_png(src, [(60, 160), (250, 330), (420, 520)])
        r = self.run_script(src, out)
        self.assertEqual(len(r["figures"]), 3, r)
        self.assertEqual(r["crop"], out)
        from PIL import Image
        cw, ch = Image.open(out).size
        self.assertEqual(ch, 300)
        self.assertTrue(100 < cw < 160, cw)                   # the first figure plus a small margin, not the sheet
        self.assertEqual(len(self.run_script(out)["figures"]), 1)

    def test_transparent_sheet(self):
        src = os.path.join(self.tmp, "sheet.png")
        sheet_png(src, [(60, 160), (400, 500)], bg=(0, 0, 0, 0))
        self.assertEqual(len(self.run_script(src)["figures"]), 2)

    def test_one_figure_and_small_gaps_are_one(self):
        src, out = os.path.join(self.tmp, "one.png"), os.path.join(self.tmp, "x.png")
        sheet_png(src, [(200, 300), (304, 400)])                      # a 4 px gap (arm and body) is one figure
        r = self.run_script(src, out)
        self.assertEqual(len(r["figures"]), 1, r)
        self.assertNotIn("crop", r)
        self.assertFalse(os.path.exists(out))

    def test_side_views_are_found_by_their_feet(self):
        src, out = os.path.join(self.tmp, "sheet.png"), os.path.join(self.tmp, "c.png")
        sheet_png(src, [(40, 120), (220, 280, "right"), (380, 460), (520, 580, "left")], w=640)
        r = self.run_script(src, out)
        self.assertEqual(r["facing"], [None, "right", None, "left"])
        self.assertEqual(len(r["crops"]), 4)
        self.assertTrue(all(os.path.isfile(c) for c in r["crops"]))
        v = A.sheet_views(r)
        self.assertEqual({k: r["crops"].index(p) for k, p in v.items()}, {"front": 0, "right": 1, "back": 2, "left": 3})
        self.assertIsNone(A.sheet_views({"crops": ["a", "b"], "facing": ["right", "left"]}))   # no front

    def test_tiny_specks_are_not_figures(self):
        src = os.path.join(self.tmp, "speck.png")
        sheet_png(src, [(200, 320), (500, 510)])                      # a 10 px mark is not a figure
        self.assertEqual(len(self.run_script(src)["figures"]), 1)

    def test_one_figure_asks_in_the_menu_and_keeps_the_sheet_on_no(self):
        tmp = os.path.join(self.tmp, "root")
        A.PATHS.reset(tmp)
        A.ensure_dirs()
        src = os.path.join(self.tmp, "sheet.png")
        sheet_png(src, [(60, 160), (420, 520)])

        def fake_split(settings, picture, crop_to=""):
            return self.run_script(picture, crop_to)
        old_split, old_yes, old_ni = A.split_figures, A.yes, A.RT.noninteractive
        try:
            A.split_figures = fake_split
            A.RT.noninteractive = False
            A.yes = lambda *a, **k: False
            self.assertEqual(A.one_figure(A.Settings(), src), (src, None))
            A.yes = lambda *a, **k: True
            got, views = A.one_figure(A.Settings(), src)
            self.assertIsNone(views)
            self.assertNotEqual(got, src)
            self.assertTrue(got.startswith(A.PATHS.inputs) and os.path.isfile(got))
            got, views = A.one_figure(A.Settings(), src, multiview=True)  # front + back -> both views
            self.assertEqual(sorted(views), ["back", "front"])
            A.RT.noninteractive = True
            A.split_figures = lambda *a, **k: None                        # cannot check -> the picture as given
            self.assertEqual(A.one_figure(A.Settings(), src), (src, None))
        finally:
            A.split_figures, A.yes, A.RT.noninteractive = old_split, old_yes, old_ni


class Flow3D(unittest.TestCase):
    """A real Misa process: --make3d through fake ComfyUI + fake Blender + fake Godot."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.root = L.make_root(self.tmp)
        self.port = free_port()
        os.makedirs(os.path.join(self.root, "config"), exist_ok=True)
        L.write_3d_set(os.path.join(self.root, "models"))
        self.proj = os.path.join(self.tmp, "game")
        os.makedirs(self.proj)
        open(os.path.join(self.proj, "project.godot"), "w").close()
        self.settings({"port": self.port, "open_images": False, "blender": FAKE_BLENDER, "godot": FAKE_GODOT,
                       "auto_update": "off", "misa_update": "off"})
        self.pic = os.path.join(self.tmp, "Wooden Crate.png")
        with open(self.pic, "wb") as f:
            f.write(G.png_bytes(16, 16))

    def tearDown(self):
        try:
            pid = json.load(open(os.path.join(self.root, "config", "state.json"))).get("server", {}).get("pid")
            if pid:
                os.kill(pid, signal.SIGKILL)
        except (OSError, ValueError):
            pass
        shutil.rmtree(self.tmp, ignore_errors=True)

    def settings(self, extra):
        p = os.path.join(self.root, "config", "settings.json")
        cur = json.load(open(p)) if os.path.exists(p) else {}
        cur.update(extra)
        with open(p, "w") as f:
            json.dump(cur, f)

    def read_settings(self):
        return json.load(open(os.path.join(self.root, "config", "settings.json")))

    def misa(self, *args, timeout=180, env=None):
        e = dict(os.environ, MISA_NO_DEBUG_LOG="1", NO_COLOR="1", **(env or {}))
        r = subprocess.run(L.cpu_engine_command(self.root) + list(args), capture_output=True,
                           text=True, timeout=timeout, env=e, cwd=self.tmp, stdin=subprocess.DEVNULL)
        return r.returncode, r.stdout + r.stderr

    def qa(self, aid):
        return json.load(open(os.path.join(self.root, "assets", aid, "qa.json")))

    def last_graph(self):
        return json.load(open(os.path.join(self.root, "bin", "ComfyUI", "last_3d_graph.json")))

    def test_dense_master_and_precision(self):
        args = ["--make3d", self.pic, "--kind", "character", "--no-rig", "--master", "--engine3d", "trellis2"]
        rc, out = self.misa(*args, "--precision", "bf16")
        self.assertNotEqual(rc, 0, out)
        self.assertIn("verified bf16", out)
        L.write_st(os.path.join(self.root, "models", "diffusion_models", "trellis_bf16.safetensors"), L.TRELLIS2)
        for prec in ("int8", "bf16"):
            rc, out = self.misa(*args, "--precision", prec, "--name", "hero_" + prec)
            self.assertEqual(rc, 0, out)
            graph = self.last_graph()
            self.assertEqual(graph["100"]["inputs"]["mesh"], ["21", 0])
            self.assertEqual(graph["40"]["inputs"]["mesh"], ["38", 0])
            aid = "hero_" + prec + "_001"
            adir = os.path.join(self.root, "assets", aid)
            spec = A.load_json(os.path.join(adir, "spec.json"), {})
            self.assertEqual(spec["generate"]["precision"], prec)
            self.assertIn(prec, graph["7"]["inputs"]["unet_name"])
            dense = os.path.join(adir, "raw", aid + "_master.glb")
            self.assertEqual(A.file_sha256(dense), spec["master_sha256"])
            self.assertNotEqual(spec["master_sha256"], spec["raw_sha256"])
            self.assertGreater(spec["master_triangles"], 0)

    def test_picture_to_godot_project(self):
        rc, out = self.misa("--make3d", self.pic, "--size-m", "2", "--godot-project", self.proj, "--send")
        self.assertEqual(rc, 0, out)
        self.assertNotIn("Traceback", out)
        aid = "wooden_crate_001"
        adir = os.path.join(self.root, "assets", aid)
        for p in ("reference/Wooden Crate.png", "raw/wooden_crate_001_raw.glb", "exports/wooden_crate_001.glb",
                  "work/wooden_crate_001.blend", "spec.json", "qa.json"):
            self.assertTrue(os.path.isfile(os.path.join(adir, p)), p)
        qa = self.qa(aid)
        self.assertEqual(qa["verdict"], "pass", qa)
        self.assertAlmostEqual(max(qa["export"]["size_m"]), 2.0, places=3)
        self.assertTrue(os.path.isfile(os.path.join(self.proj, "assets", "misa", aid + ".glb")))
        self.assertIn("QA PASS", out)
        spec = json.load(open(os.path.join(adir, "spec.json")))
        self.assertEqual(spec["generate"]["res"], 512)                       # the fake card is a CPU
        self.assertEqual(spec["size_m"], 2.0)
        self.assertEqual(self.read_settings()["godot_project"], self.proj)
        self.assertFalse([f for f in os.listdir(os.path.join(self.root, "outputs", "misa-3d")) if f.endswith(".glb")]
                         if os.path.isdir(os.path.join(self.root, "outputs", "misa-3d")) else [])
        # a second run gets its own id; --recheck re-runs Blender + Godot + QA on an existing asset
        rc, out = self.misa("--make3d", self.pic, "--no-texture", "--faces", "5000")
        self.assertEqual(rc, 0, out)
        self.assertTrue(os.path.isdir(os.path.join(self.root, "assets", "wooden_crate_002")))
        cls = [n["class_type"] for n in self.last_graph().values()]
        self.assertNotIn("ApplyTextureToMesh", cls)
        self.assertEqual(next(n for n in self.last_graph().values() if n["class_type"] == "DecimateMesh")["inputs"]
                         ["target_face_count"], 5000)
        rc, out = self.misa("--recheck", aid)
        self.assertEqual(rc, 0, out)
        self.assertIn("QA PASS", out)
        print("\n----- sample run -----\n" + out, file=sys.stderr) if os.environ.get("SHOW") else None

    def test_memory_ladder_remembered(self):
        self.settings({"res3d": "1024", "texture_size_3d": "2048"})
        L.set_mode(self.root, oom_3d_upsample=True, oom_3d_texture_over=1024)
        rc, out = self.misa("--make3d", self.pic)
        self.assertEqual(rc, 0, out)
        s = self.read_settings()
        self.assertEqual((s["res3d"], s["texture_size_3d"]), ("512", "1024"))
        rc, out = self.misa("--make3d", self.pic, "--res", "1024")        # the person's own value is kept: fails
        self.assertEqual(rc, 1, out)
        self.assertIn("ran out of memory", out)

    def test_hipblaslt_switched_off_and_remembered(self):
        L.set_mode(self.root, hipblas_unless_off=True)
        rc, out = self.misa("--make3d", self.pic)
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.read_settings()["hipblaslt"], "off")

    @unittest.skipUnless(HAVE_PIL, "needs Pillow in the test Python")
    def test_turnaround_sheet_with_pixal3d_multiview(self):
        import PIL
        site = subprocess.run([os.path.join(self.root, "bin", "venv", "bin", "python3"), "-c",
                               "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                              capture_output=True, text=True, check=True).stdout.strip()
        with open(os.path.join(site, "pil.pth"), "w") as f:
            f.write(os.path.dirname(os.path.dirname(PIL.__file__)) + "\n")
        L.write_3d_set(os.path.join(self.root, "models"), pixal3d=True, multiview=True)
        sheet = os.path.join(self.tmp, "Hero Sheet.png")
        sheet_png(sheet, [(60, 160), (250, 320, "right"), (420, 520)])
        rc, out = self.misa("--make3d", sheet)
        self.assertEqual(rc, 0, out)
        self.assertIn("Using 3 views together", out)
        g = self.last_graph()
        cond = next(n for n in g.values() if n["class_type"] == "Pixal3DMultiViewConditioning")
        self.assertEqual(sorted(k for k in cond["inputs"] if k in ("front", "left", "back", "right")), ["back", "front", "right"])
        adir = os.path.join(self.root, "assets", "hero_sheet_001")
        spec = json.load(open(os.path.join(adir, "spec.json")))
        self.assertEqual(spec["engine"], "pixal3d_mv")
        refs = os.listdir(os.path.join(adir, "reference"))
        for v in ("front", "right", "back"):
            self.assertTrue(any(r.startswith(f"used-{v}-") for r in refs), refs)
        # a single picture with Pixal3D: MoGe + Pixal3D conditioning
        rc, out = self.misa("--make3d", self.pic)
        self.assertEqual(rc, 0, out)
        cls = [n["class_type"] for n in self.last_graph().values()]
        self.assertIn("Pixal3DConditioning", cls)
        self.assertIn("MoGeInference", cls)
        rc, out = self.misa("--make3d", self.pic, "--engine3d", "trellis2")
        self.assertEqual(rc, 0, out)
        self.assertIn("Trellis2Conditioning", [n["class_type"] for n in self.last_graph().values()])

    def test_views_delivered_as_a_zip(self):
        import zipfile
        z = os.path.join(self.tmp, "troll.zip")
        with zipfile.ZipFile(z, "w") as zf:
            for v in ("front", "left", "back", "right"):
                zf.writestr(f"cave_troll_{v}.png", G.png_bytes(16, 16))
        rc, out = self.misa("--make3d", z)                    # TRELLIS.2 only: the front, and says why
        self.assertEqual(rc, 0, out)
        self.assertIn("Only the front view is used", out)
        self.assertTrue(os.path.isdir(os.path.join(self.root, "assets", "cave_troll_001")))
        L.write_3d_set(os.path.join(self.root, "models"), pixal3d=True, multiview=True)
        rc, out = self.misa("--make3d", z, "--name", "troll")
        self.assertEqual(rc, 0, out)
        self.assertIn("Using 4 views together", out)
        cond = next(n for n in self.last_graph().values() if n["class_type"] == "Pixal3DMultiViewConditioning")
        self.assertEqual(sorted(k for k in cond["inputs"] if k in A.MV_VIEWS), ["back", "front", "left", "right"])
        spec = json.load(open(os.path.join(self.root, "assets", "troll_001", "spec.json")))
        self.assertEqual(spec["source"]["used"], "views front, left, back, right")
        # Several characters in one delivery, each in its own zip: the names are right, so say what to do.
        many = os.path.join(self.tmp, "delivery.zip")
        with zipfile.ZipFile(many, "w") as zf:
            zf.write(z, "cast/troll.zip")
            zf.write(z, "cast/ogre.zip")
        rc, out = self.misa("--make3d", many)
        self.assertEqual(rc, 1, out)
        self.assertIn("holds 2 zip file(s)", out)
        self.assertIn("for example ogre.zip", out)
        self.assertNotIn("_front.png", out)
        empty = os.path.join(self.tmp, "nothing")
        os.makedirs(empty)
        rc, out = self.misa("--make3d", empty)
        self.assertEqual(rc, 1, out)
        self.assertIn("_front.png", out)

    def test_views_need_only_the_multiview_file(self):
        """The owner's case (2026-12-25): the MoGe download failed, the multi-view file was there, and three of the
        four pictures were dropped although multi-view never uses MoGe."""
        import zipfile
        z = os.path.join(self.tmp, "sana.zip")
        with zipfile.ZipFile(z, "w") as zf:
            for i, v in enumerate(("front", "left", "back", "right")):
                zf.writestr(f"sana_{v}.png", G.png_bytes(16 + i, 16))
        L.write_3d_set(os.path.join(self.root, "models"), multiview=True)       # no MoGe, no single-picture Pixal3D
        rc, out = self.misa("--make3d", z)
        self.assertEqual(rc, 0, out)
        self.assertIn("Using 4 views together", out)
        self.assertIn("Making the 3D model: Pixal3D multi-view at", out)
        g = self.last_graph()
        cond = next(n for n in g.values() if n["class_type"] == "Pixal3DMultiViewConditioning")
        self.assertEqual(sorted(k for k in cond["inputs"] if k in A.MV_VIEWS), ["back", "front", "left", "right"])
        self.assertIn("multiview", next(n for n in g.values() if n["class_type"] == "UNETLoader")["inputs"]["unet_name"])
        adir = os.path.join(self.root, "assets", "sana_001")
        spec = json.load(open(os.path.join(adir, "spec.json")))
        self.assertEqual(spec["engine"], "pixal3d_mv")
        self.assertEqual(sorted(spec["views"]), ["back", "front", "left", "right"])
        job = json.load(open(os.path.join(adir, "work", "blender-job.json")))
        self.assertEqual(sorted(job["pictures"]), ["back", "front", "left", "right"])
        self.assertTrue(all(os.path.isfile(p) for p in job["pictures"].values()))
        self.assertTrue(job["rig_camera"])
        self.assertEqual(job["paint_views"], ["back", "front", "left", "right"])
        # chosen by hand, TRELLIS.2 stays TRELLIS.2: one picture, colours only
        rc, out = self.misa("--make3d", z, "--engine3d", "trellis2", "--name", "tre")
        self.assertEqual(rc, 0, out)
        self.assertIn("TRELLIS.2 is the chosen 3D engine", out)
        self.assertIn("Trellis2Conditioning", [n["class_type"] for n in self.last_graph().values()])
        job = json.load(open(os.path.join(self.root, "assets", "tre_001", "work", "blender-job.json")))
        self.assertEqual(sorted(job["pictures"]), ["front"])
        self.assertNotIn("paint_views", job)
        # a single picture without Pixal3D's own files is still made with TRELLIS.2
        rc, out = self.misa("--make3d", self.pic)
        self.assertEqual(rc, 0, out)
        self.assertIn("Making the 3D model: TRELLIS.2 at", out)
        self.settings({"match_picture_3d": False})
        rc, out = self.misa("--recheck", "tre_001")
        self.assertEqual(rc, 0, out)
        self.assertNotIn("pictures", json.load(open(os.path.join(self.root, "assets", "tre_001", "work", "blender-job.json"))))

    def test_reference_views_of_older_assets(self):
        d = os.path.join(self.tmp, "a[1]")
        os.makedirs(os.path.join(d, "reference"))
        for n in ("hero_front.png", "used-back-x.png"):
            open(os.path.join(d, "reference", n), "w").close()
        got = A.reference_views(d, {"reference": "assets/a/reference/hero_front.png"})
        self.assertEqual({k: os.path.basename(p) for k, p in got.items()}, {"front": "hero_front.png", "back": "used-back-x.png"})
        self.assertEqual(A.reference_views(d, {"views": {"front": "../../gone.png", "top": "x"}}), {})

    def test_missing_multiview_is_offered_in_the_menu_only(self):
        s, old = A.Settings(), (A.RT.noninteractive, A.yes, A.download_starter)
        asked = []
        try:
            A.yes = lambda q, d=True: asked.append(q) or True
            A.download_starter = lambda pick: [pick["id"]]
            A.RT.noninteractive = True
            self.assertFalse(A.offer_multiview(s))
            A.RT.noninteractive = False
            self.assertTrue(A.offer_multiview(s))
            A.download_starter = lambda pick: None                    # a failed download: the front view, no crash
            self.assertFalse(A.offer_multiview(s))
            s["engine_3d"] = "trellis2"
            self.assertFalse(A.offer_multiview(s))
        finally:
            A.RT.noninteractive, A.yes, A.download_starter = old
        self.assertEqual(len(asked), 2)

    def test_picture_prompt_in_help(self):
        rc, out = self.misa("--picture-prompt")
        self.assertEqual(rc, 0, out)
        self.assertIn("[asset-name]_front.png", out)
        self.assertIn("Monster / creature", out)
        doc = open(os.path.join(L.HERE, "..", "docs", "PICTURE-PROMPT.md")).read()
        self.assertIn(A.PICTURE_PROMPT, doc)                  # the doc and Misa say the same
        rc, out = self.misa("--help")
        self.assertIn("--picture-prompt", out)

    def test_int8_falls_back_to_bf16_when_present(self):
        L.set_mode(self.root, int8_fails=True)
        rc, out = self.misa("--make3d", self.pic)
        self.assertEqual(rc, 1, out)
        self.assertIn("full-precision", out)
        L.write_st(os.path.join(self.root, "models", "diffusion_models", "trellis_2_bf16.safetensors"), L.TRELLIS2)
        rc, out = self.misa("--make3d", self.pic)
        self.assertEqual(rc, 0, out)
        self.assertTrue(self.read_settings()["model_3d"].endswith("trellis_2_bf16.safetensors"))

    def test_pixal3d_int8_failing_goes_to_trellis2_full_precision(self):
        L.write_3d_set(os.path.join(self.root, "models"), pixal3d=True)
        L.write_st(os.path.join(self.root, "models", "diffusion_models", "trellis_2_bf16.safetensors"), L.TRELLIS2)
        L.set_mode(self.root, int8_fails=True)
        rc, out = self.misa("--make3d", self.pic)
        self.assertEqual(rc, 0, out)
        st = self.read_settings()
        self.assertEqual(st["engine_3d"], "trellis2")
        self.assertTrue(st["model_3d"].endswith("trellis_2_bf16.safetensors"))
        self.assertIn("Trellis2Conditioning", [n["class_type"] for n in self.last_graph().values()])

    def test_a_chosen_engine_is_strict(self):
        # review MISA-004: --engine3d pixal3d with failing INT8 must not switch engines nor change settings
        L.write_3d_set(os.path.join(self.root, "models"), pixal3d=True)
        L.write_st(os.path.join(self.root, "models", "diffusion_models", "trellis_2_bf16.safetensors"), L.TRELLIS2)
        L.set_mode(self.root, int8_fails=True)
        before = self.read_settings()
        rc, out = self.misa("--make3d", self.pic, "--engine3d", "pixal3d")
        self.assertEqual(rc, 1, out)
        self.assertIn("--engine3d trellis2", out)
        after = self.read_settings()
        self.assertEqual((after.get("engine_3d"), after.get("model_3d")), (before.get("engine_3d"), before.get("model_3d")))
        self.assertNotIn("Adjusted for 3D", out)
        aid = sorted(os.listdir(os.path.join(self.root, "assets")))[-1]
        with open(os.path.join(self.root, "assets", aid, "spec.json")) as f:
            spec = json.load(f)
        self.assertEqual((spec["engine_chosen_by"], spec["engine"]), ("command line", "pixal3d"))

    def test_broken_glb_fails_qa_and_is_not_sent(self):
        L.set_mode(self.root, glb_cut=True)
        rc, out = self.misa("--make3d", self.pic, "--godot-project", self.proj, "--send")
        self.assertEqual(rc, 4, out)                                       # made, but failed its check
        self.assertIn("QA FAIL", out)
        self.assertFalse(os.path.exists(os.path.join(self.proj, "assets")))

    def test_prompt_to_3d(self):
        rc, out = self.misa("--prompt3d", "a wooden barrel", "--count", "2", "--seed", "5")
        self.assertEqual(rc, 1, out)                                       # no picture model yet: says so
        self.assertIn("picture model", out)
        L.write_st(os.path.join(self.root, "models", "checkpoints", "m.safetensors"), L.SD15)
        self.settings({"model": "models/checkpoints/m.safetensors"})
        rc, out = self.misa("--prompt3d", "a wooden barrel", "--count", "2", "--seed", "5")
        self.assertEqual(rc, 0, out)
        spec = json.load(open(os.path.join(self.root, "assets", "a_wooden_barrel_001", "spec.json")))
        self.assertEqual(spec["source"]["prompt"], "a wooden barrel")
        self.assertEqual(spec["seed"], 5)
        self.assertTrue(os.path.isfile(os.path.join(self.root, spec["reference"])))

    def test_gpu_check_3d_part(self):
        # in-process against this folder's fake ComfyUI; cpu=False as on a real card (the fake runs anyway)
        A.PATHS.reset(self.root)
        A.RT.noninteractive = True
        A.RT.model_cache.clear()
        s = A.load_settings()
        rows = []
        hw = {"fingerprint": "t", "cpu": {"name": "x", "physical_cores": 4}, "ram": {"total_mb": 16384}, "gpus": []}
        try:
            lines = A.gpu_check_3d(s, hw, lambda lv, tx: rows.append((lv, tx)), False)
        finally:
            A.stop_server(s, quiet=True)
        text = "\n".join(f"{lv} {tx}" for lv, tx in rows)
        self.assertNotIn("bad", [lv for lv, _ in rows], text)
        self.assertIn("3D test: TRELLIS.2 at 512", text)
        self.assertIn("Blender 5.3.1: clean-up and a preview render", text)
        self.assertIn("Godot 4.8.stable imports the test model", text)
        self.assertTrue(any(ln.startswith("3d: ") for ln in lines))
        self.assertFalse(os.path.exists(os.path.join(self.root, "data", "blender-check")))

    def test_missing_models_say_what_to_download(self):
        os.remove(os.path.join(self.root, "models", "vae", "trellis_2_texture_vae_bf16.safetensors"))
        rc, out = self.misa("--make3d", self.pic)
        self.assertEqual(rc, 1, out)
        self.assertIn("TRELLIS.2 texture VAE", out)
        self.assertIn("TRELLIS.2 3D set", out)

    @unittest.skipUnless(HAVE_PIL, "needs Pillow in the test Python")
    def test_turnaround_sheet_uses_the_first_figure(self):
        import PIL
        site = subprocess.run([os.path.join(self.root, "bin", "venv", "bin", "python3"), "-c",
                               "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                              capture_output=True, text=True, check=True).stdout.strip()
        with open(os.path.join(site, "pil.pth"), "w") as f:                   # the engine's Pillow, as in a real venv
            f.write(os.path.dirname(os.path.dirname(PIL.__file__)) + "\n")
        sheet = os.path.join(self.tmp, "Hero Turnaround.png")
        sheet_png(sheet, [(60, 160), (250, 330), (420, 520)])
        rc, out = self.misa("--make3d", sheet)
        self.assertEqual(rc, 0, out)
        self.assertIn("3 separate figures", out)
        self.assertIn("first figure only", out)
        adir = os.path.join(self.root, "assets", "hero_turnaround_001")
        refs = sorted(os.listdir(os.path.join(adir, "reference")))
        self.assertIn("Hero Turnaround.png", refs)
        self.assertTrue(any(r.startswith("used-front-misa-first-figure-") for r in refs), refs)
        spec = json.load(open(os.path.join(adir, "spec.json")))
        self.assertEqual(spec["source"], {"picture": "Hero Turnaround.png", "used": "first figure of several"})
        # a single figure is left alone
        rc, out = self.misa("--make3d", self.pic)
        self.assertEqual(rc, 0, out)
        self.assertNotIn("separate figures", out)

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow is not installed for this Python")
    def test_a_standing_character_gets_the_character_settings(self):
        import PIL
        sys.path.insert(0, L.HERE)
        from test_character import draw
        site = subprocess.run([os.path.join(self.root, "bin", "venv", "bin", "python3"), "-c",
                               "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                              capture_output=True, text=True, check=True).stdout.strip()
        with open(os.path.join(site, "pil.pth"), "w") as f:
            f.write(os.path.dirname(os.path.dirname(PIL.__file__)) + "\n")
        hero = os.path.join(self.tmp, "Knight.png")
        draw(hero, "character")
        rc, out = self.misa("--make3d", hero, "--res", "1024")
        self.assertEqual(rc, 0, out)
        self.assertIn("Character settings", out)
        with open(os.path.join(self.root, "assets", "knight_001", "spec.json")) as f:
            spec = json.load(f)
        self.assertEqual((spec["kind"], spec["triangle_budget"], spec["size_axis"], spec["size_m"]),
                         ("character", 60000, "height", 1.8))
        self.assertEqual(self.last_graph()["30"]["inputs"]["resolution"], 1024)
        self.assertNotIn("kind_3d", self.read_settings())                  # nothing saved: per asset only
        self.assertIn("Rig PASS", out)                                     # characters get their skeleton by themselves
        self.assertTrue(os.path.isfile(os.path.join(self.root, "assets", "knight_001", "exports", "knight_001_rigged.glb")))
        crate = os.path.join(self.tmp, "Crate.png")
        draw(crate, "crate")
        rc, out = self.misa("--make3d", crate, "--res", "1024")
        self.assertEqual(rc, 0, out)
        self.assertNotIn("Character settings", out)
        self.assertNotIn("Rig ", out)
        with open(os.path.join(self.root, "assets", "crate_001", "spec.json")) as f:
            spec = json.load(f)
        self.assertEqual((spec["kind"], spec["triangle_budget"]), ("object", 20000))
        self.assertEqual(self.last_graph()["30"]["inputs"]["resolution"], 768)
        rc, out = self.misa("--make3d", hero, "--kind", "object", "--faces", "25000")
        self.assertEqual(rc, 0, out)
        with open(os.path.join(self.root, "assets", "knight_002", "spec.json")) as f:
            self.assertEqual(json.load(f)["triangle_budget"], 25000)
        self.assertNotIn("Real-ESRGAN", out)                                # no upscaler: nothing to do
        L.write_st(os.path.join(self.root, "models", "upscale_models", "RealESRGAN_x4plus.safetensors"),
                   {"model.0.weight": ("F32", [64, 3, 3, 3])})
        rc, out = self.misa("--make3d", hero, "--no-rig")
        self.assertEqual(rc, 0, out)
        self.assertNotIn("Rig ", out)
        self.assertIn("Real-ESRGAN draws it 4x larger", out)                # a 520 px knight: upscaled first
        g = self.last_graph()
        self.assertEqual((g["4"]["inputs"]["images"], g["45"]["inputs"]["model_name"]),
                         (["46", 0], "RealESRGAN_x4plus.safetensors"))
        with open(os.path.join(self.root, "assets", "knight_003", "spec.json")) as f:
            self.assertEqual(json.load(f)["generate"]["upscaled_with"], "RealESRGAN_x4plus.safetensors")


if __name__ == "__main__":
    unittest.main()
