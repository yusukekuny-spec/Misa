"""The 3D layer: model detection, plan, graph, memory ladder, GLB reader, assets, Godot hand-off (in-process),
then whole picture -> GLB flows with a REAL Misa process, the fake ComfyUI and fake Blender/Godot programs."""
import json, os, shutil, signal, subprocess, sys, tempfile, unittest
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

    # models ---------------------------------------------------------------------------------------------
    def test_detects_the_five_roles_and_skips_them_in_picture_models(self):
        L.write_3d_set(A.PATHS.models)
        L.write_st(os.path.join(A.PATHS.models, "checkpoints", "m.safetensors"), L.SD15)
        chosen, missing = A.models_3d(self.s)
        self.assertEqual(missing, [])
        self.assertEqual(set(chosen), {"trellis2", "shape_vae", "texture_vae", "dino", "bg_removal"})
        self.assertTrue(chosen["trellis2"]["int8"])
        self.assertEqual([os.path.basename(p) for p in A.list_models()], ["m.safetensors"])

    def test_pixal3d_and_shape_only_files_are_not_used(self):
        d = os.path.join(A.PATHS.models, "diffusion_models")
        L.write_st(os.path.join(d, "pixal3d.safetensors"), L.PIXAL3D)
        L.write_st(os.path.join(d, "shape_only.safetensors"), {"img2shape.t_embedder.mlp.0.weight": ("BF16", [1, 1])})
        _, missing = A.models_3d(self.s)
        self.assertIn("trellis2", missing)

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
        A.save_json(os.path.join(d, "qa.json"), {"verdict": verdict})
        G.make_glb(os.path.join(d, "exports", aid + ".glb"))
        return aid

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
        d2 = A.send_to_godot(self.s, aid)                                 # different: never overwritten unasked
        self.assertEqual(os.path.basename(d2), "crate_001_v2.glb")
        self.assertIsNone(A.send_to_godot(self.s, self.asset("bad_001", "fail")))   # failed QA: not without a yes
        self.s["godot_folder"] = "../outside"
        self.assertIsNotNone(A.setting_problem("godot_folder", "../outside"))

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
        r = subprocess.run([sys.executable, "-I", os.path.join(self.root, "misa.py")] + list(args), capture_output=True,
                           text=True, timeout=timeout, env=e, cwd=self.tmp, stdin=subprocess.DEVNULL)
        return r.returncode, r.stdout + r.stderr

    def qa(self, aid):
        return json.load(open(os.path.join(self.root, "assets", aid, "qa.json")))

    def last_graph(self):
        return json.load(open(os.path.join(self.root, "bin", "ComfyUI", "last_3d_graph.json")))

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

    def test_int8_falls_back_to_bf16_when_present(self):
        L.set_mode(self.root, int8_fails=True)
        rc, out = self.misa("--make3d", self.pic)
        self.assertEqual(rc, 1, out)
        self.assertIn("full-precision", out)
        L.write_st(os.path.join(self.root, "models", "diffusion_models", "trellis_2_bf16.safetensors"), L.TRELLIS2)
        rc, out = self.misa("--make3d", self.pic)
        self.assertEqual(rc, 0, out)
        self.assertTrue(self.read_settings()["model_3d"].endswith("trellis_2_bf16.safetensors"))

    def test_broken_glb_fails_qa_and_is_not_sent(self):
        L.set_mode(self.root, glb_cut=True)
        rc, out = self.misa("--make3d", self.pic, "--godot-project", self.proj, "--send")
        self.assertEqual(rc, 1, out)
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


if __name__ == "__main__":
    unittest.main()
