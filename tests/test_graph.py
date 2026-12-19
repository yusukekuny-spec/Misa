"""Workflow graphs Misa builds, user workflows it fills in, PNG reading, failure classification."""
import json, os, struct, tempfile, unittest, zlib
import _load as L

A = L.load_misa()


class GraphTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        A.PATHS.reset(self.tmp)
        A.RT.model_cache.clear()
        A.RT.overrides = {}
        A.ensure_dirs()
        self.hw = {"cpu": {"name": "x", "physical_cores": 8}, "ram": {"total_mb": 65536},
                   "gpus": [{"name": "Radeon RX 7900 XTX", "vendor": "amd", "vram_mb": 24576}]}
        for sub, name, t in (("text_encoders", "clip_l.safetensors", L.CLIP_L), ("text_encoders", "clip_g.safetensors", L.CLIP_G),
                             ("text_encoders", "t5.safetensors", L.T5), ("text_encoders", "q3.safetensors", L.QWEN3_4B),
                             ("text_encoders", "q25.safetensors", L.QWEN25VL), ("vae", "ae.safetensors", L.VAE16),
                             ("vae", "qvae.safetensors", {"decoder.conv1.weight": ("F32", [4, 4])}),
                             ("vae", "f2vae.safetensors", {"decoder.conv_in.weight": ("F32", [512, 32, 3, 3])})):
            L.write_st(os.path.join(self.tmp, "models", sub, name), t)

    def graph_for(self, sub, t, **set_):
        mi = A.model_info(L.write_st(os.path.join(self.tmp, "models", sub, "m.safetensors"), t))
        A.RT.model_cache.clear()
        s = A.Settings()
        s.update(set_)
        comps, missing = A.companions(mi, s, self.hw)
        self.assertEqual(missing, [], mi.get("family"))
        p = A.compute_plan(s, self.hw, mi)
        g = A.build_graph(mi, p, "a cat", "ugly", 42, s, comps)
        self.assertEqual(A.graph_problems(g), [])
        os.remove(mi["path"])
        return g

    def types(self, g):
        return {n["class_type"] for n in g.values()}

    def test_sd15_checkpoint(self):
        g = self.graph_for("checkpoints", L.SD15)
        self.assertEqual(self.types(g), {"CheckpointLoaderSimple", "CLIPTextEncode", "EmptyLatentImage", "KSampler",
                                         "VAEDecode", "SaveImage"})
        self.assertEqual(g["3"]["inputs"]["text"], "ugly")
        self.assertEqual(g["5"]["inputs"]["seed"], 42)

    def test_flux_diffusion_only(self):
        g = self.graph_for("diffusion_models", L.FLUX_DEV)
        t = self.types(g)
        for need in ("UNETLoader", "DualCLIPLoader", "VAELoader", "FluxGuidance", "ConditioningZeroOut", "EmptySD3LatentImage"):
            self.assertIn(need, t)
        self.assertEqual(g["11"]["inputs"]["type"], "flux")
        self.assertEqual({g["11"]["inputs"]["clip_name1"], g["11"]["inputs"]["clip_name2"]}, {"clip_l.safetensors", "t5.safetensors"})
        self.assertEqual(g["5"]["inputs"]["cfg"], 1.0)

    def test_other_families(self):
        self.assertEqual(self.graph_for("diffusion_models", L.ZIMAGE)["11"]["inputs"]["type"], "lumina2")
        q = self.graph_for("diffusion_models", L.QWEN)
        self.assertEqual(q["11"]["inputs"]["type"], "qwen_image")
        self.assertIn("ModelSamplingAuraFlow", self.types(q))
        self.assertEqual(self.graph_for("diffusion_models", L.CHROMA)["11"]["inputs"]["type"], "chroma")
        f2 = self.graph_for("diffusion_models", L.FLUX2)
        self.assertIn("EmptyFlux2LatentImage", self.types(f2))
        self.assertEqual(f2["11"]["inputs"]["clip_name"], "q3.safetensors")
        self.assertIn("EmptySD3LatentImage", self.types(self.graph_for("checkpoints", L.SD3)))

    def test_flux2_variants(self):
        # klein distilled: 4 steps, no guidance, BasicGuider, Qwen3-4B encoder
        g = self.graph_for("diffusion_models", L.FLUX2)
        self.assertEqual(g["5"]["class_type"], "SamplerCustomAdvanced")
        self.assertEqual(g["23"]["class_type"], "BasicGuider")
        self.assertEqual(g["22"]["inputs"]["steps"], 4)
        self.assertNotIn("FluxGuidance", self.types(g))
        # klein base (by name): CFG guider with a real negative prompt
        mi = A.model_info(L.write_st(os.path.join(self.tmp, "models", "diffusion_models", "flux-2-klein-base-4b.safetensors"), L.FLUX2))
        s = A.Settings()
        comps, missing = A.companions(mi, s, self.hw)
        self.assertEqual(missing, [])
        g = A.build_graph(mi, A.compute_plan(s, self.hw, mi), "a cat", "ugly", 1, s, comps)
        self.assertEqual(A.graph_problems(g), [])
        self.assertEqual(g["23"]["class_type"], "CFGGuider")
        self.assertEqual(g["23"]["inputs"]["cfg"], 5.0)
        self.assertEqual(g["3"]["inputs"]["text"], "ugly")
        self.assertEqual(g["22"]["inputs"]["steps"], 20)
        # dev (32B parameters): needs the Mistral encoder, which is absent here
        big = dict(L.FLUX2, **{"single_blocks.0.linear1.weight": ("BF16", [200000, 100000])})
        mi = A.model_info(L.write_st(os.path.join(self.tmp, "models", "diffusion_models", "flux2-dev.safetensors"), big))
        self.assertEqual(A.family_spec(mi)["label"], "FLUX.2 [dev]")
        self.assertEqual(A.companions(mi, s, self.hw)[1], ["llm_flux2"])

    def test_picture_to_picture(self):
        for sub, t in (("checkpoints", L.SD15), ("diffusion_models", L.FLUX2), ("diffusion_models", L.ZIMAGE)):
            mi = A.model_info(L.write_st(os.path.join(self.tmp, "models", sub, "i.safetensors"), t))
            s = A.Settings()
            comps, _ = A.companions(mi, s, self.hw)
            p = A.compute_plan(s, self.hw, mi)
            g = A.build_graph(mi, p, "a cat", "", 3, s, comps, init="misa-init-x.png", denoise=0.45)
            self.assertEqual(A.graph_problems(g), [], mi["family"])
            self.assertEqual(g["4"]["class_type"], "VAEEncode")
            self.assertEqual(g["30"]["inputs"]["image"], "misa-init-x.png")
            self.assertEqual((g["31"]["inputs"]["width"], g["31"]["inputs"]["height"]), (p["gen"]["width"], p["gen"]["height"]))
            self.assertEqual(g["5"]["class_type"], "KSampler")
            self.assertEqual(g["5"]["inputs"]["denoise"], 0.45)
            os.remove(mi["path"])
            A.RT.model_cache.clear()

    def test_upscale(self):
        mi = A.model_info(L.write_st(os.path.join(self.tmp, "models", "checkpoints", "u.safetensors"), L.SD15))
        s = A.Settings()
        p = A.compute_plan(s, self.hw, mi)
        g = A.build_graph(mi, p, "a cat", "", 3, s, {}, upscale="lanczos")
        self.assertEqual(A.graph_problems(g), [])
        self.assertEqual((g["42"]["inputs"]["scale_by"], g["7"]["inputs"]["images"]), (2.0, ["42", 0]))
        self.assertNotIn("40", g)
        self.assertEqual(A.upscaler_name(), "lanczos")
        L.write_st(os.path.join(self.tmp, "models", "upscale_models", "RealESRGAN_x4plus.safetensors"),
                   {"model.0.weight": ("F32", [64, 3, 3, 3])})
        self.assertEqual(A.upscaler_name(), "RealESRGAN_x4plus.safetensors")
        g = A.build_graph(mi, p, "a cat", "", 3, s, {}, upscale=A.upscaler_name())
        self.assertEqual(A.graph_problems(g), [])
        self.assertEqual(g["41"]["inputs"]["image"], ["6", 0])
        self.assertEqual(g["42"]["inputs"]["scale_by"], 0.5)
        self.assertTrue(A.parse_prompt_options("a --upscale --seed 1")[1]["upscale"])

    def test_prompt_options(self):
        p, o = A.parse_prompt_options('a dog --init "my pic.png" --denoise 0.3 --seed 2')
        self.assertEqual((p, o["init"], o["denoise"], o["seed"]), ("a dog", "my pic.png", 0.3, 2))
        self.assertEqual(A.parse_prompt_options("x --denoise 9")[1]["denoise"], 1.0)

    def test_zimage_shift(self):
        g = self.graph_for("diffusion_models", L.ZIMAGE)
        self.assertEqual(g["13"]["class_type"], "ModelSamplingAuraFlow")
        self.assertEqual(g["13"]["inputs"]["shift"], 3.0)
        self.assertEqual(g["5"]["inputs"]["steps"], 8)

    def test_tiled_and_lora(self):
        g = self.graph_for("checkpoints", L.SDXL, vae_tiled="on", lora="style.safetensors", lora_strength="0.7")
        self.assertIn("VAEDecodeTiled", self.types(g))
        self.assertEqual(g["10"]["inputs"]["strength_model"], 0.7)
        self.assertEqual(g["2"]["inputs"]["clip"], ["10", 1])

    def test_user_workflow_fill(self):
        mi = A.model_info(L.write_st(os.path.join(self.tmp, "models", "checkpoints", "m.safetensors"), L.SD15))
        g = A.build_graph(mi, A.compute_plan(A.Settings(), self.hw, mi), "old", "old-neg", 1, A.Settings(), {})
        p = os.path.join(self.tmp, "wf.json")
        json.dump(g, open(p, "w"))
        wf = A.load_user_workflow(p)
        out, found = A.fill_workflow(wf, "new prompt", "new neg", 99, prefix="X")
        self.assertTrue(found)
        self.assertEqual(out["2"]["inputs"]["text"], "new prompt")
        self.assertEqual(out["3"]["inputs"]["text"], "new neg")
        self.assertEqual(out["5"]["inputs"]["seed"], 99)
        self.assertEqual(out["7"]["inputs"]["filename_prefix"], "X")
        self.assertEqual(wf["2"]["inputs"]["text"], "old")            # the original is not changed
        json.dump({"nodes": [], "links": []}, open(p, "w"))
        with self.assertRaises(ValueError):
            A.load_user_workflow(p)
        json.dump({"prompt": g}, open(p, "w"))
        self.assertEqual(A.load_user_workflow(p), g)

    def test_flux_workflow_trace_through_guidance(self):
        g = self.graph_for("diffusion_models", L.FLUX_DEV)
        out, _ = A.fill_workflow(g, "fresh", None, 5)
        self.assertEqual(out["2"]["inputs"]["text"], "fresh")


class EditGraphTest(unittest.TestCase):
    """Reference edits (Qwen-Image-Edit 2511, FLUX.2 klein), LoRA chains, filling pictures into workflows."""
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        A.PATHS.reset(self.tmp)
        A.RT.model_cache.clear()
        A.RT.overrides = {}
        A.ensure_dirs()
        self.hw = {"cpu": {"name": "x", "physical_cores": 8}, "ram": {"total_mb": 131072},
                   "gpus": [{"name": "Radeon RX 7900 XTX", "vendor": "amd", "vram_mb": 24576}]}
        for sub, name, t in (("text_encoders", "q3.safetensors", L.QWEN3_4B), ("text_encoders", "q25.safetensors", L.QWEN25VL),
                             ("vae", "qvae.safetensors", {"decoder.conv1.weight": ("F32", [4, 4])}),
                             ("vae", "f2vae.safetensors", {"decoder.conv_in.weight": ("F32", [512, 32, 3, 3])})):
            L.write_st(os.path.join(self.tmp, "models", sub, name), t)

    def tearDown(self):
        A.RT.overrides = {}

    def build(self, name, t, refs, loras=None, **set_):
        mi = A.model_info(L.write_st(os.path.join(self.tmp, "models", "diffusion_models", name), t))
        s = A.Settings()
        s.update(set_)
        comps, missing = A.companions(mi, s, self.hw)
        self.assertEqual(missing, [])
        g = A.build_graph(mi, A.compute_plan(s, self.hw, mi), "turn to the side", "blurry", 7, s, comps,
                          refs=refs, loras=loras)
        self.assertEqual(A.graph_problems(g), [])
        return g

    def types(self, g):
        return [n["class_type"] for n in g.values()]

    def test_qwen_edit_with_lightning_and_angles(self):
        A.RT.overrides = {"steps": "4", "cfg": "1.0"}         # what a Lightning LoRA run sets for this run only
        g = self.build("qwen_image_edit_2511_fp8mixed.safetensors", L.QWEN, ["a.png", "b.png"],
                       loras=[("lightning.safetensors", 1.0), ("angles.safetensors", 0.9)])
        t = self.types(g)
        for need in ("TextEncodeQwenImageEditPlus", "FluxKontextMultiReferenceLatentMethod", "CFGNorm",
                     "FluxKontextImageScale", "VAEEncode", "ModelSamplingAuraFlow", "KSampler"):
            self.assertIn(need, t)
        self.assertEqual(t.count("LoadImage"), 2)
        self.assertEqual(g["2"]["inputs"]["prompt"], "turn to the side")
        self.assertEqual((g["2"]["inputs"]["image1"], g["2"]["inputs"]["image2"]), (["50", 0], ["51", 0]))
        self.assertNotIn("image3", g["2"]["inputs"])
        self.assertEqual(g["2"]["inputs"]["vae"], ["12", 0])
        self.assertEqual(g["56"]["inputs"]["reference_latents_method"], "index_timestep_zero")
        # LoRAs chain in order: model -> lightning -> angles -> shift -> CFGNorm -> sampler
        self.assertEqual((g["10"]["inputs"]["lora_name"], g["16"]["inputs"]["lora_name"]), ("lightning.safetensors", "angles.safetensors"))
        self.assertEqual(g["16"]["inputs"]["model"], ["10", 0])
        self.assertEqual(g["16"]["inputs"]["strength_model"], 0.9)
        self.assertEqual(g["13"]["inputs"]["model"], ["16", 0])
        self.assertEqual(g["5"]["inputs"]["model"], ["58", 0])
        self.assertEqual((g["5"]["inputs"]["steps"], g["5"]["inputs"]["cfg"]), (4, 1.0))
        self.assertEqual(g["5"]["inputs"]["positive"], ["56", 0])
        self.assertEqual(g["3"]["class_type"], "ConditioningZeroOut")      # CFG 1: the negative is not used
        self.assertEqual(g["4"]["inputs"]["pixels"], ["55", 0])             # drawn over the first reference
        self.assertEqual(g["5"]["inputs"]["denoise"], 1.0)

    def test_qwen_edit_without_lightning_uses_negative(self):
        g = self.build("qwen_image_edit_2511_fp8mixed.safetensors", L.QWEN, ["a.png"])
        self.assertEqual((g["5"]["inputs"]["steps"], g["5"]["inputs"]["cfg"]), (40, 3.0))
        self.assertEqual(g["3"]["class_type"], "TextEncodeQwenImageEditPlus")
        self.assertEqual(g["3"]["inputs"]["prompt"], "blurry")
        self.assertEqual(g["5"]["inputs"]["negative"], ["57", 0])

    def test_refused_reference_edits(self):
        with self.assertRaises(ValueError) as e:
            self.build("qwen_image_fp8.safetensors", L.QWEN, ["a.png"])        # Qwen-Image, not the edit model
        self.assertIn("not Qwen-Image-Edit", str(e.exception))
        with self.assertRaises(ValueError):
            self.build("qwen_image_edit.safetensors", L.QWEN, ["a.png", "b.png", "c.png", "d.png"])
        mi = A.model_info(L.write_st(os.path.join(self.tmp, "models", "diffusion_models", "z.safetensors"), L.ZIMAGE))
        s = A.Settings()
        with self.assertRaises(ValueError) as e:                           # a family without reference edits
            A.build_graph(mi, A.compute_plan(s, self.hw, mi), "p", "", 1, s, {}, refs=["a.png"])
        self.assertIn("reference", str(e.exception))
        with self.assertRaises(ValueError):
            self.build("qwen_image_edit.safetensors", L.QWEN, ["a.png"], loras=["l%d.safetensors" % i for i in range(5)])

    def test_flux2_klein_reference_latents(self):
        g = self.build("flux-2-klein-4b.safetensors", L.FLUX2, ["a.png", "b.png"])
        t = self.types(g)
        self.assertEqual(t.count("ReferenceLatent"), 2)                    # distilled, CFG 1: positive side only
        self.assertEqual(g["81"]["inputs"]["conditioning"], ["80", 0])
        self.assertEqual(g["80"]["inputs"]["conditioning"], ["2", 0])
        self.assertEqual(g["23"]["class_type"], "BasicGuider")
        self.assertEqual(g["23"]["inputs"]["conditioning"], ["81", 0])
        self.assertEqual(g["4"]["inputs"]["width"], ["65", 0])              # the picture takes the first reference's size
        self.assertEqual(g["22"]["inputs"]["height"], ["65", 1])
        self.assertEqual(g["65"]["inputs"]["image"], ["60", 0])
        self.assertEqual(g["60"]["inputs"]["megapixels"], 1.0)
        A.RT.model_cache.clear()
        g = self.build("flux-2-klein-base-4b.safetensors", L.FLUX2, ["a.png"])
        self.assertEqual(g["23"]["class_type"], "CFGGuider")
        self.assertEqual(g["23"]["inputs"]["negative"], ["90", 0])          # base, CFG 5: both sides see the reference
        self.assertEqual(g["90"]["inputs"]["conditioning"], ["3", 0])

    def test_settings_lora_still_works(self):
        g = self.build("flux-2-klein-4b.safetensors", L.FLUX2, None, lora="style.safetensors", lora_strength="0.6")
        self.assertEqual(g["10"]["inputs"]["strength_clip"], 0.6)
        self.assertNotIn("16", g)
        self.assertEqual(A.lora_list(A.Settings(), ["a.safetensors", ("b.safetensors", 0.5)]),
                         [("a.safetensors", 1.0), ("b.safetensors", 0.5)])

    def test_fill_pictures_and_lora_strengths(self):
        g = self.build("qwen_image_edit_2511_fp8mixed.safetensors", L.QWEN, ["a.png", "b.png"],
                       loras=[("lightning.safetensors", 1.0), ("angles.safetensors", 0.9)])
        out, found = A.fill_workflow(g, "look left", None, 3, images=["x.png", "y.png"],
                                     lora_strengths={"angles.safetensors": 0.75})
        self.assertTrue(found)
        self.assertEqual(out["2"]["inputs"]["prompt"], "look left")          # the Qwen edit encoder's prompt input
        self.assertEqual((out["50"]["inputs"]["image"], out["51"]["inputs"]["image"]), ("x.png", "y.png"))
        self.assertEqual(out["16"]["inputs"]["strength_model"], 0.75)
        self.assertEqual(out["10"]["inputs"]["strength_model"], 1.0)
        self.assertEqual(out["5"]["inputs"]["seed"], 3)
        out, _ = A.fill_workflow(g, images={"51": "z.png"}, lora_strengths=0.5)
        self.assertEqual((out["50"]["inputs"]["image"], out["51"]["inputs"]["image"]), ("a.png", "z.png"))
        self.assertEqual((out["10"]["inputs"]["strength_clip"], out["16"]["inputs"]["strength_model"]), (0.5, 0.5))
        with self.assertRaises(ValueError):
            A.fill_workflow(g, images=["1.png", "2.png", "3.png"])
        with self.assertRaises(ValueError):
            A.fill_workflow(g, images={"5": "x.png"})

    def test_background_removal_version(self):
        self.assertIsNone(A.background_removal_problem("0.48.0"))
        self.assertIsNone(A.background_removal_problem("0.49.2"))
        self.assertIn("0.48.0 or newer", A.background_removal_problem("0.47.5"))
        self.assertFalse(A.comfy_at_least("0.48.0", "nonsense"))
        self.assertIn("background_removal", A.MODEL_DIRS)
        ids = {s["id"] for s in A.STARTER}
        self.assertTrue({"qwen_edit", "qwen_edit_lightning", "qwen_edit_angles", "birefnet_v2"} <= ids)
        q = next(s for s in A.STARTER if s["id"] == "qwen_edit")
        self.assertGreaterEqual(q["min_vram"], 22000)
        self.assertTrue(all(len(f) == 3 for s in A.STARTER for f in s["files"]))


class PngTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def write_filtered(self, path, w, h, px, ft):
        """PNG with a given filter type on every row (Misa's reader must undo all five)."""
        rows, prev = [], bytearray(w * 3)
        for y in range(h):
            line = px[y * w * 3:(y + 1) * w * 3]
            out = bytearray()
            for i, v in enumerate(line):
                a = line[i - 3] if i >= 3 else 0
                b = prev[i]
                c = prev[i - 3] if i >= 3 else 0
                if ft == 0:
                    pr = 0
                elif ft == 1:
                    pr = a
                elif ft == 2:
                    pr = b
                elif ft == 3:
                    pr = (a + b) >> 1
                else:
                    pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                    pr = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
                out.append((v - pr) & 255)
            rows.append(bytes([ft]) + bytes(out))
            prev = bytearray(line)

        def chunk(t, d):
            return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
        with open(path, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                    + chunk(b"IDAT", zlib.compress(b"".join(rows))) + chunk(b"IEND", b""))

    def test_all_filters(self):
        w, h = 17, 9
        px = bytearray((x * 37 + y * 11 + k * 5) % 256 for y in range(h) for x in range(w) for k in range(3))
        for ft in range(5):
            p = os.path.join(self.tmp, f"f{ft}.png")
            self.write_filtered(p, w, h, px, ft)
            W, H, ch, got = A.png_read(p)
            self.assertEqual((W, H, ch), (w, h, 3))
            self.assertEqual(got, px, f"filter {ft}")

    def test_blank_and_psnr(self):
        w = h = 32
        black = os.path.join(self.tmp, "b.png")
        A.png_write(black, w, h, bytes(w * h * 3))
        self.assertTrue(A.image_is_blank(black))
        pat = bytes((x * 8 + y) % 256 for y in range(h) for x in range(w) for _ in range(3))
        a = os.path.join(self.tmp, "a.png")
        A.png_write(a, w, h, pat)
        self.assertFalse(A.image_is_blank(a))
        self.assertEqual(A.psnr(a, a), 99.0)
        near = bytes(min(255, v + 1) for v in pat)
        n = os.path.join(self.tmp, "n.png")
        A.png_write(n, w, h, near)
        self.assertGreater(A.psnr(a, n), 40)
        self.assertLess(A.psnr(a, black), 15)


    def test_dark_but_valid_pictures_are_not_blank(self):
        import random
        rnd = random.Random(1)
        w = h = 64

        def save(name, px):
            p = os.path.join(self.tmp, name)
            A.png_write(p, w, h, bytes(px))
            return p
        # a night sky: almost black with a few stars
        sky = [0] * (w * h * 3)
        for _ in range(60):
            i = rnd.randrange(w * h) * 3
            sky[i:i + 3] = [230, 230, 255]
        self.assertFalse(A.image_is_blank(save("sky.png", sky)))
        # a very dark low-key portrait: values 0..12 with soft noise
        dark = [min(12, max(0, int(6 + rnd.gauss(0, 3)))) for _ in range(w * h * 3)]
        self.assertFalse(A.image_is_blank(save("dark.png", dark)))
        # a flat but not-black dark grey background (a valid, if dull, picture)
        self.assertFalse(A.image_is_blank(save("grey.png", [3] * (w * h * 3))))
        # what a NaN failure really looks like: exact 0 or 255 everywhere
        self.assertTrue(A.image_is_blank(save("nan.png", [0] * (w * h * 3))))
        self.assertTrue(A.image_is_blank(save("white.png", [255] * (w * h * 3))))


class ProgressTest(unittest.TestCase):
    def test_phases(self):
        tmp = tempfile.mkdtemp()
        A.PATHS.reset(tmp)
        os.makedirs(os.path.join(tmp, "logs"))
        log = os.path.join(tmp, "logs", "comfyui.log")
        open(log, "w").write("old 3/3 [00:01]\n")
        since = os.path.getsize(log)
        pl = A.ProgressLine(since)
        self.assertIn("working", pl.text())                       # old runs in the log do not count
        open(log, "a").write("Requested to load SDXL\n")
        self.assertIn("loading the model", pl.text())
        open(log, "a").write(" 10%|#| 2/20 [00:01<00:09]\n")
        self.assertIn("step 2/20", pl.text())
        pl.first = (2, pl.first[1] - 2.0)                         # 2 s ago at step 2
        open(log, "a").write(" 20%|#| 4/20 [00:02<00:08]\n")
        t = pl.text()
        self.assertIn("step 4/20", t)
        self.assertIn("s left", t)
        open(log, "a").write("100%|#| 20/20 [00:10<00:00]\n")
        self.assertIn("decoding", pl.text())


class FailureTest(unittest.TestCase):
    def test_classify(self):
        cases = {"memory": "torch.OutOfMemoryError: HIP out of memory. Tried to allocate 2 GiB",
                 "port": "OSError: [Errno 98] error while attempting to bind on address: address already in use",
                 "module": "ModuleNotFoundError: No module named 'av'",
                 "gfx": "RuntimeError: HIP error: invalid device function",
                 "device": "AssertionError: Torch not compiled with CUDA enabled",
                 "flag": "main.py: error: unrecognized arguments: --foo",
                 "model": "safetensors_rust.SafetensorError: Error while deserializing header: HeaderTooLarge",
                 "gpu_fault": "Memory access fault by GPU node-1 (Agent handle: 0x5f2) on address 0x7f. Reason: Page not present"}
        for kind, text in cases.items():
            self.assertEqual(A.classify_failure("noise\n" + text + "\nmore")[0], kind, kind)
        self.assertEqual(A.classify_failure("all fine")[0], "unknown")
        for amd_oom in ("torch.OutOfMemoryError: HIP out of memory. Tried to allocate 20.00 MiB. GPU 0 has a total "
                        "capacity of 23.98 GiB", "RuntimeError: HIP error: out of memory", "hipErrorOutOfMemory",
                        "HIP error: hipErrorOutOfMemory"):
            self.assertEqual(A.classify_failure(amd_oom)[0], "memory", amd_oom)    # AMD's texts start the recovery
        self.assertEqual(A.classify_failure("RuntimeError: HIP error: hipErrorNoBinaryForGpu")[0], "gfx")
        # the LAST failure in the log counts
        self.assertEqual(A.classify_failure(cases["port"] + "\n" + cases["memory"])[0], "memory")

    def test_memory_fallback_order(self):
        s = A.Settings()
        plan = {"family": "flux_dev", "vram_mode": "normal",
                "gen": {"vae_tiled": False, "weights": "default", "width": 1024, "height": 1024}}
        tried = set()
        order = []
        while True:
            f = A.memory_fallback(s, plan, tried)
            if not f:
                break
            order.append(f[0])
        self.assertEqual(order, ["vae_tiled", "weights", "vram_mode", "width"])
        self.assertEqual(s["height"], "768")

    def test_comfy_error_text(self):
        body = {"error": {"message": "Prompt outputs failed validation"},
                "node_errors": {"1": {"class_type": "CheckpointLoaderSimple",
                                      "errors": [{"details": "ckpt_name: 'x' not in list"}]}}}
        t = A.explain_comfy_error(body)
        self.assertIn("failed validation", t)
        self.assertIn("CheckpointLoaderSimple: ckpt_name", t)


if __name__ == "__main__":
    unittest.main()
