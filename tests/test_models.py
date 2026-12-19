"""Reading model files: family detection, components, problems, companion search. Synthetic headers only."""
import os, struct, tempfile, unittest
import _load as L

A = L.load_misa()


class ModelsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        A.PATHS.reset(self.tmp)
        A.RT.model_cache.clear()
        A.ensure_dirs()

    def mk(self, sub, name, tensors, **kw):
        return L.write_st(os.path.join(self.tmp, "models", sub, name), tensors, **kw)

    def test_families(self):
        cases = [("checkpoints", "a.safetensors", L.SD15, "sd15", True), ("checkpoints", "b.safetensors", L.SD2, "sd2", True),
                 ("checkpoints", "c.safetensors", L.SDXL, "sdxl", True), ("checkpoints", "d.safetensors", L.SDXL_REF, "sdxl_refiner", True),
                 ("checkpoints", "e.safetensors", L.SD3, "sd3", True),
                 ("diffusion_models", "f.safetensors", L.FLUX_DEV, "flux_dev", False),
                 ("diffusion_models", "g.safetensors", L.FLUX_SCHNELL, "flux_schnell", False),
                 ("diffusion_models", "h.safetensors", L.FLUX2, "flux2", False),
                 ("diffusion_models", "i.safetensors", L.CHROMA, "chroma", False),
                 ("diffusion_models", "j.safetensors", L.ZIMAGE, "zimage", False),
                 ("diffusion_models", "k.safetensors", L.LUMINA2, "lumina2", False),
                 ("diffusion_models", "l.safetensors", L.QWEN, "qwen_image", False),
                 ("diffusion_models", "m.safetensors", L.FLUX3, "flux3", False)]
        for sub, name, t, fam, aio in cases:
            mi = A.model_info(self.mk(sub, name, t))
            self.assertEqual(mi.get("family"), fam, name)
            self.assertEqual(bool(mi.get("all_in_one")), aio, name)

    def test_components(self):
        for t, role in ((L.CLIP_L, "clip_l"), (L.CLIP_G, "clip_g"), (L.T5, "t5xxl"), (L.QWEN3_4B, "qwen3_4b"),
                        (L.QWEN25VL, "qwen25vl_7b"), (L.VAE16, "vae16"), (L.VAE4, "vae4")):
            mi = A.model_info(self.mk("text_encoders", role + ".safetensors", t))
            self.assertEqual(mi.get("role"), role)
            self.assertIsNone(mi.get("family"))

    def test_lora_is_not_a_model(self):
        mi = A.model_info(self.mk("loras", "l.safetensors", L.LORA))
        self.assertEqual(mi.get("role"), "lora")
        self.assertIn("LoRA", A.model_problem(mi))

    def test_damaged_and_cut_files(self):
        p = os.path.join(self.tmp, "models", "checkpoints", "bad.safetensors")
        with open(p, "wb") as f:
            f.write(b"hello world, not a model")
        self.assertIn("error", A.model_info(p))
        good = self.mk("checkpoints", "cut.safetensors", L.SD15, big={k: 1000 for k in L.SD15})
        with open(good, "r+b") as f:
            f.truncate(os.path.getsize(good) - 500)
        A.RT.model_cache.clear()
        mi = A.model_info(good)
        self.assertIn("cut short", mi["error"])
        self.assertIn("cut short", A.model_problem(mi))

    def test_gui_only_and_list(self):
        self.mk("diffusion_models", "f3.safetensors", L.FLUX3)
        self.mk("checkpoints", "ok.safetensors", L.SD15)
        self.mk("checkpoints", "lora-in-wrong-place.safetensors", L.LORA)
        names = [os.path.basename(p) for p in A.list_models()]
        self.assertIn("ok.safetensors", names)
        self.assertIn("f3.safetensors", names)
        self.assertNotIn("lora-in-wrong-place.safetensors", names)
        self.assertIn("GUI", A.model_problem(A.model_info(os.path.join(self.tmp, "models", "diffusion_models", "f3.safetensors"))))

    def test_companions_by_content_not_name(self):
        flux = A.model_info(self.mk("diffusion_models", "flux.safetensors", L.FLUX_DEV))
        s = A.Settings()
        found, missing = A.companions(flux, s, {})
        self.assertEqual(missing, ["clip_l", "t5xxl", "vae16"])
        self.mk("text_encoders", "weird-name-1.safetensors", L.CLIP_L)
        self.mk("clip", "encoder.safetensors", L.T5)
        self.mk("vae", "something.safetensors", L.VAE16)
        A.RT.model_cache.clear()
        found, missing = A.companions(flux, s, {})
        self.assertEqual(missing, [])
        self.assertTrue(found["t5xxl"].endswith("encoder.safetensors"))
        self.assertEqual(A.comfy_name(found["t5xxl"]), "encoder.safetensors")

    def test_prefer_fp8_when_tight(self):
        a = self.mk("text_encoders", "t5xxl_fp16.safetensors", L.T5, big={"shared.weight": 4000})
        b = self.mk("text_encoders", "t5xxl_fp8_e4m3fn.safetensors", L.T5)
        self.assertEqual(A._prefer([a, b], True), b)
        self.assertEqual(A._prefer([a, b], False), a)

    def test_fast_model_name(self):
        mi = A.model_info(self.mk("checkpoints", "sdxl_lightning_4step.safetensors", L.SDXL))
        self.assertTrue(mi["fast"])

    def test_header_size_limits(self):
        p = os.path.join(self.tmp, "x.safetensors")
        with open(p, "wb") as f:
            f.write(struct.pack("<Q", 2**40))
        with self.assertRaises(ValueError):
            A.read_safetensors_header(p)

    def test_legacy_ckpt_is_guessed(self):
        p = os.path.join(self.tmp, "models", "checkpoints", "old.ckpt")
        with open(p, "wb") as f:
            f.write(b"\0" * 1000)
        mi = A.model_info(p)
        self.assertTrue(mi["guessed"])
        self.assertEqual(mi["family"], "sd15")


class LoraTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        A.PATHS.reset(self.tmp)
        A.RT.model_cache.clear()

    def lora(self, name, t, meta=None):
        return L.write_st(os.path.join(self.tmp, "models", "loras", name), t, meta)

    def test_group_from_metadata_and_keys(self):
        self.assertEqual(A.lora_group(self.lora("a.safetensors", L.LORA, {"ss_base_model_version": "sdxl_base_v1-0"})), "sdxl")
        self.assertEqual(A.lora_group(self.lora("b.safetensors", L.LORA, {"modelspec.architecture": "flux-1-dev/lora"})), "flux1")
        self.assertEqual(A.lora_group(self.lora("c.safetensors", L.LORA, {"ss_base_model_version": "sd_v1"})), "sd1")
        sd15 = {"lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn2_to_k.lora_down.weight": ("F16", [8, 768])}
        self.assertEqual(A.lora_group(self.lora("d.safetensors", sd15)), "sd1")
        xl = {"lora_te2_text_model_encoder_layers_0_mlp_fc1.lora_down.weight": ("F16", [8, 1280])}
        self.assertEqual(A.lora_group(self.lora("e.safetensors", xl)), "sdxl")
        fl = {"diffusion_model.double_blocks.0.img_attn.qkv.lora_A.weight": ("BF16", [16, 3072])}
        self.assertEqual(A.lora_group(self.lora("f.safetensors", fl)), "flux")
        self.assertIsNone(A.lora_group(self.lora("g.safetensors", {"x.weight": ("F16", [4])})))

    def test_mismatch_warning(self):
        L.write_st(os.path.join(self.tmp, "models", "checkpoints", "m.safetensors"), L.SD15)
        self.lora("xl.safetensors", L.LORA, {"ss_base_model_version": "sdxl_base_v1-0"})
        self.lora("fl.safetensors", {"diffusion_model.double_blocks.0.img_attn.qkv.lora_A.weight": ("BF16", [16, 3072])})
        s = A.Settings({"model": "models/checkpoints/m.safetensors", "lora": "xl.safetensors"})
        self.assertIn("made for SDXL models", A.lora_mismatch(s))
        s["lora"] = ""
        self.assertIsNone(A.lora_mismatch(s))
        L.write_st(os.path.join(self.tmp, "models", "diffusion_models", "f2.safetensors"), L.FLUX2)
        s = A.Settings({"model": "models/diffusion_models/f2.safetensors", "lora": "fl.safetensors"})
        self.assertIsNone(A.lora_mismatch(s))            # FLUX key names fit both FLUX.1 and FLUX.2: no false alarm


    def test_mismatch_checks_each_lora(self):
        L.write_st(os.path.join(self.tmp, "models", "checkpoints", "m.safetensors"), L.SD15)
        self.lora("xl.safetensors", L.LORA, {"ss_base_model_version": "sdxl_base_v1-0"})
        self.lora("one.safetensors", L.LORA, {"ss_base_model_version": "sd_v1"})
        s = A.Settings({"model": "models/checkpoints/m.safetensors"})
        found = A.lora_mismatches(s, ["one.safetensors", ("xl.safetensors", 0.8)])
        self.assertEqual(len(found), 1)
        self.assertIn("xl.safetensors", found[0])
        self.assertEqual(A.lora_mismatches(s, []), [])


class EditFlagTest(unittest.TestCase):
    """Qwen-Image-Edit has Qwen-Image's header: the file name tells them apart, with a per-model override."""
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        A.PATHS.reset(self.tmp)
        A.RT.model_cache.clear()
        A.ensure_dirs()

    def mk(self, name, t=L.QWEN):
        return L.write_st(os.path.join(self.tmp, "models", "diffusion_models", name), t)

    def test_name_decides(self):
        e = A.model_info(self.mk("qwen_image_edit_2511_fp8mixed.safetensors"))
        q = A.model_info(self.mk("qwen_image_fp8_e4m3fn.safetensors"))
        self.assertEqual((e["family"], q["family"]), ("qwen_image", "qwen_image"))
        self.assertTrue(e["edit"])
        self.assertFalse(q["edit"])
        self.assertEqual(A.family_spec(e)["label"], "Qwen-Image-Edit")
        self.assertEqual((A.family_spec(e)["steps"], A.family_spec(e)["cfg"]), (40, 3.0))
        self.assertEqual(A.family_spec(q)["label"], "Qwen-Image")
        f2 = A.model_info(self.mk("flux-2-klein-edit.safetensors", L.FLUX2))
        self.assertNotIn("edit", f2)                     # FLUX.2 takes references without an edit flag

    def test_override_in_profiles_and_by_caller(self):
        p = self.mk("my_renamed_model.safetensors")
        self.assertFalse(A.model_info(p)["edit"])
        A.set_edit_flag(p, True)
        self.assertTrue(A.model_info(p)["edit"])         # read again although the file did not change
        self.assertTrue(A.load_profiles()["my_renamed_model.safetensors"]["edit"])
        A.set_edit_flag(p, None)
        self.assertFalse(A.model_info(p)["edit"])
        self.assertTrue(A.is_edit_model(A.model_info(p), override=True))
        self.assertFalse(A.is_edit_model(A.model_info(self.mk("qwen_edit.safetensors")), override=False))


if __name__ == "__main__":
    unittest.main()
