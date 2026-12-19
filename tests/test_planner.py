"""What the planner SHOULD decide, argued by hand from the hardware (add a case with every planner change)."""
import unittest
from _load import load_misa

A = load_misa()
RAM = {"total_mb": 131072, "available_mb": 120000}
CPU = {"name": "Ryzen 9 5950X", "physical_cores": 16, "logical_cores": 32}
XTX = {"name": "Radeon RX 7900 XTX", "vendor": "amd", "vram_mb": 24576, "display": True, "gfx": "gfx1100"}
RTX4060 = {"name": "NVIDIA GeForce RTX 4060", "vendor": "nvidia", "vram_mb": 8192, "display": False, "compute_cap": "8.9"}
GTX1650 = {"name": "NVIDIA GeForce GTX 1650", "vendor": "nvidia", "vram_mb": 4096, "display": False, "compute_cap": "7.5"}
TINY = {"name": "Old card", "vendor": "nvidia", "vram_mb": 2048}
APPLE = {"name": "Apple M3", "vendor": "apple", "vram_mb": 22000, "unified": True}

SDXL = {"family": "sdxl", "all_in_one": True, "dtype": "F16", "weights_mb": 4900, "te_mb": 1600}
SD15 = {"family": "sd15", "all_in_one": True, "dtype": "F16", "weights_mb": 1640, "te_mb": 400}
FLUX = {"family": "flux_dev", "all_in_one": False, "dtype": "BF16", "weights_mb": 22700}
FLUX8 = {"family": "flux_dev", "all_in_one": False, "dtype": "F8_E4M3", "weights_mb": 11350}
TURBO = {"family": "sdxl", "all_in_one": True, "dtype": "F16", "weights_mb": 4900, "te_mb": 1600, "fast": True}


def hw(*gpus, ram=RAM):
    return {"cpu": CPU, "ram": ram, "gpus": list(gpus)}


def plan(h, mi, **set_):
    s = A.Settings()
    s.update(set_)
    return A.compute_plan(s, h, mi)


class PlannerTest(unittest.TestCase):
    def setUp(self):
        A.RT.overrides = {}

    def test_cpu_only(self):
        # no card: everything on the CPU, small pictures, no live preview
        p = plan(hw(), SD15)
        self.assertEqual(p["backend"], "cpu")
        self.assertIn("--cpu", p["launch"])
        self.assertEqual((p["gen"]["width"], p["gen"]["height"]), (512, 512))
        self.assertEqual(p["launch"][p["launch"].index("--preview-method") + 1], "none")
        self.assertEqual(plan(hw(), SDXL)["gen"]["width"], 768)

    def test_xtx_sdxl_needs_nothing_special(self):
        # 24 GB card that also drives the screen: 1.2 GB kept for the desktop; SDXL (4.9 GB) fits with room for
        # a 1024x1024 picture and a whole-picture decode; ComfyUI's own memory handling is left alone
        p = plan(hw(XTX), SDXL)
        self.assertEqual(p["backend"], "rocm")
        self.assertEqual(p["vram_mode"], "normal")
        self.assertEqual(p["launch"][:2], ["--reserve-vram", "1.2"])
        self.assertNotIn("--lowvram", p["launch"])
        self.assertEqual(p["gen"]["width"], 1024)
        self.assertFalse(p["gen"]["vae_tiled"])
        self.assertEqual(p["gen"]["weights"], "default")
        self.assertEqual((p["gen"]["steps"], p["gen"]["cfg"], p["gen"]["sampler"]), (30, 6.0, "dpmpp_2m"))

    def test_xtx_flux_bf16_goes_fp8(self):
        # FLUX dev in bf16 is 22.7 GB, more than the 23.3 GB left after the reserve with headroom -> fp8 weights
        # (11.4 GB); RDNA3 has no fp8 compute, so the plain fp8 storage variant
        p = plan(hw(XTX), FLUX)
        self.assertEqual(p["gen"]["weights"], "fp8_e4m3fn")
        self.assertEqual(p["gen"]["width"], 1024)
        self.assertEqual(p["gen"]["guidance"], 3.5)
        self.assertEqual(p["gen"]["cfg"], 1.0)

    def test_fp8_model_stays(self):
        # already fp8 on disk: nothing to halve
        self.assertEqual(plan(hw(XTX), FLUX8)["gen"]["weights"], "default")

    def test_rtx4060_flux_fp8_fast(self):
        # 8 GB Ada card: weights do not fit even in fp8, ComfyUI streams them; fp8 compute -> the _fast variant;
        # 40% of the card stays for the picture, enough for 1024x1024
        p = plan(hw(RTX4060), FLUX)
        self.assertEqual(p["gen"]["weights"], "fp8_e4m3fn_fast")
        self.assertEqual(p["vram_mode"], "normal")
        self.assertEqual(p["gen"]["width"], 1024)
        self.assertNotIn("--reserve-vram", p["launch"])      # not the display card

    def test_4gb_card_sdxl_lowvram_tiled(self):
        # 4 GB: SDXL weights (4.9 GB) > 80% of the 3.6 GB usable -> ComfyUI lowvram; decoding 1024x1024 (~2.7 GB)
        # does not fit next to it -> tiled decode
        p = plan(hw(GTX1650), SDXL)
        self.assertEqual(p["vram_mode"], "low")
        self.assertIn("--lowvram", p["launch"])
        self.assertTrue(p["gen"]["vae_tiled"])

    def test_4gb_card_sd15_is_fine(self):
        p = plan(hw(GTX1650), SD15)
        self.assertEqual(p["vram_mode"], "normal")
        self.assertEqual(p["gen"]["width"], 512)

    def test_2gb_card_novram(self):
        self.assertIn("--novram", plan(hw(TINY), SD15)["launch"])

    def test_apple_unified(self):
        p = plan(hw(APPLE, ram={"total_mb": 32768, "available_mb": 20000}), SDXL, backend="mps")
        self.assertEqual(p["vram_mode"], "normal")
        self.assertNotIn("--reserve-vram", p["launch"])

    def test_hand_set_values_win(self):
        p = plan(hw(XTX), SDXL, width="832", height="1216", steps="12", cfg="3.5", sampler="euler", vram_mode="high",
                 attention="split", vae_precision="fp32", reserve_vram_gb="0", weights="fp8_e4m3fn")
        self.assertEqual((p["gen"]["width"], p["gen"]["height"], p["gen"]["steps"]), (832, 1216, 12))
        self.assertEqual(p["gen"]["cfg"], 3.5)
        for f in ("--highvram", "--use-split-cross-attention", "--fp32-vae"):
            self.assertIn(f, p["launch"])
        self.assertNotIn("--reserve-vram", p["launch"])

    def test_sizes_are_multiples_of_64(self):
        p = plan(hw(XTX), SDXL, width="1000", height="777")
        self.assertEqual((p["gen"]["width"], p["gen"]["height"]), (960, 768))

    def test_fast_models(self):
        p = plan(hw(XTX), TURBO)
        self.assertEqual(p["gen"]["steps"], 8)
        self.assertLessEqual(p["gen"]["cfg"], 2.0)

    def test_command_line_overrides_win_and_are_temporary(self):
        A.RT.overrides = {"steps": "3", "width": "256", "height": "256"}
        try:
            p = plan(hw(XTX), SDXL, steps="40")
            self.assertEqual((p["gen"]["steps"], p["gen"]["width"]), (3, 256))
        finally:
            A.RT.overrides = {}
        self.assertEqual(plan(hw(XTX), SDXL, steps="40")["gen"]["steps"], 40)

    def test_big_pictures_decode_in_tiles(self):
        self.assertTrue(plan(hw(XTX), SDXL, width="2048", height="2048")["gen"]["vae_tiled"])

    def test_unknown_vram(self):
        # no size reported: an integrated-looking GPU is planned as 4 GB, a real NVIDIA card as 8 GB
        igpu = {"name": "Intel UHD", "vendor": "intel", "vram_mb": None}
        p = plan(hw(igpu), SDXL)
        self.assertEqual(p["vram_mode"], "low")
        self.assertTrue(any("assumes 4 GB" in n for n in p["notes"]))
        nv = {"name": "NVIDIA something", "vendor": "nvidia", "vram_mb": None}
        self.assertTrue(any("assumes 8 GB" in n for n in plan(hw(nv), SDXL)["notes"]))

    def test_backend_choice(self):
        self.assertEqual(A.auto_backend(hw(RTX4060)), "cuda")
        self.assertEqual(A.auto_backend(hw({"name": "Intel Arc A770", "vendor": "intel", "vram_mb": 16384})), "xpu")
        self.assertEqual(A.auto_backend(hw()), "cpu")

    def test_fp8_compute(self):
        self.assertTrue(A.fp8_compute(RTX4060))
        self.assertFalse(A.fp8_compute(GTX1650))
        self.assertFalse(A.fp8_compute(XTX))
        self.assertTrue(A.fp8_compute({"vendor": "amd", "gfx": "gfx1201"}))


class MultiGpuTest(unittest.TestCase):
    def test_gfx_names_follow_the_pci_slot(self):
        import tempfile, os
        root = tempfile.mkdtemp()
        for node, txt in (("0", "cpu_cores_count 16\ngfx_target_version 0\n"),
                          ("1", "gfx_target_version 100306\ndomain 0\nlocation_id 4352\n"),     # 0000:11:00.0 iGPU
                          ("10", "gfx_target_version 110000\ndomain 0\nlocation_id 768\n")):    # 0000:03:00.0 7900 XTX
            os.makedirs(os.path.join(root, node))
            open(os.path.join(root, node, "properties"), "w").write(txt)
        self.assertEqual(A.amd_gfx_targets(root), [("0000:11:00.0", "gfx1036"), ("0000:03:00.0", "gfx1100")])

    def test_biggest_device_is_used(self):
        hw = {"cpu": {"name": "x"}, "ram": {"total_mb": 65536},
              "gpus": [{"name": "Radeon RX 7900 XTX", "vendor": "amd", "vram_mb": 24576, "gfx": "gfx1100"}],
              "engine_devices": {"devices": [
                  {"type": "cuda", "name": "AMD Radeon Graphics", "vram_total": 2 * 2**30},        # the Ryzen iGPU
                  {"type": "cuda", "name": "AMD Radeon RX 7900 XTX", "vram_total": 24 * 2**30}]}}
        self.assertEqual(A.best_torch_device(hw), (1, 2))
        self.assertEqual(A.pick_gpu(hw)["name"], "AMD Radeon RX 7900 XTX")
        p = A.compute_plan(A.Settings(), hw, None)
        i = p["launch"].index("--cuda-device")
        self.assertEqual(p["launch"][i + 1], "1")
        hw["engine_devices"]["devices"] = hw["engine_devices"]["devices"][1:]
        self.assertNotIn("--cuda-device", A.compute_plan(A.Settings(), hw, None)["launch"])   # one card: nothing added


class NoSilentCpuTest(unittest.TestCase):
    """A GPU build of PyTorch with no card found must say so before every run (never a silent CPU fallback)."""

    def test_gpu_build_without_card_is_announced(self):
        p = plan(hw(), SD15, backend="cuda")
        self.assertIn("--cpu", p["launch"])
        note = [n for n in p["notes"] if n.startswith("no graphics card found although")]
        self.assertTrue(note and "--gpu-check" in note[0])

    def test_chosen_cpu_stays_quiet(self):
        p = plan(hw(), SD15, backend="cpu")
        self.assertFalse([n for n in p["notes"] if n.startswith("no graphics card found although")])


if __name__ == "__main__":
    unittest.main()



class AmdMemoryTest(unittest.TestCase):
    """AMD memory: Ryzen APUs share system RAM (carve-out + GTT); a separate Radeon always wins over an APU."""
    APU = {"name": "Radeon 780M", "vendor": "amd", "vram_mb": 512, "gtt_mb": 15800, "gfx": "gfx1103", "display": True}

    def test_apu_counts_its_shared_memory(self):
        g = A.finish_gpu_list([dict(self.APU)])[0]
        self.assertTrue(g["apu"] and g["unified"])
        self.assertEqual(g["vram_mb"], 512 + 15800)
        self.assertEqual(g["vram_carveout_mb"], 512)
        p = plan(hw(g, ram={"total_mb": 32768, "available_mb": 28000}), SD15)
        self.assertNotIn("--novram", p["launch"])          # not treated as a 512 MB card
        self.assertNotIn("--cpu", p["launch"])

    def test_radeon_beats_apu_with_more_shared_memory(self):
        big_apu = dict(self.APU, gtt_mb=48000)
        gpus = A.finish_gpu_list([big_apu, dict(XTX)])
        self.assertEqual([g["name"] for g in gpus], [XTX["name"]])

    def test_strix_halo_large_carveout(self):
        g = A.finish_gpu_list([{"name": "Radeon 8060S", "vendor": "amd", "vram_mb": 65536, "gtt_mb": 32000,
                                "gfx": "gfx1151"}])[0]
        self.assertTrue(g["apu"])
        self.assertEqual(g["vram_mb"], 65536 + 32000)
