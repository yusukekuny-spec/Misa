"""Tune's choices (with measured results replaced by fixed numbers): candidates, picture check, tie rule, saving."""
import tempfile, unittest
from _load import load_misa

A = load_misa()
# a 24 GB AMD card on which ComfyUI does NOT turn PyTorch attention on by itself (so Tune has it to try)
XTX = {"name": "Radeon PRO W6800 (24 GB test card)", "vendor": "amd", "vram_mb": 24576, "gfx": "gfx1030"}
HW = {"cpu": {"name": "x"}, "ram": {"total_mb": 131072}, "gpus": [XTX]}
FLUX = {"name": "flux.safetensors", "path": "/x/models/diffusion_models/flux.safetensors", "family": "flux_dev",
        "all_in_one": False, "dtype": "BF16", "weights_mb": 22700}


class TuneTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        A.PATHS.reset(self.tmp)
        A.ensure_dirs()
        A.RT.noninteractive = True
        self.saved = {k: getattr(A, k) for k in ("prepare_model", "tune_measure")}
        A.prepare_model = lambda s, hw, mi=None, quiet=False: (FLUX, {})

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(A, k, v)
        A.RT.noninteractive = False

    def run_tune(self, table):
        calls = []

        def fake(settings, hw, ov, label="", ref=None):
            calls.append((label, dict(ov), ref))
            r = dict(table.get(label, {"ok": True, "seconds": 20.0}))
            s = A.Settings(dict(settings))
            s.update(ov)
            r["plan"] = A.compute_plan(s, hw, FLUX)
            r.setdefault("file", f"/tmp/{label}.png")
            return r
        A.tune_measure = fake
        s = A.Settings({"model": "models/diffusion_models/flux.safetensors"})
        A.act_tune(s, HW, confirmed=True)
        return s, calls

    def test_candidates_for_amd_flux(self):
        base = A.compute_plan(A.Settings(), HW, FLUX)
        labels = [c[0] for c in A.tune_candidates(A.Settings(), HW, FLUX, base)]
        self.assertEqual(labels[0], "planned")
        self.assertIn("weights default", labels)          # planned is fp8 here, so full precision is measured too
        self.assertIn("pytorch attention", labels)
        self.assertIn("split attention", labels)
        self.assertIn("keep models on the card (highvram)", labels)

    def test_no_repeat_of_comfyui_defaults(self):
        hw = {"cpu": {"name": "x"}, "ram": {"total_mb": 131072}, "gpus": [dict(XTX, gfx="gfx1100")]}
        labels = [c[0] for c in A.tune_candidates(A.Settings(), hw, FLUX, A.compute_plan(A.Settings(), hw, FLUX))]
        self.assertNotIn("pytorch attention", labels)     # ComfyUI already uses it on gfx1100
        self.assertIn("split attention", labels)
        old = A.load_state
        A.load_state = lambda: {"torch": {"extras": ["sageattention"]}}
        try:
            labels = [c[0] for c in A.tune_candidates(A.Settings(), hw, FLUX, A.compute_plan(A.Settings(), hw, FLUX))]
        finally:
            A.load_state = old
        self.assertNotIn("sage attention", labels)        # not offered on AMD

    def test_reference_first_and_fastest_kept(self):
        table = {"planned": {"ok": True, "seconds": 10.0}, "weights default": {"ok": True, "seconds": 14.0},
                 "pytorch attention": {"ok": True, "seconds": 8.0}, "split attention": {"ok": True, "seconds": 12.0}}
        s, calls = self.run_tune(table)
        self.assertEqual(calls[0][0], "weights default")              # the full-precision picture is the reference
        self.assertIsNone(calls[0][2])
        self.assertEqual(calls[1][2], "/tmp/weights default.png")      # fp8 layouts are compared with it
        self.assertEqual(s["attention"], "pytorch")
        self.assertEqual(s["weights"], "fp8_e4m3fn")                  # made explicit from the measured layout
        prof = A.load_profiles()["flux.safetensors"]
        self.assertEqual(prof["tuned_values"]["attention"], "pytorch")
        self.assertEqual(A.perf_last("flux.safetensors", "tune")["seconds"], 8.0)

    def test_tie_prefers_fewer_changes(self):
        table = {"planned": {"ok": True, "seconds": 10.0}, "weights default": {"ok": False, "why": "out of memory"},
                 "pytorch attention": {"ok": True, "seconds": 9.8}, "split attention": {"ok": False, "why": "x"}}
        s, _ = self.run_tune(table)
        self.assertEqual(s["attention"], "auto")                      # 2% faster is noise: keep the plain layout

    def test_nothing_works_changes_nothing(self):
        table = {k: {"ok": False, "why": "x"} for k in ("planned", "weights default", "pytorch attention", "split attention",
                                                        "keep models on the card (highvram)")}
        s, _ = self.run_tune(table)
        self.assertEqual(s["weights"], "auto")
        self.assertNotIn("flux.safetensors", A.load_profiles())


if __name__ == "__main__":
    unittest.main()
