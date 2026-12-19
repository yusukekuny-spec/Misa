"""The first start on a fresh PC: every question comes first, then install + model download run together without
further answers, and Misa ends at the first prompt."""
import builtins, io, os, tempfile, threading, time, unittest, contextlib
import _load as L

A = L.load_misa()


class FirstRunTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        A.PATHS.reset(self.tmp)
        A.ensure_dirs()
        A.RT.noninteractive = False
        A.RT.model_cache.clear()
        self.saved = {k: getattr(A, k) for k in ("install_engine", "download_model_file", "engine_installed",
                                                 "act_gpu_check", "clear", "py_version", "engine_python")}
        self.events = []
        self.installed = False

        def install(settings, hw):
            self.events.append(("install-start", time.time()))
            time.sleep(0.5)
            self.installed = True
            self.events.append(("install-end", time.time()))
            return True

        def dl(repo, path, folder, quiet=False, progress=None):
            self.events.append(("download", time.time(), quiet, threading.current_thread() is not threading.main_thread()))
            dest = os.path.join(A.PATHS.models, folder, os.path.basename(path))
            t = L.ZIMAGE if "diffusion_models" in folder else (L.QWEN3_4B if folder == "text_encoders" else L.VAE16)
            L.write_st(dest, t)
            return dest
        A.install_engine = install
        A.download_model_file = dl
        A.engine_installed = lambda: self.installed
        A.act_gpu_check = lambda *a, **k: self.events.append(("gpu-check", time.time()))
        A.clear = lambda: None
        self.hw = {"fingerprint": "abc", "cpu": {"name": "x"}, "ram": {"total_mb": 65536},
                   "gpus": [{"name": "Radeon RX 7900 XTX", "vendor": "amd", "vram_mb": 24576, "gfx": "gfx1100"}]}

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(A, k, v)

    def run_first(self, answers):
        feed = iter(answers)
        asked = []

        def fake_input(prompt=""):
            asked.append(prompt)
            return next(feed)
        old = builtins.input
        builtins.input = fake_input
        try:
            with contextlib.redirect_stdout(io.StringIO()) as out:
                s = A.Settings()
                r = A.first_run(s, self.hw)
        finally:
            builtins.input = old
        return r, s, asked, out.getvalue()

    def test_three_questions_then_unattended_to_first_prompt(self):
        r, s, asked, out = self.run_first(["", "", ""])           # Enter, Enter, Enter
        self.assertEqual(len(asked), 3, asked)                      # install? model? GPU check? - nothing after
        self.assertIn("Z-Image Turbo", out)                         # recommended for a 24 GB card
        self.assertEqual(r, "1")                                    # straight into Generate
        self.assertTrue(s["model"].endswith("z_image_turbo_bf16.safetensors"))
        names = [e[0] for e in self.events]
        self.assertEqual(names[-1], "gpu-check")
        dl = [e for e in self.events if e[0] == "download"]
        self.assertTrue(all(e[2] and e[3] for e in dl))             # quiet, in the background thread
        start = next(e[1] for e in self.events if e[0] == "install-start")
        end = next(e[1] for e in self.events if e[0] == "install-end")
        self.assertLess(dl[0][1], end)                              # downloading while the engine installs
        self.assertGreaterEqual(dl[0][1], start - 0.5)

    def test_small_card_gets_a_small_model_and_no_means_no(self):
        self.hw["gpus"] = [{"name": "GTX 1650", "vendor": "nvidia", "vram_mb": 4096, "compute_cap": "7.5"}]
        self.assertEqual(A.recommended_starter(self.hw)["id"], "sd15")
        self.hw["gpus"] = [{"name": "RTX 4060", "vendor": "nvidia", "vram_mb": 8188, "compute_cap": "8.9"}]
        self.assertEqual(A.recommended_starter(self.hw)["id"], "flux2_klein")
        r, s, asked, out = self.run_first(["n", "n", "n", ""])      # no install, no model, no check, Enter to leave
        self.assertIsNone(r)
        self.assertEqual([e for e in self.events], [])

    def test_failed_install_asks_again_next_start(self):
        A.install_engine = lambda settings, hw: False             # e.g. the internet went away
        r, s, asked, out = self.run_first(["", "n", "n", ""])     # install yes, no model, no check, Enter to leave
        self.assertIsNone(r)
        self.assertNotEqual(s.get("wizard_fp"), "abc")            # so the next start offers the install again


if __name__ == "__main__":
    unittest.main()
