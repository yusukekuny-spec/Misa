"""The first start on a fresh PC: every question comes first, then the confirmed queue runs without further input."""
import builtins, io, os, tempfile, threading, time, unittest, contextlib
from unittest.mock import patch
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
                                                 "act_gpu_check", "clear", "py_version", "engine_python",
                                                 "install_tool")}
        self.events = []
        self.installed = False

        def install(settings, hw):
            self.events.append(("install-start", time.time()))
            time.sleep(0.5)
            self.installed = True
            self.events.append(("install-end", time.time()))
            return True

        def dl(repo, path, folder, quiet=False, progress=None, unattended=False):
            self.events.append(("download", time.time(), unattended and not quiet, threading.current_thread() is not threading.main_thread()))
            dest = os.path.join(A.PATHS.models, folder, os.path.basename(path))
            t = next((t for f, n, t in L.SET_3D if n == os.path.basename(path)), L.VAE16)
            L.write_st(dest, t)
            return dest
        A.install_engine = install
        A.download_model_file = dl
        A.engine_installed = lambda: self.installed
        A.install_tool = lambda settings, tool, **k: self.events.append(("tool", tool, time.time())) or True
        A.act_gpu_check = lambda *a, **k: self.events.append(("gpu-check", time.time())) or True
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
            self.assertFalse(self.events, "prompt after setup started")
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

    def test_confirmed_queue_runs_without_more_questions(self):
        # Engine, TRELLIS, three optional variants, picture model, two tools, GPU, confirm.
        with patch.object(A.shutil, "disk_usage") as disk:
            disk.return_value.free = 100 * 2**30
            r, s, asked, out = self.run_first(["y","y","n","n","n","n","y","y","y","1"])
        self.assertEqual(len(asked), 10, asked)
        self.assertIn("How do you want to get these", asked[-1])
        self.assertIn("huggingface.co (models), github.com/Comfy-Org (ComfyUI)", out)
        self.assertIn("TRELLIS.2", asked[1])
        self.assertIsNone(r)
        self.assertTrue(A.RT.setup_finished)
        self.assertEqual(s["wizard_fp"], "abc")
        self.assertEqual(s["model"], "")
        self.assertEqual(A.models_3d(s)[1], [])
        names = [e[0] for e in self.events]
        self.assertEqual([e[1] for e in self.events if e[0] == "tool"], ["blender", "godot"])
        self.assertLess(names.index("install-end"), names.index("tool"))
        self.assertEqual(names[-1], "gpu-check")
        self.assertTrue(all(e[2] for e in self.events if e[0] == "download"))
        plan = A.load_json(A.setup_queue_path(), {})
        self.assertEqual(plan["results"], dict.fromkeys(["engine","trellis2","blender","godot","check"],"done"))

    def test_small_card_gets_a_small_model_and_no_means_no(self):
        self.hw["gpus"] = [{"name": "GTX 1650", "vendor": "nvidia", "vram_mb": 4096, "compute_cap": "7.5"}]
        self.assertEqual(A.recommended_starter(self.hw)["id"], "sd15")
        self.hw["gpus"] = [{"name": "RTX 4060", "vendor": "nvidia", "vram_mb": 8188, "compute_cap": "8.9"}]
        self.assertEqual(A.recommended_starter(self.hw)["id"], "flux2_klein")
        r, s, asked, out = self.run_first(["n"] * 8)
        self.assertIsNone(r)
        self.assertEqual([e for e in self.events], [])

    def test_failed_install_asks_again_next_start(self):
        A.install_engine = lambda settings, hw: False             # e.g. the internet went away
        r, s, asked, out = self.run_first(["y"] + ["n"] * 8 + ["1"])
        self.assertIsNone(r)
        self.assertNotEqual(s.get("wizard_fp"), "abc")
        A.install_engine = lambda settings, hw: True
        _, resumed, prompts, _ = self.run_first(["y"])
        self.assertEqual(len(prompts), 1)
        self.assertIn("Resume unfinished setup", prompts[0])
        self.assertEqual(resumed["wizard_fp"], "abc")


if __name__ == "__main__":
    unittest.main()
