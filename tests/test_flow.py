"""Whole flows with a REAL Misa process and a fake ComfyUI (tests/fake): generate, self-adjust, ownership, read-only."""
import json, os, signal, socket, subprocess, sys, tempfile, time, unittest
import _load as L

A = L.load_misa()


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Flow(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.root = L.make_root(self.tmp)
        self.port = free_port()
        os.makedirs(os.path.join(self.root, "config"), exist_ok=True)
        L.write_st(os.path.join(self.root, "models", "checkpoints", "m.safetensors"), L.SD15)
        self.settings({"port": self.port, "model": "models/checkpoints/m.safetensors", "open_images": False})
        self.procs = []

    def tearDown(self):
        for p in self.procs:
            if p.poll() is None:
                p.kill()
        st = os.path.join(self.root, "config", "state.json")
        try:
            pid = json.load(open(st)).get("server", {}).get("pid")
            if pid:
                os.kill(pid, signal.SIGKILL)
        except (OSError, ValueError):
            pass

    def settings(self, extra):
        p = os.path.join(self.root, "config", "settings.json")
        cur = json.load(open(p)) if os.path.exists(p) else {}
        cur.update(extra)
        with open(p, "w") as f:
            json.dump(cur, f)

    def read_settings(self):
        with open(os.path.join(self.root, "config", "settings.json")) as f:
            return json.load(f)

    def misa(self, *args, timeout=120):
        env = dict(os.environ, MISA_NO_DEBUG_LOG="1", NO_COLOR="1")
        r = subprocess.run([sys.executable, "-I", os.path.join(self.root, "misa.py")] + list(args), capture_output=True,
                           text=True, timeout=timeout, env=env, cwd=self.tmp, stdin=subprocess.DEVNULL)
        return r.returncode, r.stdout + r.stderr

    def comfy_alive(self):
        out = subprocess.run(["pgrep", "-f", os.path.join(self.root, "bin", "ComfyUI", "main.py")], capture_output=True, text=True)
        return out.stdout.strip()

    def test_gpu_check_writes_one_log(self):
        # the test model is normally built inside ComfyUI's Python; here a stand-in file of the same kind is placed
        L.write_st(os.path.join(self.root, "models", "checkpoints", ".misa-check", "misa-tiny-sd15.safetensors"), L.SD15)
        rc, out = self.misa("--gpu-check", timeout=300)
        self.assertEqual(rc, 0, out)
        self.assertIn("Render (built-in test model)", out)
        self.assertIn("Render (m.safetensors)", out)
        logs = [f for f in os.listdir(os.path.join(self.root, "logs")) if f.startswith("misa-gpu-check-")]
        self.assertEqual(len(logs), 1)
        text = open(os.path.join(self.root, "logs", logs[0]), encoding="utf-8").read()
        self.assertIn("RESULT: PASS", text)
        self.assertIn("pytorch: ", text)
        self.assertNotIn(self.root, text)                     # paths are removed from the shareable log
        st = json.load(open(os.path.join(self.root, "config", "state.json")))
        self.assertTrue(st["gpu_check"]["passed"])
        A.PATHS.reset(self.root)
        self.assertNotIn("misa-tiny", " ".join(A.list_models()))   # the test model never shows up in model lists

    def test_prompts_from_a_file(self):
        pf = os.path.join(self.tmp, "prompts.txt")
        with open(pf, "w", encoding="utf-8") as f:
            f.write("# my list\na red fox --seed 1\n\na blue bird --count 2\n")
        rc, out = self.misa("--generate", "@" + pf, "--size", "128x128")
        self.assertEqual(rc, 0, out)
        self.assertIn("2 prompt(s)", out)
        self.assertIn("2 of 2 prompts made pictures", out)
        self.assertEqual(out.count("Saved outputs/"), 3)
        rc, out = self.misa("--generate", "@" + os.path.join(self.tmp, "nope.txt"))
        self.assertEqual(rc, 2)
        self.assertIn("Cannot read the prompt file", out)

    def test_picture_to_picture(self):
        start = os.path.join(self.tmp, "start picture.png")
        A.png_write(start, 16, 16, bytes(range(256)) * 3)
        rc, out = self.misa("--generate", "make it winter", "--init", start, "--denoise", "0.4", "--size", "128x128")
        self.assertEqual(rc, 0, out)
        staged = [f for f in os.listdir(os.path.join(self.root, "inputs")) if f.startswith("misa-init-")]
        self.assertEqual(len(staged), 1)
        rc, out = self.misa("--generate", "bigger", "--upscale", "--size", "128x128")
        self.assertEqual(rc, 0, out)
        self.assertIn("plain resizing", out)
        rc, out = self.misa("--generate", "x", "--init", os.path.join(self.tmp, "missing.png"))
        self.assertEqual(rc, 2)
        self.assertIn("start picture not found", out)

    def test_generate_end_to_end(self):
        rc, out = self.misa("--generate", "a red fox", "--seed", "3", "--count", "2", "--size", "128x128")
        self.assertEqual(rc, 0, out)
        files = [ln for ln in out.splitlines() if ln.endswith(".png") and ln.startswith("/")]
        self.assertEqual(len(files), 2, out)
        for f in files:
            self.assertTrue(os.path.isfile(f))
            self.assertTrue(f.startswith(os.path.join(self.root, "outputs")))
        hist = [json.loads(x) for x in open(os.path.join(self.root, "data", "history.jsonl"))]
        self.assertEqual([h["seed"] for h in hist], [3, 4])
        self.assertEqual(hist[0]["gen"]["width"], 128)
        self.assertEqual(self.read_settings().get("width", "auto"), "auto")      # --size is for this run only
        self.assertEqual(self.comfy_alive(), "", "Misa must stop the ComfyUI it started when it exits")
        log = open(os.path.join(self.root, "logs", "comfyui.log")).read()
        self.assertIn("--models-directory " + os.path.join(self.root, "models"), log)
        self.assertIn("--offline", log)

    def test_out_option(self):
        dst = os.path.join(self.tmp, "pic.png")
        rc, out = self.misa("--generate", "x", "--out", dst)
        self.assertEqual(rc, 0, out)
        self.assertTrue(os.path.isfile(dst))

    def test_memory_failure_self_adjusts(self):
        L.set_mode(self.root, oom_unless_tiled=True)
        rc, out = self.misa("--generate", "a castle")
        self.assertEqual(rc, 0, out)
        self.assertIn("Adjusted for this model: Tiled decode = on", out)
        self.assertEqual(self.read_settings()["vae_tiled"], "on")
        prof = json.load(open(os.path.join(self.root, "config", "profiles.json")))
        self.assertEqual(prof["m.safetensors"]["settings"]["vae_tiled"], "on")

    def test_memory_failure_that_nothing_fixes_ends(self):
        # every step of the fallback is tried once, each is announced, then Misa stops with a clear message
        L.set_mode(self.root, oom_always=True)
        self.settings({"width": "1024", "height": "1024"})
        t0 = time.time()
        rc, out = self.misa("--generate", "a castle", timeout=120)
        self.assertNotEqual(rc, 0)
        self.assertLess(time.time() - t0, 100)
        for fix in ("Tiled decode = on", "Picture width = 768"):              # (no low-memory mode step: this test PC has no GPU)
            self.assertEqual(out.count("Adjusted for this model: " + fix), 1, out)
        self.assertIn("already tried everything", out)
        rc, out = self.misa("--status")
        self.assertIn("Misa changed picture size 768x768", out)        # the quality drop stays visible

    def test_dark_picture_is_kept_without_changes(self):
        L.set_mode(self.root, dark=True)
        rc, out = self.misa("--generate", "a night sky")
        self.assertEqual(rc, 0, out)
        self.assertNotIn("Adjusted for this model", out)
        self.assertNotIn("black", out)

    def test_black_picture_self_adjusts(self):
        L.set_mode(self.root, black_unless_fp32=True)
        rc, out = self.misa("--generate", "a castle")
        self.assertEqual(rc, 0, out)
        self.assertIn("VAE precision = fp32", out)
        self.assertEqual(self.read_settings()["vae_precision"], "fp32")
        self.assertIn("--fp32-vae", open(os.path.join(self.root, "logs", "comfyui.log")).read())

    def test_unknown_start_option_is_dropped(self):
        L.set_mode(self.root, reject_args=["--weird-flag"])
        open(os.path.join(self.root, "bin", "ComfyUI", "comfy", "cli_args.py"), "a").write('parser.add_argument("--weird-flag")\n')
        self.settings({"extra_comfy_args": "--weird-flag"})
        rc, out = self.misa("--generate", "x")
        self.assertEqual(rc, 0, out)
        self.assertIn("Leaving out: --weird-flag", out)

    def test_start_failure_is_explained(self):
        L.set_mode(self.root, start_error="ModuleNotFoundError: No module named 'av'")
        rc, out = self.misa("--generate", "x")
        self.assertNotEqual(rc, 0)
        self.assertIn("a Python package ComfyUI needs is missing", out)
        self.assertIn("Repairing ComfyUI's Python packages", out)

    def test_foreign_server_is_left_alone(self):
        # a ComfyUI started by hand on Misa's port: Misa uses the next free port and never stops the other one
        fake = os.path.join(self.tmp, "other")
        os.makedirs(fake)
        import shutil
        shutil.copy2(os.path.join(L.FAKE, "fake_comfy.py"), os.path.join(fake, "main.py"))
        p = subprocess.Popen([sys.executable, os.path.join(fake, "main.py"), "--port", str(self.port)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.procs.append(p)
        for _ in range(50):
            if A.port_busy("127.0.0.1", self.port):
                break
            time.sleep(0.1)
        rc, out = self.misa("--generate", "x")
        self.assertEqual(rc, 0, out)
        self.assertIn("not Misa's ComfyUI", out)
        self.assertIsNone(p.poll(), "the hand-started server must still run")
        rc, out = self.misa("--status")
        self.assertIn("foreign", out)

    def test_read_only_modes_write_nothing(self):
        empty = os.path.join(self.tmp, "Empty")
        os.makedirs(empty)
        import shutil
        shutil.copy2(L.TARGET, os.path.join(empty, "misa.py"))
        for args in (["--status"], ["--status", "--json"], ["--scan"], ["--report"]):
            r = subprocess.run([sys.executable, "-I", os.path.join(empty, "misa.py")] + args, capture_output=True, text=True,
                               timeout=60, env=dict(os.environ, MISA_NO_DEBUG_LOG="1"))
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertEqual(sorted(os.listdir(empty)), ["misa.py"], args)
        j = json.loads(subprocess.run([sys.executable, "-I", os.path.join(empty, "misa.py"), "--json"], capture_output=True,
                                      text=True, timeout=60).stdout)
        self.assertEqual(j["misa"], A.MISA_VERSION)

    def test_single_instance_lock(self):
        L.set_mode(self.root, slow=0.5)
        p = subprocess.Popen([sys.executable, "-I", os.path.join(self.root, "misa.py"), "--generate", "slow one"],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=dict(os.environ, MISA_NO_DEBUG_LOG="1"))
        self.procs.append(p)
        time.sleep(1.5)
        rc, out = self.misa("--generate", "second")
        self.assertEqual(rc, 3, out)
        self.assertIn("already open", out)
        p.wait(timeout=120)

    def test_bad_model_is_explained(self):
        L.write_st(os.path.join(self.root, "models", "diffusion_models", "flux.safetensors"), L.FLUX_DEV)
        rc, out = self.misa("--generate", "x", "--model", "flux.safetensors")
        self.assertNotEqual(rc, 0)
        self.assertIn("also needs", out)
        self.assertIn("T5-XXL", out)

    def test_workflow_cli(self):
        wf = {"1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "m.safetensors"}},
              "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "old", "clip": ["1", 1]}},
              "4": {"class_type": "EmptyLatentImage", "inputs": {"width": 64, "height": 64, "batch_size": 1}},
              "5": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "seed": 1, "steps": 2, "cfg": 7, "sampler_name": "euler",
                                                         "scheduler": "normal", "positive": ["2", 0], "negative": ["2", 0],
                                                         "latent_image": ["4", 0], "denoise": 1}},
              "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
              "7": {"class_type": "SaveImage", "inputs": {"images": ["6", 0], "filename_prefix": "x"}}}
        os.makedirs(os.path.join(self.root, "workflows"), exist_ok=True)
        json.dump(wf, open(os.path.join(self.root, "workflows", "w.json"), "w"))
        rc, out = self.misa("--workflow", "w.json", "a new prompt", "--seed", "11")
        self.assertEqual(rc, 0, out)
        h = json.loads(open(os.path.join(self.root, "data", "history.jsonl")).read().splitlines()[-1])
        self.assertEqual((h["prompt"], h["seed"]), ("a new prompt", 11))

    def test_background_server_outlives_misa(self):
        # menu 3 (scripted): ComfyUI keeps running for other programs; a later Misa session reuses it and leaves it
        # running at Exit; menu 3 -> Stop ends it
        rc, out = self.misa("--yes", "3")
        self.assertEqual(rc, 0, out)
        self.assertTrue(self.comfy_alive(), out)
        rc, out = self.misa("--generate", "reuse")
        self.assertEqual(rc, 0, out)
        self.assertNotIn("Starting ComfyUI", out)
        self.assertTrue(self.comfy_alive())
        r = subprocess.run([sys.executable, "-I", os.path.join(self.root, "misa.py"), "3"], input="1\n\n0\n",
                           capture_output=True, text=True, timeout=60, env=dict(os.environ, NO_COLOR="1"))
        self.assertIn("ComfyUI stopped.", r.stdout)
        time.sleep(0.5)
        self.assertEqual(self.comfy_alive(), "")

    def test_selftest_quick(self):
        rc, out = self.misa("--selftest", "quick", timeout=300)
        self.assertEqual(rc, 0, out)
        self.assertIn("checks passed", out)
        self.assertIn("test picture made", out)


class OddPathFlow(Flow):
    """The same flows from a folder whose path has spaces and non-English characters."""
    def setUp(self):
        real = tempfile.mkdtemp
        tempfile.mkdtemp = lambda *a, **k: real(prefix="Ária test 画像 ")
        try:
            super().setUp()
        finally:
            tempfile.mkdtemp = real
        self.assertIn(" ", self.root)

    def test_uninstall_keeps_user_files(self):
        rc, out = self.misa("--generate", "x")
        self.assertEqual(rc, 0, out)
        os.makedirs(os.path.join(self.root, "bin", "ComfyUI", "custom_nodes", "MyPack"))
        rc, out = self.misa("--uninstall")                       # without --yes nothing is removed
        self.assertTrue(os.path.isdir(os.path.join(self.root, "bin")))
        rc, out = self.misa("--uninstall", "--yes")
        self.assertEqual(rc, 0, out)
        self.assertFalse(os.path.exists(os.path.join(self.root, "bin")))
        self.assertTrue(os.path.isdir(os.path.join(self.root, "custom_nodes-kept", "MyPack")))
        self.assertTrue(os.path.isfile(os.path.join(self.root, "models", "checkpoints", "m.safetensors")))
        self.assertTrue(os.listdir(os.path.join(self.root, "outputs")))
        self.assertTrue(os.path.isfile(os.path.join(self.root, "config", "settings.json")))
        self.assertFalse(self.comfy_alive())
        rc, out = self.misa("--uninstall", "--yes")              # twice: nothing left, and it says so
        self.assertEqual(rc, 0, out)
        self.assertIn("Nothing to remove", out)
        A.PATHS.reset(self.root)                                # a later install puts the kept nodes back
        os.makedirs(A.PATHS.custom_nodes)
        A.restore_kept_nodes()
        self.assertTrue(os.path.isdir(os.path.join(A.PATHS.custom_nodes, "MyPack")))
        self.assertFalse(os.path.exists(os.path.join(self.root, "custom_nodes-kept")))


if __name__ == "__main__":
    unittest.main()
