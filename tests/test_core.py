"""Settings, files, command line: the building blocks."""
import json, os, sys, tempfile, unittest
from _load import load_misa

A = load_misa()

class SettingsTest(unittest.TestCase):
    def test_unknown_key_raises(self):
        s = A.Settings()
        with self.assertRaises(KeyError):
            s["no_such_setting"] = 1
        with self.assertRaises(KeyError):
            s.get("typo")

    def test_bad_values_fall_back(self):
        s = A.Settings({"port": "x", "vram_mode": "huge", "width": "abc", "batch": 99, "offline": "yes",
                        "steps": 30, "cfg": "4.5", "sampler": "euler a", "zzz": 1})
        self.assertEqual(s["port"], 8188)
        self.assertEqual(s["vram_mode"], "auto")
        self.assertEqual(s["width"], "auto")
        self.assertEqual(s["batch"], 1)
        self.assertIs(s["offline"], True)
        self.assertEqual(s["steps"], 30)
        self.assertEqual(s["cfg"], "4.5")
        self.assertEqual(s["sampler"], "auto")
        self.assertEqual(len(s.problems), 7)

    def test_every_default_is_valid(self):
        for k, v in A.DEFAULT_SETTINGS.items():
            self.assertIsNone(A.setting_problem(k, v), k)

    def test_choices_cover_defaults(self):
        for k, opts in A.SETTING_CHOICES.items():
            self.assertIn(A.DEFAULT_SETTINGS[k], opts, k)

class FilesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        A.PATHS.reset(self.tmp)
        A.RT.read_only = False

    def test_corrupt_json_kept_aside(self):
        p = os.path.join(self.tmp, "x.json")
        with open(p, "w") as f:
            f.write("{broken")
        self.assertEqual(A.load_json(p, {}), {})
        self.assertFalse(os.path.exists(p))
        self.assertTrue(any(n.startswith("x.json.corrupt-") for n in os.listdir(self.tmp)))

    def test_wrong_kind_of_json(self):
        p = os.path.join(self.tmp, "y.json")
        with open(p, "w") as f:
            f.write("[1,2]")
        self.assertEqual(A.load_json(p, {}), {})

    def test_save_is_atomic_and_read_only_writes_nothing(self):
        p = os.path.join(self.tmp, "c", "s.json")
        self.assertTrue(A.save_json(p, {"a": 1}))
        self.assertEqual(json.load(open(p)), {"a": 1})
        A.RT.read_only = True
        try:
            self.assertFalse(A.save_json(os.path.join(self.tmp, "c", "t.json"), {}))
            self.assertFalse(os.path.exists(os.path.join(self.tmp, "c", "t.json")))
        finally:
            A.RT.read_only = False

    def test_profiles_swap_with_model(self):
        A.ensure_dirs()
        s = A.Settings()
        s["model"] = "models/checkpoints/a.safetensors"
        s["steps"] = "40"
        s["weights"] = "fp8_e4m3fn"
        changed = A.switch_model(s, "models/checkpoints/b.safetensors")
        self.assertEqual(s["steps"], "auto")
        self.assertIn("steps", changed)
        A.switch_model(s, "models/checkpoints/a.safetensors")
        self.assertEqual(s["steps"], "40")
        self.assertEqual(s["weights"], "fp8_e4m3fn")

    def test_rel_paths(self):
        p = os.path.join(self.tmp, "models", "x.safetensors")
        self.assertEqual(A.rel_to_root(p), os.path.join("models", "x.safetensors"))
        self.assertEqual(A.abs_from_root("models/x.safetensors"), p)

class CliTest(unittest.TestCase):
    def test_parse(self):
        c = A.parse_cli(["--generate", "a cat", "--seed", "5", "--size", "512x768"])
        self.assertEqual(c["values"]["--generate"], "a cat")
        self.assertEqual(c["values"]["--seed"], "5")
        c = A.parse_cli(["3", "--yes"])
        self.assertEqual(c["positional"], ["3"])
        c = A.parse_cli(["--selftest"])
        self.assertIn("--selftest", c["flags"])
        with self.assertRaises(ValueError):
            A.parse_cli(["--bogus"])
        with self.assertRaises(ValueError):
            A.parse_cli(["--generate"])

    def test_prompt_options(self):
        p, o = A.parse_prompt_options('a red fox --seed 7 --count 3 --neg "blurry, dark"')
        self.assertEqual(p, "a red fox")
        self.assertEqual(o, {"seed": 7, "count": 3, "neg": "blurry, dark"})
        p, o = A.parse_prompt_options("it's --weird")
        self.assertEqual(p, "it's --weird")
        p, o = A.parse_prompt_options("x --count 999")
        self.assertEqual(o["count"], 64)

    def test_clean_text(self):
        self.assertEqual(A.clean_text("a\x1b]0;title\x07b\x1b[2Jc"), "abc")
        self.assertEqual(A.clean_text("\x1b[31mred\x1b[0m"), "\x1b[31mred\x1b[0m")

    def test_is_uint(self):
        self.assertTrue(A.is_uint("12"))
        self.assertFalse(A.is_uint("²"))
        self.assertFalse(A.is_uint("-1"))

    def test_semver(self):
        self.assertEqual(A._semver("v0.47.3"), (0, 47, 3))
        self.assertIsNone(A._semver("v0.47.3-rc1"))

if __name__ == "__main__":
    unittest.main()

class DownloadTest(unittest.TestCase):
    """download(): a cut connection keeps the .part file and the next call continues it with an HTTP Range request."""
    DATA = bytes(range(256)) * 4096          # 1 MiB

    class Resp:
        def __init__(self, body, status, headers, cut_after=None):
            self.body, self.status, self.headers, self.cut = body, status, headers, cut_after
            self.pos = 0

        def read(self, n):
            if self.cut is not None and self.pos >= self.cut:
                raise ConnectionResetError("connection reset")
            end = self.pos + n if self.cut is None else min(self.pos + n, self.cut)
            chunk = self.body[self.pos:end]
            self.pos = end
            return chunk

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.dest = os.path.join(self.tmp, "m.safetensors")
        self.calls = []
        self.old = A.http_open

    def tearDown(self):
        A.http_open = self.old

    def serve(self, cut_after=None, honour_range=True):
        def fake(url, timeout, local=False, headers=None):
            rng = (headers or {}).get("Range")
            self.calls.append(rng)
            if rng and honour_range:
                start = int(rng[6:-1])
                body = self.DATA[start:]
                return self.Resp(body, 206, {"Content-Length": str(len(body)),
                                             "Content-Range": f"bytes {start}-{len(self.DATA) - 1}/{len(self.DATA)}"}, cut_after)
            return self.Resp(self.DATA, 200, {"Content-Length": str(len(self.DATA))}, cut_after)
        A.http_open = fake

    def test_disk_full_removes_the_part_and_says_so(self):
        import errno, io
        self.serve()

        class Full(io.BytesIO):
            def write(self, b):
                if self.tell() + len(b) > 1000:
                    raise OSError(errno.ENOSPC, "No space left on device")
                return super().write(b)
        real_open = open
        A.open = lambda p, mode="r", *a, **k: Full() if p.endswith(".part") and "b" in mode and "r" not in mode \
            else real_open(p, mode, *a, **k)
        open(self.dest + ".part", "wb").close()
        try:
            with self.assertRaises(RuntimeError) as cm:
                A.download("https://x/m", self.dest, ask_unverified=False, quiet=True)
        finally:
            del A.open
        self.assertIn("disk is full", str(cm.exception))
        self.assertFalse(os.path.exists(self.dest + ".part"))    # the space is given back, not kept "to resume"

    def test_resume_after_cut(self):
        import hashlib
        digest = "sha256:" + hashlib.sha256(self.DATA).hexdigest()
        self.serve(cut_after=300_000)
        with self.assertRaises(A.DownloadCut):
            A.download("https://x/m", self.dest, digest)
        self.assertGreater(os.path.getsize(self.dest + ".part"), 0)
        self.serve()
        A.download("https://x/m", self.dest, digest)
        self.assertTrue(self.calls[-1].startswith("bytes="))
        with open(self.dest, "rb") as f:
            self.assertEqual(f.read(), self.DATA)
        self.assertFalse(os.path.exists(self.dest + ".part"))

    def test_server_without_range_starts_again(self):
        import hashlib
        with open(self.dest + ".part", "wb") as f:
            f.write(b"junk" * 100)
        self.serve(honour_range=False)
        A.download("https://x/m", self.dest, "sha256:" + hashlib.sha256(self.DATA).hexdigest())
        with open(self.dest, "rb") as f:
            self.assertEqual(f.read(), self.DATA)

    def test_bad_checksum_discards(self):
        self.serve()
        with self.assertRaises(RuntimeError):
            A.download("https://x/m", self.dest, "sha256:" + "0" * 64)
        self.assertFalse(os.path.exists(self.dest + ".part"))
        self.assertFalse(os.path.exists(self.dest))

class PreflightTest(unittest.TestCase):
    def test_disk_space_checked_before_first_install(self):
        tmp = tempfile.mkdtemp()
        A.PATHS.reset(tmp)
        old = A.shutil.disk_usage
        A.shutil.disk_usage = lambda p: type("U", (), {"free": 3 * 2**30})()
        try:
            with self.assertRaises(RuntimeError) as e:
                A.install_preflight("rocm")
            self.assertIn("disk space", str(e.exception))
            # A tmpfs can be smaller than the real installation drive.
            A.shutil.disk_usage = lambda p: type("U", (), {"free": 64 * 2**30})()
            A.install_preflight("cpu")
        finally:
            A.shutil.disk_usage = old

class FreeSpaceTest(unittest.TestCase):
    def test_lists_only_leftovers_and_removes_them(self):
        import _load as L
        tmp = tempfile.mkdtemp()
        A.PATHS.reset(tmp)
        A.ensure_dirs()
        model = L.write_st(os.path.join(tmp, "models", "checkpoints", "m.safetensors"), L.SD15)
        part = os.path.join(tmp, "models", "checkpoints", "big.safetensors.part")
        open(part, "wb").write(b"x" * 1000)
        os.makedirs(os.path.join(tmp, "outputs", "misa-tune"))
        open(os.path.join(tmp, "outputs", "misa-tune", "t.png"), "wb").write(b"x" * 10)
        pic = os.path.join(tmp, "outputs", "mine.png")
        open(pic, "wb").write(b"x" * 10)
        labels = " ".join(x[0] for x in A.space_items())
        self.assertIn("unfinished downloads", labels)
        self.assertIn("leftover test pictures", labels)
        A.RT.noninteractive = True                       # choose() default 1 = first item; yes() default = yes
        try:
            while A.space_items():
                A.act_free_space(A.Settings())
        finally:
            A.RT.noninteractive = False
        self.assertFalse(os.path.exists(part))
        self.assertTrue(os.path.isfile(model))
        self.assertTrue(os.path.isfile(pic))

class TorchPinTest(unittest.TestCase):
    """requirements.txt files (ComfyUI's, custom nodes') are installed with PyTorch held at the card's build."""
    def test_constraints_passed_to_pip(self):
        tmp = tempfile.mkdtemp()
        A.PATHS.reset(tmp)
        os.makedirs(os.path.join(tmp, "bin", "ComfyUI", "custom_nodes", "Pack"))
        open(os.path.join(tmp, "bin", "ComfyUI", "custom_nodes", "Pack", "requirements.txt"), "w").write("torch==2.0\n")
        calls = []
        old = A.pip_freeze, A.pip_install
        A.pip_freeze = lambda *a, **k: "numpy==2.0\ntorch==2.10.0+rocm7.2\ntorchvision==0.25.0+rocm7.2\n"
        A.pip_install = lambda py, args, *a, **k: (calls.append(args), (1, "ERROR: ResolutionImpossible: torch==2.0"))[1]
        try:
            A.node_requirements("py", A.Settings())
        finally:
            A.pip_freeze, A.pip_install = old
        args = calls[0]
        self.assertIn("-c", args)
        pins = open(args[args.index("-c") + 1]).read()
        self.assertIn("torch==2.10.0+rocm7.2", pins)
        self.assertNotIn("numpy", pins)

class InstallFailureTest(unittest.TestCase):
    """A failed install must say what to do; a failed direct command must not end with exit code 0."""

    def test_offline_failure_says_run_again_when_online(self):
        for msg in ("cannot reach GitHub to look for ComfyUI updates: fatal: unable to access 'https://github.com/x'",
                    "PyTorch could not be installed. ... [Errno 111] Connection refused')': /simple/torch/",
                    "Temporary failure in name resolution"):
            self.assertIn("when you are online", A.install_failure_advice(msg))
        self.assertIn("logs/install.log", A.install_failure_advice("PyTorch was installed but does not start: boom"))

    def test_disk_full_gets_its_own_advice(self):
        self.assertIn("disk is full", A.install_failure_advice("ERROR: [Errno 28] No space left on device"))

    def test_failed_direct_menu_choice_sets_exit_code(self):
        menu = A.MENU
        try:
            A.RT.noninteractive, A.RT.exit_code = True, 0
            A.MENU = [("x", lambda s, h: "failed")]
            A.menu_loop({}, {}, "1")
            self.assertEqual(A.RT.exit_code, 1)
            A.RT.exit_code = 0
            A.MENU = [("x", lambda s, h: None)]
            A.menu_loop({}, {}, "1")
            self.assertEqual(A.RT.exit_code, 0)
        finally:
            A.MENU, A.RT.noninteractive, A.RT.exit_code = menu, False, 0

    def test_cut_install_is_not_installed(self):

        old = A.PATHS.root
        with tempfile.TemporaryDirectory() as tmp:
            try:
                A.PATHS.reset(tmp)
                os.makedirs(A.PATHS.comfy)
                open(os.path.join(A.PATHS.comfy, "main.py"), "w").close()
                os.makedirs(os.path.join(A.PATHS.venv, "bin"))
                os.symlink(sys.executable, os.path.join(A.PATHS.venv, "bin", "python"))
                self.assertTrue(A.engine_installed())
                open(A.PATHS.install_mark, "w").close()          # the first install stopped halfway
                self.assertFalse(A.engine_installed())          # so the next start continues the install
            finally:
                A.PATHS.reset(old)

class LogGistTest(unittest.TestCase):
    def test_only_the_error_lines(self):
        tail = "\n".join(["WARNING: Retrying (Retry(total=4)) after connection broken"] * 6 +
                         ["ERROR: Could not find a version that satisfies the requirement torch (from versions: none)",
                          "ERROR: No matching distribution found for torch"])
        g = A.log_gist(tail)
        self.assertLessEqual(g.count("Retrying"), 1)                  # one line names the connection problem
        self.assertIn("No matching distribution found for torch", g)
        self.assertIn("logs/install.log", g)
        self.assertIn("when you are online", A.install_failure_advice(g))   # offline is still recognised

    def test_git_fatal_and_fallback(self):
        self.assertIn("fatal: unable to access", A.log_gist("Cloning into x...\nfatal: unable to access 'https://g/'"))
        self.assertIn("something odd", A.log_gist("WARNING: a\nsomething odd"))


class ReviewRound34Test(unittest.TestCase):
    """Final review fixes that need no real ComfyUI."""

    def setUp(self):
        self.saved = {k: getattr(A, k) for k in ("update_engine", "update_nodes", "update_misa", "pause", "save_state",
                                                 "load_state", "prepare_model", "compute_plan", "plan_summary",
                                                 "say_lossy_choices", "lora_mismatch", "generate_once", "ask",
                                                 "family_spec")}

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(A, k, v)
        A.RT.noninteractive = False

    def test_update_everything_still_updates_misa_when_comfyui_failed(self):
        calls = []
        A.update_engine = lambda *a, **k: calls.append("engine") or "rolled-back"
        A.update_nodes = lambda *a, **k: calls.append("nodes")
        A.update_misa = lambda *a, **k: calls.append("misa") or "updated"
        A.pause, A.save_state, A.load_state = (lambda *a: None), (lambda *a: None), (lambda: {})
        A.RT.noninteractive = False
        old_choose = A.choose
        A.choose = lambda *a, **k: 4                        # "Everything above"
        try:
            self.assertEqual(A.act_update({}, {}), "rolled-back")   # the failure is still reported
        finally:
            A.choose = old_choose
        self.assertEqual(calls, ["engine", "nodes", "misa"])

    def test_plus_gives_a_new_seed(self):
        seen = []
        A.prepare_model = lambda s, h: ({"name": "m"}, None)
        A.compute_plan = lambda *a: {"notes": []}
        A.plan_summary = lambda *a: []
        A.family_spec = lambda mi: {"label": "x"}
        A.say_lossy_choices = A.lora_mismatch = lambda *a: None
        A.load_state, A.save_state = (lambda: {}), (lambda *a: None)
        A.generate_once = lambda s, h, p, n, seed=None, **k: seen.append((p, seed)) or ["f.png"]
        feed = iter(["a cat --seed 5", "+", "+ --seed 9", ""])
        A.ask = lambda *a, **k: next(feed)
        A.act_generate({"negative": "", "open_images": False}, {})
        self.assertEqual(seen, [("a cat", 5), ("a cat", None), ("a cat", 9)])


class ImportSideEffectsTest(unittest.TestCase):
    """Another program (Misa-Mira) imports misa.py as a library: importing it, loading settings and scanning the
    hardware must write nothing outside config/."""
    def test_import_load_settings_scan_write_only_config(self):
        import shutil, subprocess
        tmp = tempfile.mkdtemp()
        shutil.copy(A.__file__, os.path.join(tmp, "misa.py"))
        before = {os.path.join(d, f) for d, _, fs in os.walk(tmp) for f in fs}
        code = ("import importlib.util, sys\n"
                "spec = importlib.util.spec_from_file_location('misa_lib', sys.argv[1])\n"
                "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
                "m.load_settings(); m.scan_hardware(quiet=True)\n")
        # -B: Python's own bytecode cache is not Misa's doing
        r = subprocess.run([sys.executable, "-I", "-B", "-c", code, os.path.join(tmp, "misa.py")], cwd=tmp,
                           capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)
        after = {os.path.join(d, f) for d, _, fs in os.walk(tmp) for f in fs}
        dirs = {d for d, _, _ in os.walk(tmp)} - {tmp}
        conf = os.path.join(tmp, "config")
        self.assertEqual([p for p in after - before if not p.startswith(conf + os.sep)], [])
        self.assertEqual([d for d in dirs if d != conf and not d.startswith(conf + os.sep)], [])
        self.assertEqual(r.stdout, "")
