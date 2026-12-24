"""Misa run by another program (docs/ADDON.md): --jsonl events and the result line, exit codes, --cancel. Real Misa
processes, started through misa.sh, against the fake ComfyUI, Blender and Godot."""
import json, os, shutil, signal, socket, subprocess, sys, tempfile, time, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _load as L
sys.path.insert(0, L.FAKE)
import glb_tools as G

SH = os.path.join(L.HERE, "..", "misa.sh")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def alive(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


@unittest.skipUnless(sys.platform.startswith("linux") and os.path.isfile(SH), "Linux, with misa.sh next to the tests")
class AddOn(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.root = L.make_root(self.tmp)
        shutil.copy2(SH, os.path.join(self.root, "misa.sh"))
        L.write_3d_set(os.path.join(self.root, "models"))
        self.proj = os.path.join(self.tmp, "game")
        os.makedirs(self.proj)
        open(os.path.join(self.proj, "project.godot"), "w").close()
        os.makedirs(os.path.join(self.root, "config"))
        with open(self.conf("settings.json"), "w") as f:
            json.dump({"port": free_port(), "open_images": False, "blender": os.path.join(L.FAKE, "fake_blender.py"),
                       "godot": os.path.join(L.FAKE, "fake_godot.py"), "auto_update": "off", "misa_update": "off"}, f)
        self.pic = os.path.join(self.tmp, "Wooden Crate.png")
        with open(self.pic, "wb") as f:
            f.write(G.png_bytes(16, 16))
        self.procs = []

    def tearDown(self):
        pids = [p.pid for p in self.procs if p.poll() is None] + [self.server_pid()]
        for pid in filter(None, pids):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        for p in self.procs:
            p.wait()
            for s in (p.stdout, p.stderr, p.stdin):
                if s:
                    s.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def conf(self, name):
        return os.path.join(self.root, "config", name)

    def server_pid(self):
        try:
            with open(self.conf("state.json")) as f:
                return json.load(f).get("server", {}).get("pid")
        except (OSError, ValueError):
            return None

    def start(self, *args, env=None, **kw):
        e = dict(os.environ, MISA_NO_DEBUG_LOG="1", NO_COLOR="1", **(env or {}))
        p = subprocess.Popen([os.path.join(self.root, "misa.sh")] + list(args), stdin=kw.pop("stdin", subprocess.DEVNULL),
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=e, cwd=self.tmp)
        self.procs.append(p)
        return p

    def run_misa(self, *args, env=None):
        """(exit code, events, stderr); every line on standard output must be one JSON object."""
        p = self.start(*args, "--jsonl", env=env)
        out, errs = p.communicate(timeout=120)
        ev = [json.loads(ln) for ln in out.splitlines()]
        self.assertEqual(ev[0]["event"], "start", out)
        self.assertEqual([e["event"] for e in ev].count("result"), 1, out)
        self.assertEqual((ev[-1]["event"], ev[-1]["exit_code"]), ("result", p.returncode), out + errs)
        self.assertEqual([e["seq"] for e in ev], list(range(1, len(ev) + 1)))
        return p.returncode, ev, errs

    def until(self, p, stage, **want):
        """Read events until this stage; returns the start event."""
        first = None
        for line in p.stdout:
            e = json.loads(line)
            first = first or e
            if e.get("stage") == stage and all(e.get(k) == v for k, v in want.items()):
                return first
        self.fail(f"no {stage}: " + p.stderr.read())

    def wait_for(self, what, seconds=20):
        end = time.time() + seconds
        while not what():
            self.assertLess(time.time(), end, "waited too long")
            time.sleep(0.05)

    def assets(self):
        d = os.path.join(self.root, "assets")
        return sorted(os.listdir(d)) if os.path.isdir(d) else []

    # ---- what a caller gets
    def test_picture_to_project(self):
        rc, ev, errs = self.run_misa("--make3d", self.pic, "--send", "--godot-project", self.proj)
        self.assertEqual(rc, 0, errs)
        self.assertEqual((ev[0]["api"], ev[0]["pid"]), (1, self.procs[-1].pid))      # misa.sh made way for Misa
        r = ev[-1]
        self.assertEqual((r["ok"], r["status"], r["error"], r["asset"]), (True, "done", None, "wooden_crate_001"))
        self.assertTrue(os.path.isabs(r["glb"]) and os.path.isfile(r["glb"]))
        self.assertEqual(r["qa"], {"verdict": "pass", "fails": [], "warnings": []})
        self.assertEqual(len(r["previews"]), 4)
        self.assertEqual(r["godot"], {"file": os.path.join(self.proj, "assets", "misa", "wooden_crate_001.glb"),
                                      "res_path": "res://assets/misa/wooden_crate_001.glb"})
        self.assertTrue(os.path.isfile(r["godot"]["file"]))
        stages = list(dict.fromkeys(e["stage"] for e in ev if e["event"] == "progress"))
        self.assertEqual(stages, ["prepare", "start_engine", "generate", "clean_up", "godot_check", "send", "finish"])
        self.assertIsNone(self.server_pid())                                         # the card is free by now
        self.assertIn("QA PASS", errs)
        with open(self.conf("settings.json")) as f:
            self.assertFalse(json.load(f).get("godot_project"))                      # the owner's own choice stays

    def test_a_long_step_keeps_reporting(self):
        L.set_mode(self.root, slow=3)                                                # 12 s without any other news
        rc, ev, errs = self.run_misa("--make3d", self.pic, "--no-texture")
        self.assertEqual(rc, 0, errs)
        t = [e["elapsed_s"] for e in ev]
        self.assertLess(max(b - a for a, b in zip(t, t[1:])), 7)
        self.assertTrue([e for e in ev if e.get("stage") == "generate" and e.get("steps") == 4 and e["step"] >= 1], ev)

    def test_failed_check_is_not_a_crash(self):
        L.set_mode(self.root, glb_cut=True)
        rc, ev, _ = self.run_misa("--make3d", self.pic, "--send", "--godot-project", self.proj)
        r = ev[-1]
        self.assertEqual((rc, r["status"], r["error"]["code"], r["godot"]), (4, "quality_failed", "quality_failed", None))
        self.assertIn("broken", r["error"]["message"])
        p = os.path.join(self.root, "misa.py")                                       # and now a bug
        with open(p) as f:
            text = f.read()
        with open(p, "w") as f:
            f.write(text.replace("def cli_3d(settings, hw, cli):", "def cli_3d(settings, hw, cli):\n    1 / 0", 1))
        rc, ev, errs = self.run_misa("--make3d", self.pic)
        self.assertEqual((rc, ev[-1]["status"], ev[-1]["error"]["code"]), (70, "crashed", "crash"))
        self.assertIn("ZeroDivisionError", ev[-1]["error"]["message"])
        self.assertIn("Traceback", errs)

    def test_errors_say_what_to_do(self):
        rc, ev, _ = self.run_misa("--make3d", os.path.join(self.tmp, "none.png"))
        self.assertEqual((rc, ev[-1]["error"]["code"], self.assets()), (1, "bad_picture", []))
        for args, word in ((["--make3d", self.pic, "--res", "7"], "--res"), (["--nonsense"], "--nonsense"),
                           (["--status"], "--jsonl"), ([], "--jsonl")):
            rc, ev, _ = self.run_misa(*args)
            self.assertEqual((rc, ev[-1]["status"], ev[-1]["error"]["code"]), (2, "usage", "usage"), args)
            self.assertIn(word, ev[-1]["error"]["message"])
        rc, ev, _ = self.run_misa("--make3d", self.pic, "--godot-project", self.tmp)
        self.assertEqual((rc, ev[-1]["error"]["code"]), (2, "no_project"))
        L.set_mode(self.root, oom_3d_texture_over=1)
        rc, ev, _ = self.run_misa("--make3d", self.pic)
        self.assertEqual((rc, ev[-1]["status"], ev[-1]["error"]["code"]), (1, "failed", "memory"))
        self.assertIn("close other programs that use the graphics card", ev[-1]["error"]["help"])
        os.remove(os.path.join(self.root, "models", "vae", "trellis_2_texture_vae_bf16.safetensors"))
        rc, ev, _ = self.run_misa("--make3d", self.pic)
        self.assertEqual((rc, ev[-1]["error"]["code"]), (1, "models_missing"))
        self.assertIn("TRELLIS.2 texture VAE", ev[-1]["error"]["help"])

    # ---- cancelling
    def ends_cancelled(self, p):
        ev = [json.loads(ln) for ln in p.stdout]
        self.assertEqual(p.wait(60), 143)
        self.assertEqual((ev[-1]["event"], ev[-1]["status"], ev[-1]["error"]["code"]), ("result", "cancelled", "cancelled"))
        self.assertIsNone(self.server_pid())
        return ev[-1]

    def test_cancel_while_the_model_is_made(self):
        L.set_mode(self.root, slow=30)
        p = self.start("--make3d", self.pic, "--jsonl")
        pid = self.until(p, "generate")["pid"]
        server = self.server_pid()
        self.assertTrue(alive(server))
        rc, ev, _ = self.run_misa("--make3d", self.pic)                              # one job at a time
        self.assertEqual((rc, ev[-1]["status"], ev[-1]["error"]["code"]), (3, "busy", "busy"))
        rc, _, _ = self.run_misa("--cancel", str(pid + 1))                           # some other job's number
        self.assertEqual((rc, p.poll()), (0, None))
        rc, ev, errs = self.run_misa("--cancel", str(pid))
        self.assertEqual(rc, 0, errs)
        self.assertFalse(alive(server))                                              # gone when --cancel returns
        r = self.ends_cancelled(p)
        self.assertEqual((r["asset"], self.assets()), (None, []))                    # no half asset is left
        rc, _, _ = self.run_misa("--cancel")                                         # nothing runs: fine too
        self.assertEqual(rc, 0)

    def test_cancel_while_blender_works(self):
        p = self.start("--make3d", self.pic, "--jsonl", env={"FAKE_BLENDER": '{"hang": 60}'})
        self.until(p, "clean_up")
        note = os.path.join(self.root, "assets", "wooden_crate_001", "work", "helper.pid")
        self.wait_for(lambda: os.path.isfile(note) and os.path.getsize(note))
        with open(note) as f:
            helper = int(f.read())
        self.assertTrue(alive(helper))
        p.send_signal(signal.SIGTERM)
        r = self.ends_cancelled(p)
        self.wait_for(lambda: not alive(helper))                                     # and what Blender had started
        self.assertEqual((r["asset"], r["glb"]), ("wooden_crate_001", None))
        self.assertIn("--recheck wooden_crate_001", r["error"]["help"])
        rc, ev, errs = self.run_misa("--recheck", "wooden_crate_001")                # the made model is not lost
        self.assertEqual((rc, ev[-1]["qa"]["verdict"]), (0, "pass"), errs)

    def test_the_other_program_disappears(self):
        L.set_mode(self.root, slow=30)
        p = self.start("--make3d", self.pic, "--jsonl")
        self.until(p, "generate")
        server = self.server_pid()
        p.stdout.close()
        p.stderr.close()
        self.assertEqual(p.wait(30), 143)
        self.assertFalse(alive(server))
        self.assertEqual(self.assets(), [])

    def test_cancel_clears_up_after_a_hard_kill(self):
        p = self.start("--make3d", self.pic, "--jsonl", env={"FAKE_BLENDER": '{"hang": 60}'})
        self.until(p, "clean_up")
        note = os.path.join(self.root, "assets", "wooden_crate_001", "work", "helper.pid")
        self.wait_for(lambda: os.path.isfile(note) and os.path.getsize(note))
        with open(note) as f:
            helper = int(f.read())
        server = self.server_pid()
        p.kill()
        p.wait()
        self.assertTrue(alive(server) and alive(helper))
        rc, _, errs = self.run_misa("--cancel")
        self.assertEqual(rc, 0, errs)
        self.assertFalse(alive(server))
        self.wait_for(lambda: not alive(helper))

    def test_a_hard_kill_leaves_no_half_asset(self):
        L.set_mode(self.root, slow=30)
        p = self.start("--make3d", self.pic, "--jsonl")
        self.until(p, "generate")
        p.kill()
        p.wait()
        self.assertEqual(self.assets(), ["wooden_crate_001"])
        rc, _, errs = self.run_misa("--cancel")
        self.assertEqual((rc, self.assets(), self.server_pid()), (0, [], None), errs)

    def test_cancel_leaves_an_open_menu_alone(self):
        with open(self.conf("state.json"), "w") as f:
            json.dump({"first_run_done": True}, f)
        p = self.start(stdin=subprocess.PIPE)
        self.wait_for(lambda: os.path.isfile(self.conf("misa.lock")) and os.path.getsize(self.conf("misa.lock")))
        rc, ev, _ = self.run_misa("--cancel")
        self.assertEqual((rc, ev[-1]["error"]["code"], p.poll()), (3, "busy", None))

    def test_ctrl_c_is_not_success(self):
        L.set_mode(self.root, slow=30)
        p = subprocess.Popen([sys.executable, "-I", "-u", os.path.join(self.root, "misa.py"), "--make3d", self.pic],
                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL),   # a shell's & ignores it
                             env=dict(os.environ, MISA_NO_DEBUG_LOG="1", NO_COLOR="1"))
        self.procs.append(p)
        for line in p.stdout:
            if "Making the 3D model" in line:
                break
        p.send_signal(signal.SIGINT)
        self.assertEqual(p.wait(30), 130)
        self.assertIsNone(self.server_pid())


if __name__ == "__main__":
    unittest.main()
