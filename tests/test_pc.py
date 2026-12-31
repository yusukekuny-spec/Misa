"""The PC test kit (tests/pc/pc_test.py): a whole run as real processes against the fake ComfyUI, Blender and Godot."""
import glob, hashlib, json, os, shutil, stat, struct, subprocess, sys, tempfile, unittest, zipfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _load as L
from test_3d import FAKE_BLENDER, FAKE_GODOT, HAVE_PIL, free_port

PC = os.path.join(L.HERE, "pc")


class PcKit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.root = L.make_root(self.tmp)
        self.kit = os.path.join(self.tmp, "kit")
        shutil.copytree(PC, self.kit, ignore=shutil.ignore_patterns("run", "__pycache__"))
        shutil.copy2(os.path.join(L.HERE, "..", "misa.sh"), self.root)
        L.write_3d_set(os.path.join(self.root, "models"), pixal3d=True, multiview=True)
        full = {k: (("BF16", v[1]) if v[0].startswith("F") else v) for k, v in L.TRELLIS2.items()}
        L.write_st(os.path.join(self.root, "models", "diffusion_models", "trellis_2_bf16.safetensors"), full)
        L.write_st(os.path.join(self.root, "models", "upscale_models", "RealESRGAN_x4plus.safetensors"), {"x": ("F32", [1])})
        os.makedirs(os.path.join(self.root, "config"))
        self.conf = os.path.join(self.root, "config", "settings.json")
        with open(self.conf, "w") as f:
            json.dump({"port": free_port(), "open_images": False, "blender": FAKE_BLENDER, "godot": FAKE_GODOT, "auto_update": "off",
                       "misa_update": "off", "misa_origin": os.path.join(self.tmp, "no-such-repo")}, f)
        if HAVE_PIL:                       # the engine's Pillow, as in a real venv
            import PIL
            site = subprocess.run([os.path.join(self.root, "bin", "venv", "bin", "python3"), "-c",
                                   "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                                  capture_output=True, text=True, check=True).stdout.strip()
            with open(os.path.join(site, "pil.pth"), "w") as f:
                f.write(os.path.dirname(os.path.dirname(PIL.__file__)) + "\n")
        with open(L.TARGET, encoding="utf-8") as f:
            self.new = f.read()
        self.write_kit()

    def write_kit(self, tests_pass=True, published=True):
        """An older Misa on the PC, and a kit whose Misa is the one under test (with a stand-in test suite)."""
        old = self.new.replace(f'MISA_VERSION = "{self.version()}"', 'MISA_VERSION = "0.0.9"').encode()
        with open(os.path.join(self.root, "misa.py"), "wb") as f:
            f.write(old)
        with zipfile.ZipFile(os.path.join(self.kit, "misa-source.zip"), "w") as z:
            z.writestr("misa.py", self.new)
            z.writestr("docs/new.md", "new")
            for n in os.listdir(os.path.join(L.HERE, "..", "tools")):
                if n.endswith((".py", ".gd")):
                    z.write(os.path.join(L.HERE, "..", "tools", n), "tools/" + n)
            z.writestr("tests/run_tests.py", f"import sys; sys.exit({0 if tests_pass else 1})")
        sha = hashlib.sha1(b"blob %d\0" % len(old) + old).hexdigest()
        with open(os.path.join(self.kit, "kit.json"), "w") as f:
            json.dump({"misa": self.version(), "commit": "c", "ref": "main", "published": [sha] if published else []}, f)

    def version(self):
        return L.load_misa().MISA_VERSION

    def pc(self, *args, ok=(0,), timeout=600):
        env = dict(os.environ, HOME=self.tmp, MISA_NO_DEBUG_LOG="1")
        env.pop("MISA_PC_RUN", None)
        r = subprocess.run([sys.executable, os.path.join(self.kit, "pc_test.py")] + list(args), capture_output=True, text=True,
                           env=env, timeout=timeout, stdin=subprocess.DEVNULL)
        self.assertIn(r.returncode, ok, r.stdout + r.stderr)
        return r.stdout + r.stderr

    def steps(self):
        with open(os.path.join(self.kit, "run", "state.json")) as f:
            return json.load(f)["steps"]

    def test_whole_run(self):
        self.addCleanup(self.pc, "stop", ok=(0, 1))
        out = self.pc("check", "--misa", self.root)
        self.assertIn("0.0.9", out)
        self.assertIn("To download: 0.0 GB", out)
        with open(self.conf) as f:
            before = f.read()
        self.pc("start", "--misa", self.root)
        out = self.pc("wait", "--seconds", "500")
        st = self.steps()
        self.assertEqual(st["update"]["status"], "ok", st["update"])
        self.assertEqual(st["update"]["from_kit"], "installed (files)")
        self.assertTrue(glob.glob(os.path.join(self.root, "versions", "misa-0.0.9-*.py")))
        self.assertTrue(os.stat(os.path.join(self.root, "misa.py")).st_mode & stat.S_IXUSR)
        self.assertEqual(st["models"]["status"], "ok", st["models"])
        self.assertTrue(st["gpu_check"]["files"], st["gpu_check"])
        for sid, engine in (("sana", "pixal3d"), ("sana_1024", "pixal3d"), ("sana_1536", "pixal3d"), ("sana_trellis2", "trellis2")):
            self.assertEqual(st[sid]["qa"], "pass", st[sid])
            self.assertEqual(st[sid]["generate"]["engine"], engine)
        self.assertEqual(st["sana_1024"]["generate"]["res"], 1024)
        if HAVE_PIL:                       # without it Misa cannot look at the picture: no character, no views
            self.assertEqual(st["sana"]["status"], "ok", st["sana"])
            self.assertNotIn("not_seen_as_character", st["sana"])
            self.assertEqual((st["sana_views"]["generate"]["engine"], st["sana_views"]["rig"]), ("pixal3d_mv", st["sana"]["rig"]))
            self.assertIsNone(st["sana_1024"].get("rig"))
            self.assertEqual(st["marker_satchel"]["generate"]["engine"], "pixal3d_mv", st["marker_satchel"])
            self.assertIn("could not be measured", st["views_used"]["note"])          # the stand-in makes a crate from everything
            self.assertEqual(len(st["compare"]["runs"]), 9, st["compare"])
            self.assertEqual(st["compare"]["status"], "ok", st["compare"])
        self.assertTrue(st["host"]["kernel"])
        self.assertEqual(st["godot_speed"]["status"], "failed")          # a stand-in Godot draws nothing
        self.assertEqual(json.loads(before), {k: v for k, v in json.load(open(self.conf)).items() if k in json.loads(before)})
        self.assertIn("misa-pc-results-1of", out)
        zips = glob.glob(os.path.join(self.kit, "run", "misa-pc-results-*.zip"))
        names, text = [], ""
        for p in zips:
            with zipfile.ZipFile(p) as z:
                names += z.namelist()
                text += "".join(z.read(n).decode("utf-8", "replace") for n in z.namelist() if n.endswith((".json", ".log", ".md", ".txt")))
        for want in ("SUMMARY.md", "results.json", "assets/pc_sana_001/spec.json", "assets/pc_sana_001/exports/pc_sana_001.glb",
                     "assets/pc_sana_001/reference/sana.png", "logs/sana.log"):
            self.assertIn(want, names)
        self.assertNotIn(self.tmp, text)
        # a second start keeps what is done; a forced step runs again and its memory fix is recorded, not kept
        L.set_mode(self.root, oom_3d_upsample=True)
        self.pc("start", "--redo", "sana_1024")
        self.pc("wait", "--seconds", "300")
        st = self.steps()
        self.assertEqual(st["sana_1024"]["status"], "failed")
        self.assertTrue(st["sana_1024"]["adjusted_by_misa"], st["sana_1024"])
        self.assertEqual(json.loads(before), {k: v for k, v in json.load(open(self.conf)).items() if k in json.loads(before)})
        self.assertEqual(len(glob.glob(os.path.join(self.root, "assets", "pc_sana_0*"))), 1)

    def test_update_is_refused_like_misa_refuses_it(self):
        for kw, word in (({"published": False}, "changed by hand"), ({"tests_pass": False}, "own tests fail")):
            self.write_kit(**kw)
            self.pc("start", "--misa", self.root, "--redo", "update")
            self.pc("wait", "--seconds", "200")
            st = self.steps()
            self.assertEqual(st["update"]["status"], "failed")
            self.assertIn(word, st["update"]["from_kit"])
            self.assertEqual(st["sana"]["status"], "skipped")
            with open(os.path.join(self.root, "misa.py"), encoding="utf-8") as f:
                self.assertIn('MISA_VERSION = "0.0.9"', f.read())

    def test_satchel_and_its_side_are_measured(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("pc_test_module", os.path.join(PC, "pc_test.py"))
        T = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(T)
        def glb(points):
            data = b"".join(struct.pack("<3f", *p) for p in points)
            doc = json.dumps({"asset": {"version": "2.0"}, "buffers": [{"byteLength": len(data)}], "bufferViews": [{"buffer": 0, "byteLength": len(data)}],
                              "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(points), "type": "VEC3"}],
                              "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}]}).encode()
            doc += b" " * (-len(doc) % 4)
            path = os.path.join(self.tmp, "m.glb")
            with open(path, "wb") as f:
                f.write(struct.pack("<4sIII4s", b"glTF", 2, 28 + len(doc) + len(data), len(doc), b"JSON") + doc + struct.pack("<I4s", len(data), b"BIN\0") + data)
            return path
        body = [(x, y / 20 * 1.8, z) for x in (-.1, .1) for y in range(21) for z in (-.1, .1)]
        self.assertEqual(T.behind(glb(body)), {"stands_out": 0, "side": None})
        for x, side in ((.08, "left"), (-.08, "right")):
            got = T.behind(glb(body + [(x, 1.25, -.28)]))
            self.assertEqual((got["stands_out"], got["side"]), (.1, side))


if __name__ == "__main__":
    unittest.main()
