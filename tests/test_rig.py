"""Rigging: the rig script's shape, the Godot bone map, fail-closed rig state, what is sent to Godot, the CLI.
The rig itself (joints, quads, skin) runs only in a real Blender: tests/real/run_rig.py."""
import ast, contextlib, io, json, os, shutil, subprocess, sys, tempfile, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _load as L
sys.path.insert(0, L.FAKE)
import glb_tools as G
A = L.load_misa()


class Script(unittest.TestCase):
    def test_the_script_compiles_and_makes_exactly_the_bones_godot_is_told_about(self):
        tree = ast.parse(A.RIG_SCRIPT)
        ns = {}
        i = next(k for k, n in enumerate(tree.body) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "BONES")
        exec(compile(ast.Module(tree.body[i:i + 2], []), "bones", "exec"), ns)
        names = [b[0] for b in ns["BONES"]]
        self.assertEqual(sorted(names), sorted(A.HUMANOID_BONES))
        self.assertEqual(len(names), 22)
        for name, parent, _end in ns["BONES"]:                 # every parent comes before its child
            self.assertTrue(parent is None or names.index(parent) < names.index(name), name)

    def test_the_import_file_maps_every_bone(self):
        t = A.godot_rig_import("res://assets/misa/knight_001_rigged.glb")
        self.assertIn('source_file="res://assets/misa/knight_001_rigged.glb"', t)
        for b in A.HUMANOID_BONES:
            self.assertIn(f'"bone_map/{b}":&"{b}"', t)
        self.assertEqual(t.count("{"), t.count("}"))


    def test_fingers_have_the_same_names_on_both_sides(self):
        tree = ast.parse(A.RIG_SCRIPT)
        ns = {}
        keep = [n for n in tree.body if getattr(n, "name", "") == "finger_bones" or
                isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("FINGERS", "FINGER_SHARES")]
        exec(compile(ast.Module(keep, []), "fingers", "exec"), ns)
        names = [s + f + b for s in ("Left", "Right") for f in ns["FINGERS"] for b in ns["finger_bones"](f)]
        self.assertEqual(sorted(names), sorted(A.FINGER_BONES))
        self.assertEqual(len(set(names)), 30)
        self.assertEqual(sorted(ns["FINGER_SHARES"]), sorted(ns["FINGERS"]))

    def test_only_fingers_that_are_there_are_mapped(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        p = os.path.join(tmp, "a.glb")
        G.make_glb(p, bones=list(A.HUMANOID_BONES) + ["LeftIndexDistal"])
        self.assertEqual(A.glb_bones(p), A.HUMANOID_BONES + ("LeftIndexDistal",))
        t = A.godot_rig_import("res://a.glb", A.glb_bones(p))
        self.assertIn('"bone_map/LeftIndexDistal":&"LeftIndexDistal"', t)
        self.assertNotIn("RightIndexDistal", t)
        with open(p, "wb") as f:
            f.write(b"not a model")
        self.assertEqual(A.glb_bones(p), A.HUMANOID_BONES)
        self.assertEqual(A.glb_bones(os.path.join(tmp, "none.glb")), A.HUMANOID_BONES)


class Rig(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        old = A.PATHS.root
        A.PATHS.reset(self.tmp)
        self.addCleanup(A.PATHS.reset, old)
        A.ensure_dirs()
        self.addCleanup(setattr, A.RT, "noninteractive", A.RT.noninteractive)
        A.RT.noninteractive = True
        self.s = A.Settings()
        self.s["blender"], self.s["godot"] = (os.path.join(L.FAKE, f"fake_{t}.py") for t in ("blender", "godot"))
        self.proj = os.path.join(self.tmp, "game")
        os.makedirs(self.proj)
        open(os.path.join(self.proj, "project.godot"), "w").close()
        self.s["godot_project"] = self.proj
        self.aid = "knight_001"
        self.adir = os.path.join(A.PATHS.assets, self.aid)
        for sub in ("raw", "work", "previews", "exports"):
            os.makedirs(os.path.join(self.adir, sub))
        G.make_glb(os.path.join(self.adir, "raw", "knight_001_raw.glb"), size=(0.5, 0.8, 0.3))
        A.save_json(os.path.join(self.adir, "spec.json"), {"id": self.aid, "kind": "character", "size_m": 1.8, "triangle_budget": 60000})
        self.quiet(A.finish_asset, self.s, {}, self.aid)
        self.assertEqual(A.qa_state(self.aid)[0], "ok")
        self.out = os.path.join(self.adir, "exports", "knight_001_rigged.glb")
        self.plain = os.path.join(self.adir, "exports", "knight_001.glb")

    def quiet(self, fn, *a, **k):
        self.text = io.StringIO()
        with contextlib.redirect_stdout(self.text), contextlib.redirect_stderr(self.text):
            return fn(*a, **k)

    def rig(self, **mode):
        os.environ["FAKE_BLENDER"] = json.dumps(mode)
        try:
            return self.quiet(A.rig_asset, self.s, {}, self.aid)
        finally:
            del os.environ["FAKE_BLENDER"]

    def test_a_good_rig_passes_and_goes_to_godot_with_its_bone_map(self):
        self.assertEqual(A.rig_state(self.aid)[0], "none")
        rig = self.rig()
        self.assertEqual((rig["verdict"], rig["fails"], rig["warnings"]), ("pass", [], []))
        self.assertEqual(A.rig_state(self.aid), ("ok", ""))
        dest = self.quiet(A.send_to_godot, self.s, self.aid)
        self.assertEqual(os.path.basename(dest), "knight_001_rigged.glb")
        with open(dest + ".import") as f:
            self.assertEqual(f.read(), A.godot_rig_import("res://assets/misa/knight_001_rigged.glb"))
        with open(dest + ".import", "w") as f:
            f.write("mine")
        os.remove(dest)
        self.quiet(A.send_to_godot, self.s, self.aid)
        with open(dest + ".import") as f:
            self.assertEqual(f.read(), "mine")                 # the person's import settings stay

    def test_finger_bones_reach_the_project(self):
        bones = list(A.HUMANOID_BONES) + [b for b in A.FINGER_BONES if b.startswith("Left")]
        self.assertEqual(self.rig(rig_bones=bones)["verdict"], "pass")
        self.assertIn("37 bones (fingers on one hand)", self.quiet(A.print_rig_summary, self.aid, {"verdict": "pass", "warnings": [], "fails": [],
                      "blender": {"skin": {"bones": 37}, "bones": bones}}) or self.text.getvalue())
        dest = self.quiet(A.send_to_godot, self.s, self.aid)
        with open(dest + ".import") as f:
            t = f.read()
        self.assertIn("bone_map/LeftThumbMetacarpal", t)
        self.assertNotIn("RightThumbMetacarpal", t)

    def test_a_failed_rig_leaves_the_model_alone(self):
        self.rig()
        before = A.file_sha256(self.plain)
        rig = self.rig(rig_error="joints: no chest found")
        self.assertEqual(rig["verdict"], "fail")
        self.assertIn("no chest", rig["fails"][0])
        self.assertFalse(os.path.exists(self.out))             # the rig from before does not stay behind as if it were new
        self.assertEqual((A.rig_state(self.aid)[0], A.qa_state(self.aid)[0]), ("fail", "ok"))
        self.assertEqual(A.file_sha256(self.plain), before)
        dest = self.quiet(A.send_to_godot, self.s, self.aid)
        self.assertEqual(os.path.basename(dest), "knight_001.glb")
        self.assertIn("without a skeleton", self.text.getvalue())
        self.assertFalse(os.path.exists(dest + ".import"))

    def test_missing_bones_and_notes(self):
        self.assertIn("bones missing in Godot: LeftHand", self.rig(rig_bones=["Hips", "Head"])["fails"][0])
        rig = self.rig(rig_warn="the legs are hidden")
        self.assertEqual((rig["verdict"], rig["warnings"]), ("pass with notes", ["the legs are hidden"]))

    def test_a_rig_holds_for_one_exact_model_and_file(self):
        self.rig()
        with open(self.out, "ab") as f:
            f.write(b"x")
        self.assertEqual(A.rig_state(self.aid)[0], "stale")
        self.rig()
        G.make_glb(self.plain, size=(0.5, 1.7, 0.3))
        self.assertEqual(A.rig_state(self.aid)[0], "stale")
        self.assertIsNone(self.quiet(A.rig_asset, self.s, {}, self.aid))   # the plain model needs its own check first
        self.quiet(A.recheck_asset, self.s, {}, self.aid)
        self.assertEqual(A.rig_state(self.aid)[0], "ok")
        os.remove(os.path.join(self.adir, "rig.json"))
        self.assertEqual(A.rig_state(self.aid)[0], "stale")

    def test_command_line(self):
        root = L.make_root(self.tmp + "-cli")
        self.addCleanup(shutil.rmtree, self.tmp + "-cli", True)
        shutil.copytree(self.adir, os.path.join(root, "assets", self.aid))
        os.makedirs(os.path.join(root, "config"), exist_ok=True)
        with open(os.path.join(root, "config", "settings.json"), "w") as f:
            json.dump({k: self.s[k] for k in ("blender", "godot", "godot_project")}, f)

        def misa(*args):
            r = subprocess.run([sys.executable, "-I", os.path.join(root, "misa.py"), *args], capture_output=True, text=True,
                               timeout=120, stdin=subprocess.DEVNULL, env=dict(os.environ, NO_COLOR="1", MISA_NO_DEBUG_LOG="1"))
            return r.returncode, r.stdout + r.stderr
        rc, out = misa("--rig", self.aid, "--send")
        self.assertEqual(rc, 0, out)
        self.assertIn("Rig PASS", out)
        self.assertTrue(os.path.isfile(os.path.join(self.proj, "assets", "misa", "knight_001_rigged.glb")))
        rc, out = misa("--rig", "nobody")
        self.assertEqual(rc, 1, out)
        self.assertNotIn("Traceback", out)


class QuadAttempts(unittest.TestCase):
    def test_points_that_are_not_numbers(self):
        """One attempt of the remesher with a broken point stopped all attempts (owner's sana_rill, 2026-12-25)."""
        try:
            import numpy as np
        except ImportError:
            self.skipTest("needs numpy")
        tree = ast.parse(A.RIG_SCRIPT)
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "mend_points")
        space = {"np": np}
        exec(compile(ast.Module([fn], []), "rig", "exec"), space)
        n = 12
        v = np.array([(x, y, 0) for y in range(n) for x in range(n)], dtype=float)
        f = np.array([(y * n + x, y * n + x + 1, y * n + x + n + 1, y * n + x + n) for y in range(n - 1) for x in range(n - 1)])
        broken = v.copy()
        broken[5 * n + 5] = np.nan
        got = space["mend_points"](broken, f)
        self.assertTrue(np.allclose(got, v))
        broken[:20] = np.nan                       # too many: this attempt does not count
        self.assertIsNone(space["mend_points"](broken, f))


if __name__ == "__main__":
    unittest.main()
