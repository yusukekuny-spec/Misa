"""Rigging: the rig script's shape, the Godot bone map, fail-closed rig state, what is sent to Godot, the CLI.
The rig itself (joints, quads, skin) runs only in a real Blender: tests/real/run_rig.py."""
import ast, contextlib, io, json, os, shutil, subprocess, sys, tempfile, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _load as L
sys.path.insert(0, L.FAKE)
import glb_tools as G
A = L.load_misa()


class Script(unittest.TestCase):
    def test_quad_budget_never_overrides_coverage(self):
        fn = next(n for n in ast.parse(A.RIG_SCRIPT).body if getattr(n, "name", "") == "quad_choice")
        scope = {}
        exec(compile(ast.Module([fn], []), "rig", "exec"), scope)
        a = dict(seed=4, misses=0, gap=0.7, triangles=61000)
        b = dict(seed=1, misses=0, gap=0.8, triangles=59000)
        choose = scope["quad_choice"]
        self.assertIs(choose([a, b], 60000), b)
        self.assertIs(choose([b, a], 63000), a)
        b["misses"] = 1
        self.assertIs(choose([b, a], 60000), a)

    def test_local_stretch_review(self):
        notes = A.motion_review({"walk": dict(worst=1.5, frame=8),
                                 "run": dict(worst=2.5, frame=10.0)})
        self.assertEqual(len(notes), 1)
        self.assertIn("run frame 10", notes[0])
        self.assertFalse(A.motion_review(None))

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
    def test_masked_resume_requires_evidence_and_can_revert(self):
        from unittest.mock import patch
        spec_file = os.path.join(self.adir, "spec.json")
        spec = A.load_json(spec_file, {})
        spec["engine"] = "pixal3d_mv"
        A.save_json(spec_file, spec)
        self.s["match_picture_3d"] = True
        ref = os.path.join(self.adir, "reference")
        os.makedirs(ref)
        profile = dict(schema=1, identity="knight", total_height_m=1.7, views={},
                       coordinates="normalized image xy, origin top left")
        for width, view in enumerate(("front", "left"), 80):
            path = os.path.join(ref, "used-" + view + "-hero.png")
            with open(path, "wb") as f:
                f.write(G.png_bytes(width, 80))
            profile["views"][view] = dict(pixels=[width, 80], sha256=A.file_sha256(path), landmarks={},
                                          masks={"Front hair": [[0,0],[1,0],[0,.5]]})
        file = os.path.join(self.tmp, "profile.json")
        A.save_json(file, profile)
        # The stand-in does not apply masks. Its otherwise valid GLB must not be accepted.
        self.assertFalse(self.quiet(A.resume_character, self.s, {}, self.aid, profile=file))
        self.assertEqual(A.load_json(spec_file, {}), spec)
        stage = A.blender_stage
        def applied(exe, job, *args, **kwargs):
            report, why = stage(exe, job, *args, **kwargs)
            if not kwargs.get("rigged"):
                self.assertEqual(set(job["head_masks"]), {"front", "left"})
                report["pictures"] = dict(result="matched", temple_repaired=2,
                                          views={k:dict(hair_samples=3) for k in job["head_masks"]})
            return report, why
        with patch.object(A, "blender_stage", side_effect=applied):
            self.assertTrue(self.quiet(A.resume_character, self.s, {}, self.aid, profile=file), self.text.getvalue())
            os.remove(file)
            self.assertTrue(self.quiet(A.resume_character, self.s, {}, self.aid))
        self.assertEqual(A.load_json(spec_file, {})["size_m"], 1.8)
        self.assertTrue(self.quiet(A.resume_character, self.s, {}, self.aid, profile="off"))
        self.assertNotIn("reference_profile", A.load_json(spec_file, {}))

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

    def test_resume_reuses_both_stages_and_checks_godot(self):
        self.rig()
        from unittest.mock import patch
        with patch.object(A, "run_blender", side_effect=AssertionError("cache miss")), \
             patch.object(A, "godot_check", wraps=A.godot_check) as checks:
            self.assertTrue(self.quiet(A.resume_character, self.s, {}, self.aid))
            self.assertEqual(checks.call_count, 2)
        self.assertTrue(os.path.isfile(os.path.join(self.adir, "previews", self.aid + "_rig_walk.png")))

    def test_resume_reference_and_source_invalidation(self):
        self.rig()
        from unittest.mock import patch
        self.s["match_picture_3d"] = True
        ref = os.path.join(self.adir, "reference")
        os.makedirs(ref)
        picture = os.path.join(ref, "used-front-a.png")
        for content in (b"first", b"second"):
            with open(picture, "wb") as f:
                f.write(content)
            with patch.object(A, "run_blender", wraps=A.run_blender) as calls:
                self.assertTrue(self.quiet(A.resume_character, self.s, {}, self.aid))
                self.assertEqual(calls.call_count, 1)  # stand-in emits identical GLB, rig still valid
        with patch.object(A, "RIG_SCRIPT", A.RIG_SCRIPT + "\n# worker changed"), \
             patch.object(A, "run_blender", wraps=A.run_blender) as calls:
            self.assertTrue(self.quiet(A.resume_character, self.s, {}, self.aid))
            self.assertEqual(calls.call_count, 1)
            self.assertTrue(calls.call_args.args[2].endswith("rig.log"))

    def test_resume_preserves_edits_on_failed_bake(self):
        self.rig()
        from unittest.mock import patch
        blend = os.path.join(self.adir, "work", self.aid + "_rigged.blend")
        with open(blend, "ab") as f:
            f.write(b"artist edit")
        before = [A.file_sha256(p) for p in (self.plain, self.out, blend)]
        with patch.dict(os.environ, FAKE_BLENDER='{"rig_error":"failed"}'):
            self.assertFalse(self.quiet(A.resume_character, self.s, {}, self.aid))
        self.assertEqual(before, [A.file_sha256(p) for p in (self.plain, self.out, blend)])
        self.assertEqual(A.rig_state(self.aid)[0], "ok")

    def test_resume_failed_import_restores_reports(self):
        self.rig()
        from unittest.mock import patch
        reports = [os.path.join(self.adir, n) for n in ("qa.json", "rig.json")]
        before = [A.file_sha256(p) for p in reports]
        with patch.dict(os.environ, FAKE_GODOT='{"import_exit":1}'):
            self.assertFalse(self.quiet(A.resume_character, self.s, {}, self.aid))
        self.assertEqual(before, [A.file_sha256(p) for p in reports])
        self.assertFalse(self.quiet(A.resume_character, self.s, {}, "../escape"))

    def test_resume_rejects_height_outside_tolerance(self):
        self.rig()
        spec = os.path.join(self.adir, "spec.json")
        before = A.file_sha256(spec)
        # Fake rig always exports 1.80 m, even when Blender clean-up uses another height.
        self.assertFalse(self.quiet(A.resume_character, self.s, {}, self.aid, "1.66"))
        self.assertEqual(A.file_sha256(spec), before)
        self.assertFalse(self.quiet(A.resume_character, self.s, {}, self.aid, "-1"))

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
        rc, out = misa("--resume", self.aid)
        self.assertEqual(rc, 0, out)
        self.assertIn("Reusing verified rig", out)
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

    def space(self, *names):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("needs numpy")
        tree = ast.parse(A.RIG_SCRIPT)
        space = {"np": np}
        exec(compile(ast.Module([n for n in tree.body if getattr(n, "name", "") in names], []), "rig", "exec"), space)
        return np, space

    def test_a_patch_is_joined_without_a_gap(self):
        """What the remesher lost comes from another mesh; the strip between the two leaves nothing open."""
        np, rig = self.space("half_edges", "open_edges", "rims", "zip_rims")

        def ring(n, r, z):
            t = np.arange(n) * 2 * np.pi / n
            return np.stack([r * np.cos(t), r * np.sin(t), np.full(n, z)], 1)
        # two short tubes over each other, with 16 and 23 points around; the strip must join them
        a, b = 16, 23
        v = np.concatenate([ring(a, 1, 0), ring(a, 1, 1), ring(b, 1, 1.4), ring(b, 1, 2.4)])
        low = np.array([(i, (i + 1) % a, a + (i + 1) % a, a + i) for i in range(a)])
        high = np.array([(2 * a + i, 2 * a + (i + 1) % b, 2 * a + b + (i + 1) % b, 2 * a + b + i) for i in range(b)])
        top = next(r for r in rig["rims"](low) if min(r) >= a)
        bottom = next(r for r in rig["rims"](high) if max(r) < 2 * a + b)
        strip = np.array(rig["zip_rims"](v, top, bottom[::-1]))
        whole = np.vstack([low, high, strip])
        self.assertEqual(len(rig["open_edges"](low)), 2 * a)
        self.assertEqual(len(rig["open_edges"](whole)), a + b)         # only the two far ends
        he = rig["half_edges"](whole)[0]
        self.assertEqual(len(np.unique(he, axis=0)), len(he))          # and every face looks the same way
        self.assertGreater((strip[:, 3] >= 0).sum(), a // 2)           # mostly quads

    def test_a_crossing_border_is_refused(self):
        np, rig = self.space("half_edges", "open_edges", "rims")
        self.assertIsNone(rig["rims"](np.array([(0, 1, 2, 3), (2, 4, 5, 6)])))

    def test_layers_do_not_share_a_place_in_the_texture(self):
        """A cape and the sleeve under it were unwrapped onto the same spot (owner's sana_rill, 2026-12-26)."""
        np, rig = self.space("part_overlaps")

        class Items(list):
            def foreach_get(self, _name, out):
                out[:] = self.uv

            def foreach_set(self, _name, new):
                self.uv = np.array(new)

        class Bag:
            def __init__(self, **k):
                self.__dict__.update(k)
        # a strip of 8 faces that is folded back in the middle: faces 4 to 7 lie on faces 3 to 0
        x = [0, 1, 2, 3, 4, 3, 2, 1, 0]
        faces = [(i, i + 1, i + 10, i + 9) for i in range(8)]
        uv = [((x[v % 9] + 1) / 20, (v // 9 + 1) / 20) for f in faces for v in f]
        layer = Items()
        layer.uv = np.array(uv, dtype=np.float32).ravel()
        me = Bag(loops=range(32), uv_layers=Bag(active=Bag(data=layer)),
                 polygons=[Bag(loop_indices=range(4 * i, 4 * i + 4), vertices=f) for i, f in enumerate(faces)])
        self.assertEqual(rig["part_overlaps"](me, grid=256), 1)
        got = layer.uv.reshape(8, 4, 2)
        self.assertTrue(np.allclose(got[:4], np.array(uv).reshape(8, 4, 2)[:4]))
        self.assertTrue((got[4:, :, 0] > 1).all())                     # moved away as one piece
        self.assertEqual(rig["part_overlaps"](me, grid=256), 0)


if __name__ == "__main__":
    unittest.main()
