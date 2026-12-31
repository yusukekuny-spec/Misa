"""Misa 0.1.1: the fixes from the independent review (2026-12-19). QA fails closed (see test_3d), Godot's exit codes,
GLB references, a chosen engine is strict, the GPU check names the engine in use, view zips are bounded, an update
needs its tests, and the 3D model files come from pinned Hugging Face commits."""
import contextlib, hashlib, io, json, os, struct, sys, tempfile, unittest, zipfile
from unittest import mock
import _load as L
sys.path.insert(0, L.FAKE)
import glb_tools as G

A = L.load_misa()
FAKE_GODOT = os.path.join(L.FAKE, "fake_godot.py")


def repack(path, change):
    """Rewrite a GLB's JSON with change(json) and keep its binary block."""
    with open(path, "rb") as f:
        data = f.read()
    jlen = struct.unpack_from("<I", data, 12)[0]
    gl = json.loads(data[20:20 + jlen])
    rest = data[20 + jlen:]
    change(gl)
    js = json.dumps(gl).encode()
    js += b" " * (-len(js) % 4)
    body = struct.pack("<I4s", len(js), b"JSON") + js + rest
    with open(path, "wb") as f:
        f.write(b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        A.PATHS.reset(self.tmp)
        A.ensure_dirs()
        A.RT.noninteractive = True
        A.RT.overrides = {}
        self.env = os.environ.get("FAKE_GODOT")

    def tearDown(self):
        A.RT.overrides = {}
        if self.env is None:
            os.environ.pop("FAKE_GODOT", None)
        else:
            os.environ["FAKE_GODOT"] = self.env


class GlbReferences(Base):
    def glb(self, change):
        p = os.path.join(self.tmp, "a.glb")
        G.make_glb(p)
        repack(p, change)
        return A.glb_info(p)

    def test_good_file_still_passes(self):
        self.assertTrue(self.glb(lambda gl: None)["ok"])

    def test_dangling_references_fail(self):
        cases = [
            (lambda gl: gl["materials"][0]["pbrMetallicRoughness"].__setitem__("baseColorTexture", {"index": 9}),
             "texture that does not exist"),
            (lambda gl: gl["textures"][0].__setitem__("source", 5), "image that does not exist"),
            (lambda gl: gl["nodes"][0].__setitem__("children", [7]), "child that does not exist"),
            (lambda gl: gl["nodes"][0].__setitem__("children", [-1]), "child that does not exist"),
            (lambda gl: gl["nodes"][0].__setitem__("mesh", 3), "mesh that does not exist"),
            (lambda gl: gl["meshes"][0]["primitives"][0].__setitem__("material", 4), "material that does not exist"),
            (lambda gl: gl.__setitem__("scene", 2), "default scene"),
        ]
        for change, words in cases:
            i = self.glb(change)
            self.assertFalse(i["ok"], words)
            self.assertIn(words, " ".join(i["problems"]))

    def test_odd_structures_never_crash(self):
        for change in (lambda gl: gl.__setitem__("nodes", [5]),
                       lambda gl: gl.__setitem__("accessors", "x"),
                       lambda gl: gl["meshes"][0].__setitem__("primitives", [None]),
                       lambda gl: gl["nodes"][0].__setitem__("children", "ab"),
                       lambda gl: gl.__setitem__("scenes", [{"nodes": [True]}])):
            i = self.glb(change)                       # a problem, never an exception
            self.assertFalse(i["ok"])


@unittest.skipIf(os.name != "posix", "fake Godot is a script")
class GodotExitCodes(Base):
    def run_check(self, mode):
        os.environ["FAKE_GODOT"] = json.dumps(mode)
        p = os.path.join(self.tmp, "a.glb")
        G.make_glb(p)
        exe = os.path.join(self.tmp, "godot")
        with open(exe, "w") as f:
            f.write(f"#!/bin/sh\nexec {sys.executable} {FAKE_GODOT} \"$@\"\n")
        os.chmod(exe, 0o755)
        return A.godot_check(exe, p)

    def test_clean_run_passes(self):
        g = self.run_check({})
        self.assertTrue(g["ok"], g)
        self.assertEqual(g["exit_codes"], {"import": 0, "check": 0})

    def test_a_crash_without_error_lines_fails(self):
        for mode, step in (({"import_exit": 134}, "import"), ({"check_exit": 139}, "check")):
            g = self.run_check(mode)
            self.assertFalse(g["ok"], mode)
            self.assertIn(f"Godot's {step} step ended with exit code", " ".join(g["errors"]))


class StrictEngine(Base):
    def test_engine_from_the_command_line_wins(self):
        s = A.Settings()
        s["engine_3d"] = "trellis2"                   # e.g. remembered after a Pixal3D INT8 failure
        A.RT.overrides = {"engine_3d": "pixal3d"}
        self.assertEqual(A.engine_3d(s, {}), "pixal3d")    # the whole flow: test_3d.test_a_chosen_engine_is_strict


class UnknownFreeMemory(Base):
    def test_unknown_is_not_plenty(self):
        s = A.Settings()
        p3 = A.compute_plan3d(s, {}, {"free_mb": 0})
        self.assertEqual((p3["res"], p3["texture_size"]), (1024, 1024))
        self.assertTrue(any("unknown" in n for n in p3["notes"]))
        p3 = A.compute_plan3d(s, {}, {"free_mb": 23000})
        self.assertEqual((p3["res"], p3["texture_size"]), (1536, 2048))


class GpuCheckNamesTheEngine(Base):
    def test_pixal3d_only_install_skips_with_pixal3d_words(self):
        L.write_3d_set(A.PATHS.models, pixal3d=True)
        # remove the TRELLIS.2 diffusion file: only Pixal3D is there
        for root, _, files in os.walk(A.PATHS.models):
            for f in files:
                if f.startswith("trellis_2") and "vae" not in f and "vae" not in root:
                    os.remove(os.path.join(root, f))
        s = A.Settings()
        models, missing = A.models_3d(s)
        self.assertNotIn("trellis2", models)
        self.assertEqual(A.engine_3d(s, models), "pixal3d")
        rows = []
        old = A.comfy_version_tuple
        A.comfy_version_tuple = lambda: (0, 49, 3)
        try:
            A.gpu_check_3d(s, {}, lambda kind, text: rows.append(text), cpu=True)
        finally:
            A.comfy_version_tuple = old
        self.assertTrue(rows and "Pixal3D" in rows[0], rows)


class ViewZips(Base):
    def zip_of(self, names, **kw):
        z = os.path.join(self.tmp, "v.zip")
        with zipfile.ZipFile(z, "w") as zf:
            for n in names:
                zf.writestr(n, G.png_bytes(8, 8))
        return z

    def test_two_sets_are_refused_not_guessed(self):
        z = self.zip_of(["troll_front.png", "troll_back.png", "orc_front.png"])
        with self.assertRaises(ValueError) as cm:
            A.view_set(z)
        self.assertIn("2 sets of views", str(cm.exception))
        d = os.path.join(self.tmp, "both")
        os.makedirs(d)
        for n in ("troll_front.png", "orc_front.png"):
            with open(os.path.join(d, n), "wb") as f:
                f.write(G.png_bytes(8, 8))
        with self.assertRaises(ValueError):
            A.view_set(d)
        self.assertEqual(A.view_set(os.path.join(d, "orc_front.png"))[0], "orc")    # the _front file picks one

    def test_limits_links_and_duplicates(self):
        old = A.VIEWS_ZIP_MAX_FILE
        A.VIEWS_ZIP_MAX_FILE = 1000
        try:
            z = os.path.join(self.tmp, "big.zip")
            with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("a_front.png", b"\0" * 5000)                    # small in the zip, big unpacked
            with self.assertRaises(ValueError) as cm:
                A.view_set(z)
            self.assertIn("larger than", str(cm.exception))
            self.assertFalse(any(n.startswith("misa-views-") for n in os.listdir(A.PATHS.inputs)))   # cleaned up
        finally:
            A.VIEWS_ZIP_MAX_FILE = old
        z = os.path.join(self.tmp, "link.zip")
        with zipfile.ZipFile(z, "w") as zf:
            zi = zipfile.ZipInfo("a_front.png")
            zi.external_attr = (0o120777 << 16)
            zf.writestr(zi, "/etc/passwd")
        with self.assertRaises(ValueError) as cm:
            A.view_set(z)
        self.assertIn("link", str(cm.exception))
        z = self.zip_of(["x/a_front.png", "y/a_front.png"])
        with self.assertRaises(ValueError) as cm:
            A.view_set(z)
        self.assertIn("two pictures are named", str(cm.exception))
        old = A.VIEWS_ZIP_MAX_ENTRIES
        A.VIEWS_ZIP_MAX_ENTRIES = 3
        try:
            with self.assertRaises(ValueError):
                A.view_set(self.zip_of([f"n{i}.txt" for i in range(5)] + ["a_front.png"]))
        finally:
            A.VIEWS_ZIP_MAX_ENTRIES = old


class UpdateNeedsTests(Base):
    def test_no_test_suite_is_not_a_pass(self):
        good, why = A.gate_candidate(A.__file__, None)
        self.assertFalse(good)
        self.assertIn("no test suite", why)
        good, why = A.gate_candidate(A.__file__, os.path.join(self.tmp, "nothing"))
        self.assertFalse(good)


class PinnedModels(Base):
    def test_3d_files_come_from_a_pinned_commit_with_a_fixed_checksum(self):
        calls = []
        saved = {k: getattr(A, k) for k in ("download", "hf_file_info", "hf_revision")}
        A.download = lambda url, dest, digest, **k: calls.append((url, digest))
        A.hf_file_info = lambda *a: self.fail("pinned files need no file list")
        A.hf_revision = lambda *a: self.fail("pinned files need no revision lookup")
        try:
            A.download_model_file("Comfy-Org/Pixal3D", "diffusion_models/pixal3d_int8_convrot.safetensors",
                                  "diffusion_models", quiet=True)
            url, digest = calls[-1]
            self.assertIn("/resolve/18e1dedea2294d98e81a74897e6e760fb268ac07/", url)
            self.assertEqual(digest, "sha256:4621eac3b715484f79303c7152af641fe0b2b14f4d0e3d394fd6922d00f955ec")
            A.hf_revision = lambda repo: "a" * 40
            A.hf_file_info = lambda repo, path, rev: (10, "b" * 64) if rev == "a" * 40 else self.fail(rev)
            A.download_model_file("Comfy-Org/z_image_turbo", "split_files/vae/ae.safetensors", "vae", quiet=True)
            self.assertIn("/resolve/" + "a" * 40 + "/", calls[-1][0])     # list and download at the same commit
        finally:
            for k, v in saved.items():
                setattr(A, k, v)

    def test_every_folder_a_model_goes_into_is_known_and_created(self):
        for st in A.STARTER:
            for _, path, folder in st["files"]:
                self.assertIn(folder, A.MODEL_DIRS, (st["id"], path))
        for role, folders, _, _ in A.ROLES_3D + A.ROLES_PIXAL3D:
            for folder in folders:
                self.assertIn(folder, A.MODEL_DIRS, role)
                self.assertTrue(os.path.isdir(os.path.join(A.PATHS.models, folder)), folder)

    def test_download_creates_a_missing_folder_and_a_second_run_fetches_only_what_is_missing(self):
        data = {"a.safetensors": b"first file", "b.safetensors": b"second file"}
        asked, broken = [], {"b.safetensors"}

        def fake_open(url, timeout, local=False, headers=None):
            name = url.rsplit("/", 1)[-1]
            asked.append(name)
            if name in broken:
                raise OSError(2, "No such file or directory")
            r = io.BytesIO(data[name])
            r.headers, r.status = {"Content-Length": str(len(data[name]))}, 200
            return r

        pick = {"files": [("x/y", "f/a.safetensors", "folder_one"), ("x/y", "f/b.safetensors", "folder_two")]}
        pins = {("x/y", "f/" + n): ("a" * 40, hashlib.sha256(d).hexdigest(), len(d)) for n, d in data.items()}
        with mock.patch.object(A, "http_open", fake_open), mock.patch.dict(A.HF_PINNED, pins), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertIsNone(A.download_starter(pick))
            broken.clear()
            got = A.download_starter(pick)
        self.assertEqual(asked, ["a.safetensors", "b.safetensors", "b.safetensors"])     # a is not fetched again
        for p, want in zip(got, data.values()):
            with open(p, "rb") as f:
                self.assertEqual(f.read(), want)

    def test_every_3d_starter_file_is_pinned(self):
        for st in A.STARTER:
            if st["id"] in ("trellis2", "trellis2_bf16", "pixal3d", "pixal3d_mv"):
                for repo, path, _ in st["files"]:
                    self.assertIn((repo, path), A.HF_PINNED, (st["id"], path))


class ModelCheck(Base):
    """Menu 5 -> Check every model file: names what is missing or unfinished in each 3D set."""
    def check(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            A.check_models(A.Settings(), {})
        return out.getvalue()

    def part(self, *rel):
        p = os.path.join(A.PATHS.models, *rel) + ".part"
        with open(p, "wb") as f:
            f.truncate(2 * 2**30)                             # sparse: no real space used

    def test_roles_match_the_starter_files(self):
        roles = {r for r, _, _, _ in A.ROLES_3D + A.ROLES_PIXAL3D}
        L.write_3d_set(A.PATHS.models, pixal3d=True, multiview=True)
        found = A.scan_3d()
        for sid, _, rs, _ in A.SETS_3D:
            files = next(s for s in A.STARTER if s["id"] == sid)["files"]
            self.assertEqual(len(files), len(rs))
            for (_, path, _), role in zip(files, rs):
                self.assertIn(role, roles)
                self.assertEqual([m["name"] for m in found[role]], [os.path.basename(path)])

    def test_an_interrupted_multiview_download_is_named(self):
        L.write_3d_set(A.PATHS.models)
        self.part("diffusion_models", "pixal3d_multiview_int8_convrot.safetensors")
        self.part("checkpoints", "sd_xl_base_1.0.safetensors")
        out = self.check()
        self.assertIn("TRELLIS.2 3D set: complete (5 files)", out)
        self.assertIn("unfinished: diffusion_models/pixal3d_multiview_int8_convrot.safetensors (2.0 GiB of 5.2 GiB)", out)
        self.assertIn("Pixal3D 3D set: not installed", out)
        self.assertIn("unfinished download: checkpoints/sd_xl_base_1.0.safetensors.part (2.0 GiB so far)", out)
        self.assertEqual(out.count("pixal3d_multiview_int8"), 1)

    def test_missing_damaged_and_complete(self):
        self.assertIn("missing: vae/trellis_2_shape_vae_bf16.safetensors (1.0 GiB)", self.check())      # nothing yet
        L.write_3d_set(A.PATHS.models, pixal3d=True, multiview=True)
        out = self.check()
        for label in ("TRELLIS.2 3D set", "Pixal3D multi-view", "Pixal3D 3D set"):
            self.assertIn(label + ": complete", out)
        self.assertNotIn("missing", out)
        with open(os.path.join(A.PATHS.models, "geometry_estimation", "moge_2_vitl_normal_fp16.safetensors"), "wb") as f:
            f.write(b"x")
        self.assertIn("damaged: geometry_estimation/moge_2_vitl_normal_fp16.safetensors", self.check())

    def test_models_menu_with_pixal3d_but_no_trellis2_diffusion_model(self):
        L.write_3d_set(A.PATHS.models, pixal3d=True)
        os.remove(os.path.join(A.PATHS.models, "diffusion_models", "trellis_2_int8_convrot.safetensors"))
        out = io.StringIO()
        with mock.patch.object(A, "choose", lambda *a: None), contextlib.redirect_stdout(out):
            A.act_models(A.Settings(), {"gpus": []})
        self.assertIn("Pixal3D ready (pixal3d_int8_convrot.safetensors)", out.getvalue())


class MenuTakesAFolder(Base):
    def test_menu_1_passes_a_folder_and_a_zip_on(self):
        d = os.path.join(self.tmp, "sana rill")
        os.makedirs(d)
        z = os.path.join(self.tmp, "sana_rill.zip")
        open(z, "w").close()
        made = []
        for given in (d + "/", z, os.path.join(self.tmp, "nothing")):
            with mock.patch.multiple(A, ensure_engine=lambda *a: True, models_3d=lambda s: ({}, []), ready_3d=lambda s: True,
                                     offer_pixal3d=lambda s: None, ask_picture=lambda *a: given, pause=lambda *a: None,
                                     ask=lambda q, default="": "41,42" if q.startswith("Seeds") else default,
                                     make_3d=lambda s, h, pic, name=None, seed=None: made.append((pic, name, seed))), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                A.act_make3d(A.Settings(), {})
        self.assertEqual(made, [(pic, "sana_rill", seed) for pic in (d + "/", z) for seed in (41, 42)])
        self.assertIn("Not found", out.getvalue())


if __name__ == "__main__":
    unittest.main()
