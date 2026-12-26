"""Updates with real git repositories on disk: ComfyUI to a new tag (tested, rolled back on failure), Misa itself."""
import os, shutil, subprocess, sys, tempfile, unittest
import _load as L

A = L.load_misa()


def git(*a, cwd):
    r = subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "-c", "init.defaultBranch=main", "-c",
                        "advice.detachedHead=false"] + list(a), cwd=cwd, capture_output=True, text=True)
    if r.returncode:
        raise AssertionError(r.stderr)
    return r.stdout.strip()


class EngineUpdate(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        src = os.path.join(self.tmp, "src")
        os.makedirs(os.path.join(src, "comfy"))
        git("init", "-q", cwd=src)
        for v in ("0.1.0", "0.2.0"):
            with open(os.path.join(src, "main.py"), "w") as f:
                f.write(f"# fake {v}\n")
            with open(os.path.join(src, "comfyui_version.py"), "w") as f:
                f.write(f'__version__ = "{v}"\n')
            open(os.path.join(src, "requirements.txt"), "w").close()
            open(os.path.join(src, "comfy", "cli_args.py"), "w").close()
            git("add", "-A", cwd=src)
            git("commit", "-qm", v, cwd=src)
            git("tag", "v" + v, cwd=src)
        self.bare = os.path.join(self.tmp, "comfy.git")
        git("clone", "-q", "--bare", src, self.bare, cwd=self.tmp)
        self.root = os.path.join(self.tmp, "Misa")
        os.makedirs(self.root)
        A.PATHS.reset(self.root)
        A.ensure_dirs()
        A.make_fake = None
        self.saved = {k: getattr(A, k) for k in ("COMFY_GIT", "pip_install", "pip_freeze", "engine_check", "speed_check",
                                                 "node_requirements", "record_engine", "engine_python",
                                                 "UPDATE_COOL_OFF_H", "install_requirements", "latest_comfy_release")}
        A.UPDATE_COOL_OFF_H = 0                                     # the fake releases are minutes old
        A.COMFY_GIT = "file://" + self.bare
        A.pip_install = lambda *a, **k: (0, "")
        A.pip_freeze = lambda *a, **k: "x==1\n"
        A.install_requirements = lambda *a, **k: None
        A.node_requirements = lambda *a, **k: None
        A.record_engine = lambda *a, **k: None
        A.speed_check = lambda *a, **k: (None, "")
        A.engine_python = lambda: sys.executable
        A.RT.noninteractive = True
        A.checkout_comfy("v0.1.0")
        self.s = A.Settings()
        self.hw = {"cpu": {"name": "x"}, "ram": {"total_mb": 8000}, "gpus": []}

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(A, k, v)
        A.RT.noninteractive = False

    def test_latest_tag_and_update(self):
        self.assertEqual(A.latest_comfy_tag(), "v0.2.0")
        os.makedirs(os.path.join(A.PATHS.custom_nodes, "MyNodes"))
        A.engine_check = lambda *a, **k: (True, ["ok"])
        self.assertEqual(A.update_engine(self.s, self.hw, auto=True), "updated")
        self.assertEqual(A.comfy_version(), "0.2.0")
        self.assertTrue(os.path.isdir(os.path.join(A.PATHS.custom_nodes, "MyNodes")), "custom nodes survive an update")
        self.assertEqual(A.update_engine(self.s, self.hw, auto=True), "current")

    def test_failed_update_rolls_back(self):
        A.engine_check = lambda *a, **k: (False, ["the test picture failed"])
        self.assertEqual(A.update_engine(self.s, self.hw, auto=True), "rolled-back")
        self.assertEqual(A.comfy_version(), "0.1.0")
        st = A.load_state()["updates"]
        self.assertEqual(st["skip_tag"], "v0.2.0")
        self.assertEqual(st["log"][-1]["result"], "rolled back")

    def test_slower_update_is_refused_when_automatic(self):
        A.engine_check = lambda *a, **k: (True, ["ok"])
        A.speed_check = lambda *a, **k: (0.6, "60% speed")
        self.assertEqual(A.update_engine(self.s, self.hw, auto=True), "rolled-back")
        self.assertEqual(A.comfy_version(), "0.1.0")


class MisaSelfUpdate(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        work = os.path.join(self.tmp, "work")
        os.makedirs(os.path.join(work, "tests"))
        shutil.copy2(L.TARGET, os.path.join(work, "misa.py"))
        with open(os.path.join(work, "tests", "run_tests.py"), "w") as f:
            f.write("import sys\nsys.exit(0)\n")
        git("init", "-q", cwd=work)
        git("add", "-A", cwd=work)
        git("commit", "-qm", "v1", cwd=work)
        self.bare = os.path.join(self.tmp, "misa.git")
        git("clone", "-q", "--bare", work, self.bare, cwd=self.tmp)
        self.root = os.path.join(self.tmp, "Misa")
        git("clone", "-q", self.bare, self.root, cwd=self.tmp)
        self.dev = os.path.join(self.tmp, "dev")
        git("clone", "-q", self.bare, self.dev, cwd=self.tmp)
        A.PATHS.reset(self.root)
        A.RT.noninteractive = True

    def tearDown(self):
        A.RT.noninteractive = False

    def push(self, transform):
        p = os.path.join(self.dev, "misa.py")
        s = open(p).read()
        open(p, "w").write(transform(s))
        git("commit", "-qam", "next", cwd=self.dev)
        git("push", "-q", "origin", "HEAD", cwd=self.dev)

    def test_good_update_is_installed_and_old_kept(self):
        self.push(lambda s: s.replace(f'MISA_VERSION = "{A.MISA_VERSION}"', 'MISA_VERSION = "9.9.9"'))
        self.assertEqual(A.misa_update_available()[0], 1)
        self.assertEqual(A.update_misa(A.Settings()), "updated")
        self.assertIn('MISA_VERSION = "9.9.9"', open(os.path.join(self.root, "misa.py")).read())
        vs = A.list_versions()
        self.assertTrue(vs and A.MISA_VERSION in os.path.basename(vs[0]))

    def test_hand_edited_file_is_not_taken_for_a_rollback(self):
        A.snapshot_self()
        live = os.path.join(self.root, "misa.py")
        with open(live, "a") as f:
            f.write("\n# my own tweak\n")
        self.assertFalse(A._is_saved_version(live))           # no restored.txt marker: a hand edit, kept as such
        saved = A.list_versions()[0]
        with open(os.path.join(A.PATHS.versions, "restored.txt"), "w") as f:
            f.write(os.path.basename(saved) + "\n")
        self.assertFalse(A._is_saved_version(live))           # marker present but the file differs from that version
        shutil.copy2(saved, live)
        self.assertTrue(A._is_saved_version(live))

    def test_broken_update_is_refused(self):
        self.push(lambda s: s + "\ndef broken(:\n")
        self.assertEqual(A.update_misa(A.Settings()), "failed")
        self.assertNotIn("def broken(", open(os.path.join(self.root, "misa.py")).read())

    def test_a_launcher_changed_by_the_desktop_does_not_block_the_update(self):
        settings = getattr(self, "s", None) or A.Settings()              # the ZIP copy knows its own origin
        dev, mine = os.path.join(self.dev, "Misa.desktop"), os.path.join(self.root, "Misa.desktop")
        next_ = lambda a, b: self.push(lambda s: s.replace(f'MISA_VERSION = "{a}"', f'MISA_VERSION = "{b}"'))
        with open(dev, "w") as f:
            f.write("[Desktop Entry]\nName=Misa\n")
        git("add", "-A", cwd=self.dev)
        next_(A.MISA_VERSION, "9.8.1")
        self.assertEqual(A.update_misa(settings), "updated")
        with open(mine, "a") as f:
            f.write("Icon=mine\n")
        next_("9.8.1", "9.8.2")
        self.assertEqual(A.update_misa(settings), "updated")
        self.assertIn("Icon=mine", open(mine).read())                   # the new version does not touch it: it stays
        with open(dev, "a") as f:
            f.write("Comment=new\n")
        next_("9.8.2", "9.8.3")
        self.assertEqual(A.update_misa(settings), "updated")
        self.assertIn("Comment=new", open(mine).read())
        kept = [n for n in os.listdir(A.PATHS.versions) if n.startswith("Misa.desktop-")]
        self.assertEqual(len(kept), 1)
        self.assertIn("Icon=mine", open(os.path.join(A.PATHS.versions, kept[0])).read())
        os.remove(mine)                                                 # deleted is no obstacle either
        next_("9.8.3", "9.8.4")
        self.assertEqual(A.update_misa(settings), "updated")
        with open(os.path.join(self.root, "tests", "run_tests.py"), "a") as f:
            f.write("# mine\n")
        next_("9.8.4", "9.8.5")
        self.assertEqual(A.update_misa(settings), "failed")         # any other file still counts as a hand edit

    def test_failing_tests_refuse_update(self):
        open(os.path.join(self.dev, "tests", "run_tests.py"), "w").write("import sys\nsys.exit(1)\n")
        self.push(lambda s: s.replace(f'MISA_VERSION = "{A.MISA_VERSION}"', 'MISA_VERSION = "9.9.8"'))
        self.assertEqual(A.update_misa(A.Settings()), "failed")

    def test_local_edits_are_not_overwritten(self):
        self.push(lambda s: s.replace(f'MISA_VERSION = "{A.MISA_VERSION}"', 'MISA_VERSION = "9.9.7"'))
        with open(os.path.join(self.root, "misa.py"), "a") as f:
            f.write("\n# my own change\n")
        self.assertEqual(A.update_misa(A.Settings()), "failed")
        self.assertIn("# my own change", open(os.path.join(self.root, "misa.py")).read())

    def test_rollback(self):
        A.snapshot_self()
        live = os.path.join(self.root, "misa.py")
        open(live, "a").write("\n# newer\n")
        A.act_rollback_misa(pick=1)
        self.assertNotIn("# newer", open(live).read())
        self.assertTrue([n for n in os.listdir(A.PATHS.versions) if n.startswith("failed-")])

    # power loss during Misa's own update: a cut-short misa.py and git's leftover lock must not stop Misa
    def test_truncated_misa_is_repaired_by_the_launcher(self):
        shutil.copy2(os.path.join(os.path.dirname(L.TARGET), "misa.sh"), os.path.join(self.root, "misa.sh"))
        live = os.path.join(self.root, "misa.py")
        with open(live) as f:
            whole = f.read()
        with open(live, "w") as f:
            f.write(whole[:40000])                              # the write stopped halfway
        r = subprocess.run(["bash", os.path.join(self.root, "misa.sh"), "--version"], capture_output=True, text=True,
                           stdin=subprocess.DEVNULL)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("Repaired from Misa's git copy", r.stdout)
        with open(live) as f:
            self.assertEqual(f.read(), whole)
        self.assertEqual(git("status", "--porcelain", "--untracked-files=no", cwd=self.root).strip(), "")

    def test_stale_git_lock_is_removed_before_updating(self):
        lock = os.path.join(self.root, ".git", "index.lock")
        open(lock, "w").close()
        self.assertFalse(A.clear_stale_git_lock(self.root))    # fresh: maybe a git command is running, keep it
        os.utime(lock, (1, 1))
        self.push(lambda s: s.replace(f'MISA_VERSION = "{A.MISA_VERSION}"', 'MISA_VERSION = "9.9.7"'))
        self.assertEqual(A.update_misa(A.Settings()), "updated")
        self.assertFalse(os.path.exists(lock))


if __name__ == "__main__":
    unittest.main()


class ZipCopySelfUpdate(MisaSelfUpdate):
    """A Misa folder that came as a ZIP (no .git, e.g. carried on a USB drive) still updates itself."""

    def setUp(self):
        super().setUp()
        shutil.rmtree(self.root)
        os.makedirs(self.root)
        tar = os.path.join(self.tmp, "v1.tar")
        subprocess.run(["git", "archive", "-o", tar, "HEAD"], cwd=self.dev, check=True)
        subprocess.run(["tar", "-xf", tar, "-C", self.root], check=True)     # what "Download ZIP" gives
        os.makedirs(os.path.join(self.root, "assets", "crate_001"))           # the owner's own files stay
        open(os.path.join(self.root, "assets", "crate_001", "spec.json"), "w").write("{}")
        A.PATHS.reset(self.root)
        self.s = A.Settings()
        self.s["misa_origin"] = self.bare

    def test_zip_copy_adopts_git_and_updates(self):
        self.assertFalse(os.path.isdir(os.path.join(self.root, ".git")))
        self.assertEqual(A.update_misa(self.s), "current")              # adopted, nothing newer yet
        self.assertTrue(A.misa_git_ok())
        self.assertEqual(git("status", "--porcelain", "--untracked-files=no", cwd=self.root), "")
        self.push(lambda s: s.replace(f'MISA_VERSION = "{A.MISA_VERSION}"', 'MISA_VERSION = "9.9.6"'))
        self.assertEqual(A.update_misa(self.s), "updated")
        self.assertIn('MISA_VERSION = "9.9.6"', open(os.path.join(self.root, "misa.py")).read())
        self.assertTrue(os.path.isfile(os.path.join(self.root, "assets", "crate_001", "spec.json")))

    def test_zip_copy_updates_straight_to_the_newest(self):
        self.push(lambda s: s.replace(f'MISA_VERSION = "{A.MISA_VERSION}"', 'MISA_VERSION = "9.9.5"'))
        self.assertEqual(A.misa_update_available(settings=self.s)[0], 1)
        self.assertEqual(A.update_misa(self.s), "updated")

    def test_hand_edited_zip_copy_is_left_alone(self):
        with open(os.path.join(self.root, "misa.py"), "a") as f:
            f.write("\n# my own change\n")
        self.push(lambda s: s.replace(f'MISA_VERSION = "{A.MISA_VERSION}"', 'MISA_VERSION = "9.9.4"'))
        self.assertEqual(A.update_misa(self.s), "failed")
        self.assertFalse(os.path.isdir(os.path.join(self.root, ".git")))  # tried, undone
        self.assertIn("# my own change", open(os.path.join(self.root, "misa.py")).read())

    def test_unreachable_origin_leaves_no_git(self):
        self.s["misa_origin"] = os.path.join(self.tmp, "nowhere.git")
        self.assertEqual(A.update_misa(self.s), "failed")
        self.assertFalse(os.path.isdir(os.path.join(self.root, ".git")))

    def test_git_command_trusts_the_folder_on_another_user_id(self):
        old = A.git_cmd
        seen = []
        A.subprocess_run, real = None, A.subprocess.run
        try:
            A.subprocess.run = lambda cmd, **k: seen.append(cmd) or real(["true"], **k)
            A.git_cmd("status", cwd=self.root)
        finally:
            A.subprocess.run = real
        self.assertEqual(seen[0][:3], ["git", "-c", f"safe.directory={os.path.abspath(self.root)}"])
        self.assertIs(A.git_cmd, old)

    def test_sign_in_is_kept_inside_the_folder(self):
        answers = iter(["owner", "github_pat_x/y"])
        old_ask, A.ask = A.ask, lambda *a, **k: next(answers)
        A.RT.noninteractive = False
        try:
            self.assertTrue(A.misa_sign_in("https://github.com/o/Misa.git"))
        finally:
            A.ask, A.RT.noninteractive = old_ask, True
        f = os.path.join(self.root, "config", "git-credentials")
        self.assertEqual(open(f).read(), "https://owner:github_pat_x%2Fy@github.com\n")
        self.assertEqual(os.stat(f).st_mode & 0o777, 0o600)
        A.RT.noninteractive = True
        self.assertFalse(A.misa_sign_in("https://github.com/o/Misa.git"))     # never asks without a person

    # the inherited checkout tests do not apply to a ZIP copy
    test_good_update_is_installed_and_old_kept = test_hand_edited_file_is_not_taken_for_a_rollback = None
    test_broken_update_is_refused = test_failing_tests_refuse_update = test_local_edits_are_not_overwritten = None
    test_rollback = test_truncated_misa_is_repaired_by_the_launcher = test_stale_git_lock_is_removed_before_updating = None


class UpdateSafety(EngineUpdate):
    """Pinned commits, a cool-off for automatic installs, and an update cut off by a power loss."""

    def test_release_is_pinned_to_its_commit(self):
        tag, sha = A.latest_comfy_release()
        self.assertEqual(tag, "v0.2.0")
        self.assertEqual(sha, git("rev-parse", "v0.2.0", cwd=self.bare))
        with self.assertRaises(RuntimeError) as e:
            A.checkout_comfy("v0.2.0", "0" * 40)
        self.assertIn("changed between the check and the download", str(e.exception))
        self.assertEqual(A.comfy_version(), "0.1.0")            # nothing was switched

    def test_moved_tag_is_refused_during_update(self):
        A.engine_check = lambda *a, **k: (True, ["ok"])
        A.latest_comfy_release = lambda: ("v0.2.0", "f" * 40)   # announced commit != what the tag now points to
        self.assertEqual(A.update_engine(self.s, self.hw), "rolled-back")
        self.assertEqual(A.comfy_version(), "0.1.0")

    def test_automatic_update_waits_for_fresh_releases(self):
        A.engine_check = lambda *a, **k: (True, ["ok"])
        A.UPDATE_COOL_OFF_H = 10 ** 6                            # the fake release is younger than this
        self.assertEqual(A.update_engine(self.s, self.hw, auto=True), "waiting")
        self.assertEqual(A.comfy_version(), "0.1.0")
        self.assertEqual(A.update_engine(self.s, self.hw, auto=False), "updated")   # by hand it installs now

    def test_power_loss_mid_update_is_undone_on_next_start(self):
        def die(*a, **k):
            raise SystemExit("power loss")                       # the process ends in the middle of the update
        A.install_requirements = die
        with self.assertRaises(SystemExit):
            A.update_engine(self.s, self.hw, auto=True)
        self.assertEqual(A.comfy_version(), "0.2.0")            # half-updated
        self.assertIn("pending", A.load_state()["updates"])
        self.assertTrue(A.finish_interrupted_update(self.s))   # next start
        self.assertEqual(A.comfy_version(), "0.1.0")
        st = A.load_state()["updates"]
        self.assertNotIn("pending", st)
        self.assertEqual(st["log"][-1]["result"], "interrupted, rolled back")
        self.assertFalse(A.finish_interrupted_update(self.s))  # nothing left to do

    def test_power_loss_leaves_git_lock_and_rollback_still_works(self):
        def die(*a, **k):
            raise SystemExit("power loss")
        A.install_requirements = die
        with self.assertRaises(SystemExit):
            A.update_engine(self.s, self.hw, auto=True)
        open(os.path.join(A.PATHS.comfy, ".git", "index.lock"), "w").close()   # fresh lock left by the dead git
        self.assertTrue(A.finish_interrupted_update(self.s))
        self.assertEqual(A.comfy_version(), "0.1.0")

    def test_failed_rollback_keeps_the_journal(self):
        st = A.load_state()
        st.setdefault("updates", {})["pending"] = {"from_commit": "f" * 40, "from": "v0.1.0", "to": "v0.2.0"}
        A.save_state(st)
        self.assertFalse(A.finish_interrupted_update(self.s))  # that commit does not exist: checkout fails
        self.assertIn("pending", A.load_state()["updates"])   # so the next start tries again



class RollbackThenUpdate(MisaSelfUpdate):
    """./misa.sh --rollback must work with a broken misa.py, and a later, fixed version must still install."""

    def test_shell_rollback_with_broken_misa_then_fixed_update(self):
        shutil.copy2(os.path.join(os.path.dirname(L.TARGET), "misa.sh"), os.path.join(self.root, "misa.sh"))
        A.snapshot_self()                                       # the good version is kept
        self.push(lambda s: s.replace(f'MISA_VERSION = "{A.MISA_VERSION}"', 'MISA_VERSION = "9.0.0"'))
        self.assertEqual(A.update_misa(A.Settings()), "updated")
        live = os.path.join(self.root, "misa.py")
        with open(live, "a") as f:                              # the new version turns out broken on this PC
            f.write("\nraise SystemExit(5)\n")
        r = subprocess.run(["bash", os.path.join(self.root, "misa.sh"), "--rollback"], capture_output=True, text=True,
                           stdin=subprocess.DEVNULL)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("Restored", r.stdout)
        self.assertIn(f'MISA_VERSION = "{A.MISA_VERSION}"', open(live).read())
        self.assertEqual(A.update_misa(A.Settings()), "current")   # the rolled-back release is not reinstalled
        self.push(lambda s: s.replace('MISA_VERSION = "9.0.0"', 'MISA_VERSION = "9.0.1"'))
        self.assertEqual(A.update_misa(A.Settings()), "updated")   # a newer, tested version still comes through
        self.assertIn('MISA_VERSION = "9.0.1"', open(live).read())

    def test_failed_merge_after_rollback_keeps_the_restored_file(self):
        A.snapshot_self()
        self.push(lambda s: s.replace(f'MISA_VERSION = "{A.MISA_VERSION}"', 'MISA_VERSION = "9.0.0"'))
        self.assertEqual(A.update_misa(A.Settings()), "updated")
        live = os.path.join(self.root, "misa.py")
        good = open(A.list_versions()[0]).read()
        open(live, "w").write(good)                             # what ./misa.sh --rollback does
        self.push(lambda s: s.replace('MISA_VERSION = "9.0.0"', 'MISA_VERSION = "9.0.1"'))
        real = A.git_cmd

        def failing(*a, **k):
            if a and a[0] == "merge":
                return subprocess.CompletedProcess(a, 1, "", "fatal: Not possible to fast-forward")
            return real(*a, **k)
        A.git_cmd = failing
        try:
            self.assertEqual(A.update_misa(A.Settings()), "failed")
        finally:
            A.git_cmd = real
        self.assertEqual(open(live).read(), good)               # still the restored, working version

