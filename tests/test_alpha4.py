"""Offline gates for the unattended installer and character pipeline."""
import ast
import tempfile
import unittest
from unittest.mock import patch
import _load


class Alpha4(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.a = a = _load.load_misa()
        a.PATHS.reset(tmp.name)
        a.ensure_dirs()
        self.settings = a.Settings()

    def test_resume_only_failed(self):
        a = self.a
        plan = dict(tasks=["blender","godot"], results={})
        def install(settings,key,quiet):
            self.assertTrue(quiet and a.RT.noninteractive)
            self.assertFalse(a.yes("no input",True))
            if key=="godot":
                raise OSError("offline")
            return True
        with patch.object(a,"tool_exe",return_value=None), patch.object(a,"install_tool",side_effect=install):
            a.setup_execute(self.settings,dict(fingerprint="test"),plan)
        self.assertFalse(a.RT.noninteractive)
        saved = a.load_json(a.setup_queue_path(),{})
        self.assertEqual(saved["results"],dict(blender="done",godot="failed"))
        with patch.object(a,"tool_exe",return_value=None), patch.object(a,"install_tool",return_value=True) as tool:
            a.setup_execute(self.settings,dict(fingerprint="test"),saved)
            tool.assert_called_once_with(self.settings,"godot",quiet=True)

    def test_no_download_before_confirmation(self):
        a = self.a
        with patch.object(a,"yes",side_effect=lambda prompt,*_: prompt.startswith("Install ComfyUI")), \
             patch.object(a,"effective_backend",return_value="cpu"), patch.object(a,"setup_execute") as execute:
            a.setup_wizard(self.settings,dict(fingerprint="test"))
            execute.assert_not_called()

    def test_height_has_identity_scope(self):
        a = self.a
        original = a.RT.overrides
        def make(*args,**kwargs):
            return a.RT.overrides["size_m"]
        with patch.object(a,"ask",return_value="1.66"):
            a.new_character(self.settings,{},make,identity="First")
        with patch.object(a,"ask",side_effect=lambda q,d:d):
            self.assertEqual(float(a.new_character(self.settings,{},make,identity="First")),1.66)
            self.assertNotEqual(float(a.new_character(self.settings,{},make,identity="Other")),1.66)
        self.assertIs(a.RT.overrides,original)

    def test_comparable_only(self):
        a = self.a
        row = dict(asset="a",seed=1,views={"front":"hash"},engine="e",weights="w",
                   precision="int8",resolution=512,texture=1024,height=1.8,eligible=True,notes=[],peak=3)
        b = dict(row,asset="b",seed=2,peak=2)
        self.assertEqual(a.best_character([row,b]),"b")
        self.assertEqual(a.best_character([row,dict(b,eligible=False)]),"a")
        for change in [dict(height=1.7),dict(precision="bf16"),dict(views={}),dict(weights="other")]:
            self.assertIsNone(a.best_character([row,dict(b,**change)]))

    def test_motion_requires_all_clips_and_no_regression(self):
        ns = {}
        tree = ast.parse(self.a.RIG_SCRIPT)
        tree.body = [f for f in tree.body if getattr(f,"name","")=="motion_better"]
        exec(compile(tree,"rig","exec"),ns)
        better = ns["motion_better"]
        before = dict(run=dict(worst=3,max_count=2),idle=dict(worst=1,max_count=0))
        after = dict(before,run=dict(worst=2,max_count=0))
        self.assertTrue(better(before,after))
        self.assertFalse(better(before,dict(run=after["run"])))
        self.assertFalse(better(before,dict(after,idle=dict(worst=1.1,max_count=0))))
        self.assertFalse(better(before,dict(after,run=dict(worst=2.9,max_count=3))))

    def test_missing_master_and_failed_seed(self):
        a = self.a
        saved = a.RT.overrides
        rows = [dict(asset=None,eligible=False),dict(asset="second",master="stale",eligible=True)]
        with patch.object(a,"make_3d",side_effect=[None,"second"]), \
             patch.object(a,"qa_state",return_value=("ok","")), \
             patch.object(a,"run_character_review") as review, \
             patch.object(a,"character_result",side_effect=rows),patch.object(a,"save_json") as save:
            self.assertIsNone(a.character_batch(self.settings,{},"front","name","person",[1,2],False,True))
            self.assertIs(a.RT.overrides,saved)
            review.assert_called_once_with("second",False)
            self.assertFalse(save.call_args.args[1]["attempts"][1]["eligible"])

    def test_reject_changed_pinned_download(self):
        from pathlib import Path
        a = self.a
        item = next(x for x in a.STARTER if x["id"]=="trellis2")
        repo,path,folder = item["files"][0]
        target = Path(a.PATHS.models)/folder/Path(path).name
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(b"bad")
        plan = dict(tasks=["trellis2"],results={})
        with patch.object(a,"download_model_file") as download:
            a.setup_execute(self.settings,dict(fingerprint="test"),plan)
            download.assert_not_called()
        self.assertEqual(plan["results"]["trellis2"],"failed")
