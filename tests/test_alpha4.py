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
        def install(settings,key):
            self.assertTrue(a.RT.noninteractive)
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
            tool.assert_called_once_with(self.settings,"godot")

    def test_no_download_before_confirmation(self):
        a = self.a
        with patch.object(a,"yes",side_effect=lambda prompt,*_: prompt.startswith("Install ComfyUI")), \
             patch.object(a,"effective_backend",return_value="cpu"), patch.object(a,"choose",return_value=None), patch.object(a,"setup_execute") as execute:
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

    def queue(self, **over):
        plan = dict(host="test",version="0.2.0-alpha.10",tasks=["qwen_edit","blender"],results={"qwen_edit":"failed"},**over)
        self.a.save_json(self.a.setup_queue_path(),plan)
        return plan

    def test_downloads_by_hand(self):
        """The list, then a right, a cut, a damaged and a missing file; an archive goes to the installer."""
        import contextlib, hashlib, io, os
        a = self.a
        sha = lambda b: hashlib.sha256(b).hexdigest()
        data = {n:os.urandom(5000) for n in ("one.safetensors","two.safetensors","three.safetensors","four.safetensors","blender-9.9.9-linux-x64.tar.xz")}
        files = [dict(task="qwen_edit",name=n,url="https://huggingface.co/x/"+n,page="https://huggingface.co/<y>",size=5000,digest=sha(b),folder="models/vae") for n,b in data.items()]
        files[-1].update(task="blender",folder="bin/blender",version="9.9.9",url="https://download.blender.org/"+files[-1]["name"],size=0)
        page = a.setup_page(files,["git clone a > b"])
        with open(page,encoding="utf-8") as f:
            text = f.read()
        for part in (files[0]["url"],files[0]["digest"],a.PATHS.downloads,"git clone a &gt; b","https://huggingface.co/&lt;y&gt;"):
            self.assertIn(part,text)
        self.assertNotIn("<script",text)
        put = lambda n,b: open(os.path.join(a.PATHS.downloads,n),"wb").write(b)
        put("one (1).safetensors",data["one.safetensors"])            # a browser's second try
        put("two.safetensors",data["two.safetensors"][:100])
        put("three.safetensors",b"x"*5000)
        put(files[-1]["name"],data[files[-1]["name"]])
        plan = dict(host="test",version=a.MISA_VERSION,tasks=["qwen_edit","blender"],results={},files=files)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            missing,tools = a.collect_downloads(plan)
        self.assertEqual(missing,["two.safetensors","three.safetensors","four.safetensors"])
        self.assertEqual(tools["blender"][0],"9.9.9")
        self.assertIn("not finished",out.getvalue())
        self.assertIn("does not match",out.getvalue())
        self.assertEqual(os.listdir(os.path.join(a.PATHS.models,"vae")),["one.safetensors"])
        self.assertTrue(os.path.isfile(os.path.join(a.PATHS.downloads,"three.safetensors")))
        # Install what is there: the model waits, Blender comes from the archive, nothing is fetched.
        with patch.object(a,"choose",return_value=1), patch.object(a,"tool_exe",return_value=None), \
             patch.object(a,"install_tool",return_value="x") as tool, patch.object(a,"download_model_file") as fetch:
            a.setup_by_hand(self.settings,dict(fingerprint="test"),plan)
            fetch.assert_not_called()
            self.assertEqual(tool.call_args.kwargs["local"][0],"9.9.9")
        self.assertEqual(plan["results"],dict(qwen_edit="waiting",blender="done"))
        four = plan["files"][3]
        four.update(digest=None,size=0,lookup=["r","p","main"])                       # the site was busy when the list was made
        for n in ("two","three","four"):
            put(n+".safetensors",data[n+".safetensors"])
        with patch.object(a,"hf_file_info",side_effect=OSError("429")), contextlib.redirect_stdout(out):
            self.assertEqual(a.collect_downloads(dict(plan,files=[four]))[0],["four.safetensors"])
        self.assertIn("cannot be looked up now",out.getvalue())
        a.save_json(a.setup_queue_path(),plan)
        with patch.object(a,"yes",return_value=True), patch.object(a,"switch_model"), patch.object(a,"hf_file_info",return_value=(5000,sha(data["four.safetensors"]))), patch.object(a,"http_open",side_effect=AssertionError("network")), \
             patch.object(a,"download_model_file") as fetch:
            a.setup_wizard(self.settings,dict(fingerprint="test"))
        self.assertEqual(a.load_json(a.setup_queue_path(),{})["results"],dict(qwen_edit="done",blender="done"))

    def test_choosing_by_hand_downloads_nothing(self):
        a = self.a
        with patch.object(a,"yes",side_effect=lambda q,*_: "TRELLIS.2 3D set" in q), patch.object(a,"effective_backend",return_value="cpu"), \
             patch.object(a,"choose",return_value=1), patch.object(a,"open_file"), patch.object(a,"download") as fetch, patch.object(a,"setup_execute") as execute:
            a.setup_wizard(self.settings,dict(fingerprint="test"))
            fetch.assert_not_called()
            execute.assert_not_called()
        plan = a.load_json(a.setup_queue_path(),{})
        self.assertEqual(len(plan["files"]),5)
        self.assertTrue(all(f["digest"] and f["size"] for f in plan["files"]))

    def test_no_to_everything_keeps_the_unfinished_queue(self):
        a = self.a
        plan = self.queue()
        with patch.object(a,"yes",return_value=False), patch.object(a,"effective_backend",return_value="cpu"), \
             patch.object(a,"setup_execute") as execute:
            a.setup_wizard(self.settings,dict(fingerprint="test"))
            execute.assert_not_called()
        self.assertEqual(a.load_json(a.setup_queue_path(),{}),plan)
        self.assertEqual(self.settings["wizard_fp"],"test")
        with patch.object(a,"yes",return_value=True), patch.object(a,"setup_execute") as execute:      # menu 12, also after an update
            a.setup_wizard(self.settings,dict(fingerprint="test"))
            self.assertEqual(execute.call_args[0][2],plan)

    def test_setup_chooses_the_model_not_its_last_file(self):
        import os
        a = self.a
        for key,main in (("qwen_edit","qwen_image_edit_2511_fp8mixed.safetensors"),("zimage","z_image_turbo_bf16.safetensors"),("sd15",None)):
            item = next(s for s in a.STARTER if s["id"]==key)
            self.settings["model"] = ""
            with patch.object(a,"download_model_file",return_value=True), patch.object(a,"file_sha256",return_value=""):
                a.setup_execute(self.settings,dict(fingerprint="test"),dict(tasks=[key],results={}))
            self.assertEqual(os.path.basename(self.settings["model"]),main or os.path.basename(item["files"][0][1]))
            self.assertIn(self.settings["model"].split("/")[1],("diffusion_models","checkpoints"))

    def test_a_vae_saved_as_the_model_is_repaired(self):
        import os
        a = self.a
        self.settings["model"] = "models/vae/qwen_image_vae.safetensors"
        a.save_settings(self.settings)
        self.assertEqual(a.load_settings()["model"],"")
        main = os.path.join(a.PATHS.models,"diffusion_models","qwen_image_edit_2511_fp8mixed.safetensors")
        os.makedirs(os.path.dirname(main),exist_ok=True)
        open(main,"wb").close()
        self.assertEqual(a.load_settings()["model"],"models/diffusion_models/qwen_image_edit_2511_fp8mixed.safetensors")
        helper = dict(name="vae.safetensors",family=None,role="vae_qwen")       # a file without a family must not stop the GUI
        self.assertEqual(a.compute_plan(self.settings,{},helper)["launch"],a.compute_plan(self.settings,{},None)["launch"])

    def test_setup_shows_the_file_and_asks_nothing(self):
        import contextlib, io
        a = self.a
        plan = dict(tasks=["qwen_edit"],results={})
        out = io.StringIO()
        with patch.object(a,"hf_revision",return_value="0"*40), patch.object(a,"hf_file_info",return_value=(20<<30,"a"*64)), \
             patch.object(a,"download") as download, patch.object(a,"switch_model"), contextlib.redirect_stdout(out):
            a.setup_execute(self.settings,dict(fingerprint="test"),plan)
        self.assertEqual(plan["results"]["qwen_edit"],"done")
        self.assertTrue(all(not c.kwargs["quiet"] for c in download.call_args_list))
        self.assertIn("Setup 1 of 1: Qwen-Image-Edit 2511 fp8",out.getvalue())
        self.assertIn("Downloading qwen_image_edit_2511_fp8mixed.safetensors (20.0 GiB)",out.getvalue())
        plan = dict(tasks=["qwen_edit"],results={})
        with patch.object(a,"hf_revision",return_value="0"*40), patch.object(a,"hf_file_info",return_value=(5,None)), \
             patch.object(a,"download") as download, patch.object(a,"ask",side_effect=AssertionError("asked")):
            a.setup_execute(self.settings,dict(fingerprint="test"),plan)
            download.assert_not_called()
        self.assertEqual(plan["results"]["qwen_edit"],"failed")

    def test_size_before_confirmation_counts_every_model(self):
        a = self.a
        pick = next(x for x in a.STARTER if x["id"]=="qwen_edit")
        with patch.object(a,"hf_file_info",return_value=(10**10,"x")):
            self.assertEqual(a.starter_size(pick),(3*10**10,True))
        with patch.object(a,"hf_file_info",side_effect=OSError("offline")):
            self.assertEqual(a.starter_size(pick),(29*10**9,False))

    def test_a_resumed_download_is_checked_as_a_whole(self):
        """A quiet resume left the part on disk out of the checksum and threw the finished file away."""
        import hashlib, io, os
        a = self.a
        data = os.urandom(3<<20)
        class Reply(io.BytesIO):
            status, headers = 206, {"Content-Length":str(2<<20),"Content-Range":f"bytes {1<<20}-{(3<<20)-1}/{3<<20}"}
        for quiet in (True,False):
            dest = os.path.join(a.PATHS.models,f"big{quiet}")
            with open(dest+".part","wb") as f:
                f.write(data[:1<<20])
            with patch.object(a,"http_open",return_value=Reply(data[1<<20:])):
                a.download("https://example.org/big",dest,"sha256:"+hashlib.sha256(data).hexdigest(),quiet=quiet)
            with open(dest,"rb") as f:
                self.assertEqual(f.read(),data)

    def test_progress_line(self):
        import contextlib, io
        a = self.a
        bar = a.DownloadBar(0,20<<30)
        bar.start -= 100
        self.assertEqual(bar.text(5<<30),"5.0 GiB of 20.0 GiB, 51.2 MiB/s, about 6 min left")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            bar.tty = False
            for g in range(1,21):
                bar.show(g<<30)
        self.assertEqual(len(out.getvalue().splitlines()),10)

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
