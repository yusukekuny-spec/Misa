"""Exercise campaign planning and JSONL result validation without GPU or weights."""
import contextlib
import io
import json
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest
from unittest.mock import patch

bench = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tools"/"benchmark_characters.py"))
make_glb = runpy.run_path(str(Path(__file__).parent/"fake"/"glb_tools.py"))["make_glb"]
main = bench["main"]


class Campaign(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root/"misa.py").write_text("# fake")
        self.source = self.root/"kit"
        self.source.mkdir()
        for k in ("front", "back", "left", "right"):
            (self.source/f"hero_{k}.png").write_bytes(b"\x89PNG\r\n\x1a\n" + k.encode())
        self.output = self.root/"report"
        self.args = [str(self.source), str(self.output), "--size-m", "1.7", "--seeds", "12", "15"]
        self.mode = ""
        self.calls = 0
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(Path,"home",return_value=self.root))
        stack.enter_context(patch.dict(main.__globals__, ROOT=self.root))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
        stack.enter_context(patch.object(subprocess, "run", side_effect=self.fake))

    def fake(self, cmd, **options):
        self.calls += 1
        def arg(key):
            return cmd[cmd.index(key)+1]
        ids = {k:options["env"]["MISA_BENCH_"+k.upper()] for k in ("job","stage","attempt")}
        def finish(name,code):
            row = dict(event="result",asset=name,ok=code==0,exit_code=code,
                       status="quality_failed" if code else "done",**ids)
            return subprocess.CompletedProcess(cmd,code,stdout=(json.dumps(row)+"\n").encode())
        if "--recheck" in cmd:
            name = arg("--recheck")
            path = self.root/"assets"/name/"qa.json"
            qa = json.loads(path.read_text())
            self.assertEqual(options["env"]["MISA_BENCH_EXPORT"],qa["export_sha256"])
            qa.update(godot={"ok":True},fails=[],verdict="pass")
            path.write_text(json.dumps(qa))
            return finish(name,0)
        self.assertIn("--master", cmd)
        self.assertIn("--no-rig", cmd)
        name = arg("--name")+f"_{self.calls:03d}"
        asset = self.root/"assets"/name
        for folder in ("raw", "reference", "exports"):
            (asset/folder).mkdir(parents=True)
        pixal = arg("--engine3d") == "pixal3d"
        engine = "pixal3d_mv" if pixal else "trellis2"
        files, hashes = {}, {}
        for p in self.source.iterdir():
            view = p.stem.split("_")[1]
            if view == "front" or (pixal and self.mode != "views"):
                (asset/"reference"/p.name).write_bytes(p.read_bytes())
                files[view] = p.name
                hashes[view] = bench["digest"](p)
        def artifact(stem, folder="raw"):
            path = asset/folder/(name+stem+".glb")
            make_glb(str(path),bad_index=self.mode=="corrupt")
            return bench["digest"](path)
        g = dict(engine=engine, precision=arg("--precision"), weights="weights", seconds=7,
                 res=int(arg("--res")), faces=int(arg("--faces")), texture_size=int(arg("--texture-size")))
        if self.mode == "precision":
            g["precision"] = "other"
        if self.mode == "engine":
            g["engine"] = "pixal3d"
        spec = dict(id=name, kind="character", engine=engine, views=files, view_sha256=hashes,
                    seed=int(arg("--seed")), size_m=float(arg("--size-m")), generate=g,
                    master_sha256=artifact("_master"), raw_sha256=artifact("_raw"),
                    master_triangles=5000, misa="test", comfyui="test")
        qa = dict(asset=name, verdict="pass", godot={"ok":True}, blender={"finished":True},
                  export={"triangles":500}, export_sha256=artifact("", "exports"))
        if self.mode == "import":
            qa.update(verdict="fail",godot={"ok":False},fails=["Godot could not import the model: error"])
        if self.mode == "cancel":
            main(self.args+["--cancel"])
        (asset/"qa.json").write_text(json.dumps(qa))
        (asset/"spec.json").write_text(json.dumps(spec))
        return finish(name,4 if self.mode=="import" else 0)

    def report(self):
        return json.loads((self.output/"benchmark.json").read_text())

    def test_terminal_contract(self):
        ids = dict(job="job",attempt="a",stage="import")
        row = dict(event="result",ok=True,status="done",exit_code=0,asset="asset",**ids)
        line = json.dumps(row)
        for bad in ([], [line,line], ["[]"], *([json.dumps({**row,k:v})] for k,v in
                [("ok","false"),("ok",1),("stage",None),("attempt","stale"),("asset",None),
                 ("job","other"),("placeholder",True),("exit_code",False)])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bench["terminal"](bad,ids,0)

    def test_locks_and_cancel(self):
        self.output.mkdir()
        with bench["claim"](self.output), self.assertRaises(SystemExit):
            main(self.args+["--execute"])
        device = self.root/".cache"/"misa"/"benchmark-device"
        with bench["claim"](device), self.assertRaises(SystemExit):
            main(self.args+["--execute"])
        self.assertEqual(self.calls,0)
        self.mode = "cancel"
        self.assertEqual(main(self.args+["--execute"]),130)
        self.assertEqual(main(self.args+["--execute"]),130)
        self.assertFalse(self.report()["results"])
        self.assertEqual(self.calls,1)
        main(self.args+["--clear-cancel"])
        self.mode = ""
        self.assertEqual(main(self.args+["--execute"]),0)
        self.assertEqual(len(list(self.output.glob("quarantine-*"))),1)

    def test_corrupt_even_with_matching_digest(self):
        self.mode = "corrupt"
        self.assertEqual(main(self.args+["--execute"]),1)

    def test_import_retry(self):
        self.mode = "import"
        args = self.args+["--execute","--variants","pixal3d:int8","--seeds","42"]
        self.assertEqual(main(args),1)
        self.assertIn("retry",next(iter(self.report()["results"].values())))
        self.assertEqual(main(args),0)
        self.assertEqual(self.calls,2)
        self.assertEqual(next(iter(self.report()["results"].values()))["stage"],"import")

    def test_crash_at_publication(self):
        args = self.args+["--execute","--variants","pixal3d:int8","--seeds","42"]
        for after in (False,True):
            self.output = self.root/str(after)
            args[1] = str(self.output)
            def interrupt(path,data):
                if path.name=="benchmark.json" and data["results"]:
                    if after:
                        bench["save"](path,data)
                    raise KeyboardInterrupt
                bench["save"](path,data)
            count = self.calls
            with patch.dict(main.__globals__,save=interrupt), self.assertRaises(KeyboardInterrupt):
                main(args)
            self.assertEqual(main(args),0)
            self.assertEqual(self.calls-count,1 if after else 2)
            self.assertEqual(len(self.report()["results"]),1)

    def test_dry(self):
        self.assertEqual(main(self.args), 0)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.calls, 0)

    def test_resume_and_corruption(self):
        self.args.append("--execute")
        self.assertEqual(main(self.args), 0)
        self.assertEqual(main(self.args), 0)
        self.assertEqual(self.calls, 4)
        self.assertEqual(self.report()["summary"]["pixal3d:int8"]["median_generation_s"], 7)
        next(self.root.glob("assets/*/raw/*_master.glb")).write_bytes(b"changed")
        self.assertEqual(main(self.args), 0)
        self.assertEqual(self.calls, 5)
        with self.assertRaises(SystemExit):
            main(self.args + ["--faces", "1000"])

    def test_rejects_fallback(self):
        for self.mode in ("views", "precision", "engine"):
            self.assertEqual(main(self.args+["--execute"]), 1)
            self.assertIsNone(self.report()["summary"]["pixal3d:int8"]["median_generation_s"])
        self.mode = ""
        self.assertEqual(main(self.args+["--execute"]), 0)

    def test_two_people_with_the_same_seed_stay_apart(self):
        args = self.args[:]+["--execute", "--variants", "pixal3d:int8", "--seeds", "42"]
        self.assertEqual(main(args), 0)
        first = self.report()
        # Another person, in a kit of the same name, with the same seed.
        for p in self.source.iterdir():
            p.write_bytes(p.read_bytes()+b" someone else")
        with self.assertRaises(SystemExit):
            main(args)                                    # the old campaign does not take the new pictures
        self.output = self.root/"second"
        args[1] = str(self.output)
        self.assertEqual(main(args), 0)
        second = self.report()
        (a,), (b,) = first["results"].values(), second["results"].values()
        self.assertNotEqual(a["asset"], b["asset"])
        # Point the second campaign at the first person's model: it is not accepted, and is made again.
        before = {p: p.read_bytes() for p in (self.root/"assets"/a["asset"]).rglob("*") if p.is_file()}
        b.update(asset=a["asset"], master_sha256=a["master_sha256"])
        (self.output/"benchmark.json").write_text(json.dumps(second))
        calls = self.calls
        self.assertEqual(main(args), 0)
        self.assertEqual(self.calls, calls+1)
        done, = self.report()["results"].values()
        self.assertNotIn(done["asset"], (a["asset"], None))
        self.assertEqual({p: p.read_bytes() for p in before}, before)

    def test_rejects_missing_view_and_duplicates(self):
        with self.assertRaises(SystemExit):
            main(self.args + ["--seeds", "1", "1"])
        (self.source/"hero_back.png").unlink()
        with self.assertRaises(SystemExit):
            main(self.args)


if __name__ == "__main__":
    unittest.main()
