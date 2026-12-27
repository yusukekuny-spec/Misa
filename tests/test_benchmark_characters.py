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
        stack.enter_context(patch.dict(main.__globals__, ROOT=self.root))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
        stack.enter_context(patch.object(subprocess, "run", side_effect=self.fake))

    def fake(self, cmd, **options):
        self.calls += 1
        def arg(key):
            return cmd[cmd.index(key)+1]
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
            path.write_bytes(b"glTF"+stem.encode())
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
        (asset/"qa.json").write_text(json.dumps(qa))
        (asset/"spec.json").write_text(json.dumps(spec))
        row = json.dumps(dict(event="result", asset=name, ok=True))
        return subprocess.CompletedProcess(cmd, 0, stdout=(row+"\n").encode())

    def report(self):
        return json.loads((self.output/"benchmark.json").read_text())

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

    def test_rejects_missing_view_and_duplicates(self):
        with self.assertRaises(SystemExit):
            main(self.args + ["--seeds", "1", "1"])
        (self.source/"hero_back.png").unlink()
        with self.assertRaises(SystemExit):
            main(self.args)


if __name__ == "__main__":
    unittest.main()
