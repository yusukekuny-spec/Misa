import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools import lineage

ROOT = Path(__file__).parent.parent
sha = lambda b: hashlib.sha256(b).hexdigest()


class Lineage(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        a = self.asset = self.root/"hero"
        for d in ("raw","exports","reference"):
            (a/d).mkdir(parents=True)
        (a/"raw"/"hero_raw.glb").write_bytes(b"raw")
        (a/"exports"/"hero.glb").write_bytes(b"static")
        (a/"exports"/"hero_rigged.glb").write_bytes(b"rig")
        (a/"reference"/"used-front.png").write_bytes(b"front")
        self.spec = dict(id="hero",seed=7,engine="trellis2",engine_chosen_by="auto",misa="0.2.0",comfyui="0.50.0",raw_sha256=sha(b"raw"),
                         size_m=1.8,triangle_budget=60000,views=dict(front="/somewhere/private/used-front.png"),
                         view_sha256=dict(front=sha(b"front")),generate=dict(engine="trellis2",weights="w.safetensors",precision="int8"))
        self.put(a/"spec.json",self.spec)
        self.put(a/"qa.json",dict(fails=[]))
        self.put(a/"rig.json",dict(fails=[],source_sha256=sha(b"static"),export_sha256=sha(b"rig")))

    def put(self, path, data):
        path.write_text(json.dumps(data))

    def make(self, name, source, data, **report):
        d = self.root/name
        d.mkdir()
        (d/f"{name}.glb").write_bytes(data)
        self.put(d/"report.json",dict(candidate=sha(data),visual_approval=False,**(dict(source=sha(source)) if source else {}),**report))
        return d

    def test_a_chain_fits_in_any_order(self):
        steps = [self.make("sway",b"eyes",b"sway"),self.make("eyes",b"rig",b"eyes")]
        out = lineage.record(self.asset,steps)
        # The master was never kept here, and that is said.
        self.assertEqual(out["problems"],["hero_master.glb: missing"])
        self.assertEqual([s["fits"] for s in out["steps"]],[True,True])
        self.assertEqual(out["requested"]["engine"],"auto")
        self.assertEqual(out["effective"]["engine"],"trellis2")
        self.assertFalse(out["release"]["approved"])
        self.assertNotIn("private",json.dumps(out))

    def test_a_new_rig_makes_every_later_step_stale(self):
        steps = [self.make("eyes",b"rig",b"eyes"),self.make("sway",b"eyes",b"sway")]
        (self.asset/"exports"/"hero_rigged.glb").write_bytes(b"new rig")
        self.put(self.asset/"rig.json",dict(fails=[],source_sha256=sha(b"static"),export_sha256=sha(b"new rig")))
        out = lineage.record(self.asset,steps)
        self.assertEqual([s["fits"] for s in out["steps"]],[False,False])
        self.assertIn("made from another file",out["problems"][1])

    def test_changed_files_are_seen(self):
        d = self.make("eyes",b"rig",b"eyes")
        (d/"eyes.glb").write_bytes(b"edited")
        (self.asset/"reference"/"used-front.png").write_bytes(b"other picture")
        problems = " ".join(lineage.record(self.asset,[d])["problems"])
        self.assertIn("eyes.glb changed after it was made",problems)
        self.assertIn("used-front.png: changed",problems)

    def test_old_reports_are_not_guessed(self):
        for k in ("view_sha256","engine_chosen_by","raw_sha256","generate"):
            del self.spec[k]
        self.put(self.asset/"spec.json",self.spec)
        for n in ("qa.json","rig.json"):
            (self.asset/n).unlink()
        out = lineage.record(self.asset,[self.make("old",None,b"x")])
        self.assertIsNone(out["requested"]["engine"])
        self.assertIsNone(out["effective"]["engine"])
        self.assertIsNone(out["depends"])
        self.assertEqual(out["inputs"][0]["state"],"unrecorded")
        self.assertEqual(out["evidence"]["technical"],"missing")
        self.assertIsNone(out["steps"][0]["fits"])
        (self.asset/"qa.json").write_text("{broken")
        with self.assertRaises(ValueError):
            lineage.job(self.asset)

    def test_the_dependency_key_changes_with_every_part_and_only_then(self):
        one = lineage.job(self.asset)["depends"]
        self.assertEqual(one,lineage.job(self.asset)["depends"])
        for k,v in (("seed",8),("view_sha256",dict(front=sha(b"b"))),("comfyui","0.51.0"),("triangle_budget",1),("generate",dict(weights="v"))):
            self.put(self.asset/"spec.json",{**self.spec,k:v})
            self.assertNotEqual(one,lineage.job(self.asset)["depends"],k)
        self.put(self.asset/"spec.json",{**self.spec,"created":"later"})
        self.assertEqual(one,lineage.job(self.asset)["depends"])

    def test_command_line_reads_only(self):
        d = self.make("eyes",b"rig",b"eyes",code={"lineage.py":"0"*64})
        (self.asset/"raw"/"hero_master.glb").write_bytes(b"master")
        before = {p:p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        call = [sys.executable,str(ROOT/"tools"/"lineage.py"),str(self.asset),str(self.root/"record.json"),str(d)]
        self.assertIn("fits together",subprocess.run(call,check=True,capture_output=True,text=True).stdout)
        self.assertEqual(before,{p:p.read_bytes() for p in before})
        self.assertEqual(json.loads((self.root/"record.json").read_text())["steps"][0]["tools_changed_since"],["lineage.py"])
        self.assertNotEqual(subprocess.run(call,capture_output=True).returncode,0)


if __name__ == "__main__":
    unittest.main()
