"""Godot 4.8 smoke test. No display or character assets required."""
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent


class Capture(unittest.TestCase):
    def test_plan_and_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder/"sample.glb"
            runpy.run_path(str(HERE/"fake"/"glb_tools.py"))["make_glb"](str(source))
            dest = folder/"review"
            cmd = ["godot","--headless","--path",folder,"--script",
                   HERE.parent/"tools"/"capture_character.gd","--",source,dest,"30"]
            def call(*extra):
                return subprocess.run(cmd+list(extra),timeout=30,capture_output=True,text=True)
            self.assertIn("requires a display",call().stderr)
            self.assertFalse(dest.exists())
            run = call("--plan")
            self.assertEqual(run.returncode,0,run.stderr)
            manifest = dest/"plan.json"
            data = manifest.read_bytes()
            plan = json.loads(data)
            self.assertIs(plan["plan_only"],True)
            self.assertEqual(plan["source_sha256"],hashlib.sha256(source.read_bytes()).hexdigest())
            self.assertEqual(len(plan["views"]),8)
            angles = {v["name"]:v["azimuth"] for v in plan["views"]}
            self.assertEqual((angles["profile_minus"],angles["profile_plus"]),(-60,120))
            self.assertTrue(all(v["images"]==[] for v in plan["views"]))
            self.assertFalse((dest/"capture.json").exists())
            self.assertEqual(call("--plan").returncode,1)
            self.assertEqual(manifest.read_bytes(),data)


if __name__ == "__main__":
    unittest.main()
