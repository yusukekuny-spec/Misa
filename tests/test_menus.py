"""Every menu row, driven through the real interactive menu (stdin), with the fake ComfyUI: nothing may crash."""
import json, os, subprocess, sys, tempfile, unittest
import _load as L
from test_flow import free_port


class Menus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.root = L.make_root(cls.tmp)
        os.makedirs(os.path.join(cls.root, "config"))
        L.write_st(os.path.join(cls.root, "models", "checkpoints", "m.safetensors"), L.SD15)
        L.write_st(os.path.join(cls.root, "models", "loras", "style.safetensors"), L.LORA)
        with open(os.path.join(cls.root, "config", "settings.json"), "w") as f:
            json.dump({"port": free_port(), "model": "models/checkpoints/m.safetensors", "open_images": False,
                       "auto_update": "off", "misa_update": "off"}, f)

    def run_menu(self, keys, *args):
        nobin = os.path.join(self.tmp, "nobin")             # a do-nothing xdg-open: no viewer pops up during tests
        os.makedirs(nobin, exist_ok=True)
        for tool in ("xdg-open", "open"):
            with open(os.path.join(nobin, tool), "w") as f:
                f.write("#!/bin/sh\nexit 0\n")
            os.chmod(os.path.join(nobin, tool), 0o755)
        env = dict(os.environ, MISA_NO_DEBUG_LOG="1", NO_COLOR="1", BROWSER="true",
                   PATH=nobin + os.pathsep + os.environ.get("PATH", ""))
        r = subprocess.run([sys.executable, "-I", os.path.join(self.root, "misa.py")] + list(args), input=keys,
                           capture_output=True, text=True, timeout=180, env=env)
        out = r.stdout + r.stderr
        self.assertEqual(r.returncode, 0, out[-3000:])
        self.assertNotIn("Traceback", out, out[-3000:])
        return out

    def test_a_first_run_then_rows(self):
        out = self.run_menu("\n0\n")                     # first start: welcome screen, Enter, Exit
        self.assertIn("Welcome to Misa", out)
        rows = {
            "help": "9\n\n0\n",
            "status": "10\n\n0\n",
            "models back": "5\n0\n",
            "models pick": "5\n1\n1\n0\n",
            "models check": "5\n2\n\n0\n0\n",
            "picture to 3d (no 3D models)": "1\nn\n\n0\n",
            "godot and blender back": "6\n0\n0\n",
            "godot send (no assets)": "6\n1\n\n0\n0\n",
            "pictures back": "4\n0\n0\n",
            "workflows (none)": "4\n3\n\n0\n0\n",
            "settings back": "8\n0\n0\n",
            "settings plan": "8\n32\n\n0\n0\n",
            "settings lora": "8\n24\n2\n0\n0\n",
            "settings 3d faces": "8\n2\n30000\n0\n0\n",
            "settings advanced": "8\n37\n0\n0\n",
            "custom nodes": "8\n39\n0\n0\n0\n",
            "update back": "7\n0\n\n0\n",
            "test back": "11\n0\n0\n",
            "generate": "4\n2\na lighthouse --seed 4\n+ --seed 5\n\n0\n0\n",
            "server start/stop": "3\n\n3\n1\n\n0\n",
            "gui": "2\n\n0\n",
            "settings toggle": "8\n27\n0\n0\n",          # last: it switches on opening pictures
        }
        for name, keys in rows.items():
            with self.subTest(name):
                out = self.run_menu(keys)
                if name == "generate":
                    self.assertRegex(out, r"Saved outputs/20\d\d-\d\d-\d\d/Misa_")
                    self.assertEqual(out.count("Saved outputs/"), 2)        # "+" made the last prompt again
                if name == "picture to 3d (no 3D models)":
                    self.assertIn("TRELLIS.2", out)
                if name == "settings plan":
                    self.assertIn("Model type:", out)
                if name == "server start/stop":
                    self.assertIn("ComfyUI stopped.", out)
        s = json.load(open(os.path.join(self.root, "config", "settings.json")))
        self.assertEqual(s["lora"], "style.safetensors")
        self.assertIs(s["open_images"], True)          # row 27 toggled it
        self.assertEqual(s["faces_3d"], 30000)

    def test_b_direct_and_yes(self):
        out = self.run_menu("", "--yes", "10")
        self.assertIn("Status", out)
        out = self.run_menu("", "--help")
        self.assertIn("Command line", out)


if __name__ == "__main__":
    unittest.main()
