"""Temporary synthetic training approvals only."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import runpy
import tempfile
import unittest

here = Path(__file__).resolve().parent
tool = runpy.run_path(str(here.parent/"tools"/"dataset_manifest.py"))
glb = runpy.run_path(str(here/"fake"/"glb_tools.py"))["make_glb"]
try:
    from PIL import Image
except ImportError:
    Image = None


@unittest.skipUnless(Image, "Pillow required")
class ManifestTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root/"approved.json"
        self.entries = [self.entry("hero", i) for i in (1, 2)]

    def entry(self, character, index):
        files = {}
        for i, role in enumerate(tool["ROLES"]):
            path = self.root/(f"{index}_{role}" + (".glb" if i == 0 else ".png"))
            if i == 0:
                glb(str(path), size=(.2*index, 1, .5))
            else:
                Image.new("RGB", (8,8), (index,i,0)).save(path)
            files[role] = dict(path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        return dict(training_approved=True, license="Synthetic", origin="Test generator",
                    character=character, sample=f"sample_{index}", files=files)

    def build(self):
        self.source.write_text(json.dumps(dict(schema=1, entries=self.entries)))
        return tool["build"](self.source)

    def test_stability(self):
        result = self.build()
        self.assertEqual(result["characters"], 1)
        self.assertEqual(len({v["split"] for v in result["entries"]}), 1)
        self.entries.reverse()
        self.assertEqual(result, self.build())
        self.entries.append(self.entry("other",3))
        self.assertEqual(result["entries"], self.build()["entries"][:2])
        self.assertEqual(set(tool["SPLITS"]), {tool["split_for"](f"c{i}",0) for i in range(100)})

    def test_approval_and_provenance(self):
        for key, bad in [("training_approved", 1), ("training_approved", False), ("license","unknown"),
                         ("origin", " "), ("character","Hero")]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.entries[0] = dict(self.entry("hero",1), **{key:bad})
                self.build()

    def test_rejects_changed_or_nonlocal_file(self):
        file = self.entries[0]["files"]["front"]
        (self.root/file["path"]).write_bytes(b"replaced")
        with self.assertRaisesRegex(ValueError,"changed bytes"):
            self.build()
        file["path"] = "../other.png"
        with self.assertRaisesRegex(ValueError,"Non-local"):
            self.build()

    def test_rejects_duplicates(self):
        self.entries.append(dict(self.entries[0], sample="copy"))
        with self.assertRaisesRegex(ValueError,"Duplicate training pair"):
            self.build()
        self.entries.pop()
        files = self.entries[0]["files"]
        files["front"] = files["back"]
        with self.assertRaisesRegex(ValueError,"Duplicated view"):
            self.build()

    def test_cross_character_reencode(self):
        other = self.entry("other",3)
        view = other["files"]["left"]
        path = self.root/view["path"]
        with Image.open(self.root/self.entries[0]["files"]["front"]["path"]) as im:
            im.save(path, compress_level=0)
        view["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.entries.append(other)
        with self.assertRaisesRegex(ValueError,"across character IDs"):
            self.build()

    def test_cli_never_replaces_approval(self):
        self.build()
        saved = self.source.read_bytes()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            tool["main"]([str(self.source), str(self.source)])
        self.assertEqual(saved, self.source.read_bytes())


if __name__ == "__main__":
    unittest.main()
