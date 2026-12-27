import io
import runpy
import tempfile
import unittest
import zipfile
from pathlib import Path

profile = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tools"/"reference_profile.py"))


class ReferenceTests(unittest.TestCase):
    def test_ambiguous_zip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"ref.zip"
            with zipfile.ZipFile(path, "w") as archive:
                for name in ("a_front.png", "nested/a_front.png"):
                    archive.writestr(name, b"example")
            with self.assertRaises(ValueError):
                profile["pictures"](path)

    def png(self, end=120):
        try:
            import numpy
            from PIL import Image
        except ImportError:
            self.skipTest("Optional reference dependencies")
        image = Image.new("RGBA", (80,128))
        image.paste("red",(20,8,60,end))
        data = io.BytesIO()
        image.save(data,format="PNG")
        return data.getvalue()

    def test_registration(self):
        result = profile["build"]({"front":self.png()}, "hero", 1.66)
        self.assertEqual(result["missing"],["left","back","right"])
        v = result["views"]["front"]
        a,b,c,d = v["plane"]
        self.assertAlmostEqual(a*v["center"]+b,0)
        self.assertAlmostEqual(c*v["box"][3]+d,0)
        self.assertAlmostEqual(c*v["box"][1]+d,1,places=5)

    def test_misaligned(self):
        result = profile["build"]({"front":self.png(),"left":self.png(95)}, "hero", 1.66)
        flags = result["views"]["left"]["flags"]
        self.assertTrue(any("feet" in f for f in flags))
        self.assertTrue(any("height" in f for f in flags))

    def test_duplicate(self):
        data = self.png()
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            profile["build"]({"front":data,"right":data},"hero",1.66)


if __name__ == "__main__":
    unittest.main()
