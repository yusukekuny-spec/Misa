from pathlib import Path
from unittest.mock import Mock
import io
import runpy
import tempfile
import unittest

backend = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tools"/"hunyuan_shape.py"))
try:
    import numpy
    from PIL import Image
except ImportError:
    Image = None


@unittest.skipIf(Image is None, "Optional reference libraries")
class Hunyuan(unittest.TestCase):
    def test_right_view_never_enters_model(self):
        with tempfile.TemporaryDirectory() as root:
            for i, view in enumerate(("front","left","back","right")):
                image = Image.new("RGB",(100,100),"white")
                image.paste("blue",(25,10,70+i,90))
                image.save(Path(root)/("hero_"+view+".png"))
            images, plan = backend["prepare"](Path(root),41)
            pipe = Mock(return_value=["mesh"])
            self.assertEqual(backend["reconstruct"](pipe, images, plan, "rng"),"mesh")
            inputs = pipe.call_args.kwargs
            self.assertEqual(set(inputs["image"]), {"front","left","back"})
            self.assertEqual(inputs["image"]["front"].getpixel((0,0))[3],0)
            self.assertEqual(inputs["image"]["front"].getpixel((40,40))[3],255)
            self.assertEqual(inputs["generator"],"rng")
            (Path(root)/"hero_right.png").write_bytes(images["left"])
            with self.assertRaises(ValueError):
                backend["prepare"](Path(root),41)

    def test_invalid_seed(self):
        with self.assertRaises(ValueError):
            backend["prepare"](None,-1)
