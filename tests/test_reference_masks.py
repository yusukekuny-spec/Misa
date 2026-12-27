"""No external images, GPU or Blender installation required."""
import ast
import hashlib
import os
from pathlib import Path
import runpy
import struct
import tempfile
import unittest
import zlib

app = runpy.run_path(os.environ.get("MISA_TARGET", str(Path(__file__).resolve().parents[1]/"misa.py")))
tree = ast.parse(app["BLENDER_SCRIPT"])
names = {"rasterize_masks", "projected_owners", "_check_masks", "_point", "_size", "temple_repair"}
funcs = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in names]
exec(compile(ast.Module(funcs, []), "masks", "exec"), app)
validate = app["validated_masks"]
raster = app["rasterize_masks"]
project = app["projected_owners"]
try:
    import numpy as np
except ImportError:
    np = None


def rectangle(x0, y0, x1, y1):
    return [[x0,y0], [x1,y0], [x1,y1], [x0,y1]]


def png():
    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 80,64,8,0,0,0,0))
            + chunk(b"IDAT", zlib.compress(bytes(81*64))) + chunk(b"IEND", b""))


class ProfileValidation(unittest.TestCase):
    def setUp(self):
        self.data = png()
        self.view = dict(sha256=hashlib.sha256(self.data).hexdigest(), pixels=[80,64], landmarks={},
                         masks={"Front hair": rectangle(0,0,.75,.25)})
        self.profile = dict(schema=1, identity="hero", total_height_m=1.7, views={"front":self.view},
                            coordinates="normalized image xy, origin top left")

    def test_bytes_and_path(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"a.png"
            path.write_bytes(self.data)
            for source in [self.data, path, str(path)]:
                self.assertEqual(validate(self.profile, {"front": source}), {"front":self.view["masks"]})

    def test_mismatch(self):
        for images in [{}, {"front": self.data+b"x"}, {"front":self.data, "back":self.data}]:
            with self.assertRaises(ValueError):
                validate(self.profile, images)
        self.view["pixels"] = [64,80]
        with self.assertRaises(ValueError):
            validate(self.profile, {"front":self.data})

    def test_invalid_edits(self):
        for masks in ([], {"fake": rectangle(0,0,1,1)}, {"Face":[[0,0]]*3}, {"Face":[[0,0]]*2049},
                      *({"Neck":[[0,0],[1,0],[x,1]]} for x in [True, 1.1, -.2, float("nan"), "0"])):
            with self.subTest(masks=str(masks)[:55]), self.assertRaises(ValueError):
                validate(dict(self.profile, views={"front":dict(self.view, masks=masks)}), {"front":self.data})
        self.view["landmarks"] = {"Chin":[0, float("inf")]}
        with self.assertRaises(ValueError):
            validate(self.profile, {"front":self.data})


@unittest.skipUnless(np is not None, "requires NumPy")
class ReferenceOwnership(unittest.TestCase):
    def test_overlap_and_orientation(self):
        masks = {"Face":rectangle(0,0,.5,1), "Front hair":rectangle(.25,0,1,.5),
                 "Ponytail":rectangle(.75,0,1,1), "Lips":rectangle(0,.5,.25,1)}
        expected = [[1,0,2,2],[0,1,0,2]]
        np.testing.assert_array_equal(raster(masks, 4, 2), expected)
        np.testing.assert_array_equal(raster(dict(reversed(list(masks.items()))), 4, 2, bottom_up=True),
                                      expected[::-1])

    def test_concavity_and_empty(self):
        poly = [[0,0],[1,0],[1,.25],[.25,.25],[.25,1],[0,1],[0,0]]
        for p in (poly, poly[::-1]):
            np.testing.assert_array_equal(raster({"Back hair":p}, 4, 4), [[2]*4]+[[2,0,0,0]]*3)
        self.assertFalse(raster({}, 3, 3).any())
        with self.assertRaises(ValueError):
            raster({}, 8000, 8000)

    def test_bilinear_footprint(self):
        own = np.array([[1,1,2],[1,1,2],[0,1,2]], dtype=np.uint8)
        got = project(own, [-1,.5,1,1.5,2,0,2.01,float("nan")], [0,.5,1,1,2,1.5,2,0])
        np.testing.assert_array_equal(got, [0,1,1,0,2,0,0,0])


    def test_local_repair_preserves_face_and_unmarked_areas(self):
        app["np"] = np
        p = np.tile([.06, .05, .85], (256,1))
        p[:145,0] = 0
        p[:145,1] = 0
        p[0,2], p[1,2] = 0, 1
        base = np.full((1,256,3), .03, dtype=np.float32)
        new = base.copy()
        new[0,[5,200,201]] = .85
        allow = np.ones(256,bool)
        allow[201] = False
        count = app["temple_repair"](p, np.zeros(256,int), np.arange(256), base, new, allow)
        self.assertEqual(count, 1)
        np.testing.assert_allclose(new[0,200], .03, atol=1e-6)
        np.testing.assert_allclose(new[0,[5,201]], .85)

    def test_profile_flag_is_scoped(self):
        with self.assertRaises(ValueError):
            app["parse_cli"](["--make3d", "sample.png", "--profile", "file.json"])
        result = app["parse_cli"](["--resume", "sample_001", "--profile", "off"])
        self.assertEqual(result["values"]["--profile"], "off")


class TempleTransfer(unittest.TestCase):
    def test_repairs_lateral_outliers_only_with_local_support(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("needs NumPy")
        fn = next(n for n in ast.parse(app["BLENDER_SCRIPT"]).body if getattr(n,"name","") == "temple_repair")
        scope = {"np": np}
        exec(compile(ast.Module([fn], []), "surface", "exec"), scope)
        repair = scope["temple_repair"]
        points = np.array([[0,0,0],[0,0,1]] + [[x,y,.85] for x in (-.05,0,.05)
                           for y in (-.1,-.01) for _ in range(60)],np.float32)
        r, c = np.zeros(len(points), int), np.arange(len(points))
        base = np.full((1,len(points),3), .03, np.float32)
        result = np.full_like(base, .05)
        result[0,2::60] = [.8,.46,.31]
        before = result.copy()
        self.assertEqual(repair(points, r, c, base, result), 2)
        self.assertTrue(np.allclose(result[0,[62,302]], .05))
        for i in (2,122,182,242):
            self.assertTrue(np.array_equal(result[0,i], before[0,i]))
        self.assertEqual(repair(points, r, c, base, result), 0)
        self.assertEqual(repair(points*0, r, c, base, result), 0)
        self.assertEqual(repair(points, r, c, base, np.full_like(result,.95)), 0)
