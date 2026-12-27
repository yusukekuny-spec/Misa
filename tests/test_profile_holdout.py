import io
import json
import struct
import unittest

from PIL import Image

from tools.profile_holdout import digest, evaluate


def triangle(width, indices=(0, 1, 2)):
    data = struct.pack("<9f3Bx", 20,20,0, width,20,0, 30,70,0, *indices)
    doc = dict(nodes=[dict(mesh=0)], meshes=[dict(primitives=[
        dict(attributes=dict(POSITION=0), indices=1)])],
        buffers=[dict(byteLength=len(data))],
        bufferViews=[dict(byteLength=36), dict(byteOffset=36, byteLength=3)],
        accessors=[dict(bufferView=0, type="VEC3", componentType=5126, count=3),
                   dict(bufferView=1, type="SCALAR", componentType=5121, count=3)])
    raw = json.dumps(doc).encode()
    raw += b" " * (-len(raw) % 4)
    return (struct.pack("<4sIII4s", b"glTF", 2, 28+len(raw)+len(data), len(raw), b"JSON")
            + raw + struct.pack("<I4s", len(data), b"BIN\0") + data)


def png(x, level=6):
    image = Image.new("RGBA", (100, 90))
    image.paste("white", (x, 15, 65, 75))
    buf = io.BytesIO()
    image.save(buf, "PNG", compress_level=level)
    return buf.getvalue()


class Holdout(unittest.TestCase):
    def setUp(self):
        self.assets = [triangle(50), triangle(80), png(20)]
        self.inputs = {k: [png(30)] for k in ("reconstruction", "calibration", "fitting")}
        self.view = dict(source="capture_metadata", pixels=[100,90],
                         projection=[[1,0,0,0],[0,1,0,0],[0,0,0,1]])
        self.bind()

    def bind(self):
        self.view["input_sha256"] = {k: list(map(digest, v)) for k, v in self.inputs.items()}
        for name, asset in zip(("original","candidate","reference"), self.assets):
            self.view[name+"_sha256"] = digest(asset)

    def run_trial(self):
        return evaluate(*self.assets, json.dumps(self.view).encode(), self.inputs)

    def test_opposing_changes(self):
        result = self.run_trial()
        counts = result["pixel_changes"]["full"]
        self.assertGreater(min(counts.values()), 0)
        self.assertGreater(result["iou"][1], result["iou"][0])
        self.assets[:2] = self.assets[1::-1]
        self.bind()
        reverse = self.run_trial()["pixel_changes"]["full"]
        self.assertEqual(counts["regressed"], reverse["corrected"])
        self.assertEqual(counts["corrected"], reverse["regressed"])

    def test_reencoded_leaks(self):
        for stage in self.inputs:
            self.inputs[stage].append(png(20, 0))
            with self.assertRaisesRegex(ValueError, "reused in " + stage):
                self.run_trial()
            self.inputs[stage].pop()
        self.inputs["calibration"] = [png(31)]
        with self.assertRaisesRegex(ValueError, "changed stage"):
            self.run_trial()
        del self.inputs["fitting"]
        with self.assertRaisesRegex(ValueError, "missing stage"):
            self.run_trial()

    def test_camera(self):
        for key, value in [("source","optimized"), ("pixels",[90,100]),
                           ("projection",[[0]*4]*3), ("projection",[[1,0,0,0],
                            [0,1,0,0],[0,0,0,-1]])]:
            old = self.view[key]
            self.view[key] = value
            with self.assertRaises(ValueError):
                self.run_trial()
            self.view[key] = old

    def test_binding_and_topology(self):
        self.assets[1] = triangle(80, (1,0,2))
        with self.assertRaisesRegex(ValueError, "changed candidate"):
            self.run_trial()
        self.bind()
        with self.assertRaisesRegex(ValueError, "changed topology"):
            self.run_trial()

    def test_local_regression_despite_iou_gain(self):
        self.view.update(side="right", landmarks={
            "Nose tip": [.46, 30/90], "Upper lip": [.65, 35/90], "Chin": [.3, .9]})
        result = self.run_trial()
        self.assertGreater(result["iou"][1], result["iou"][0])
        contour = result["contour"]
        self.assertAlmostEqual(contour["Nose tip"]["delta_px"], 24)
        self.assertLess(contour["Upper lip"]["delta_px"], 0)
        self.assertEqual(contour["Chin"]["status"], "missing_contour")
        self.view["side"] = "left"
        self.assertEqual(self.run_trial()["contour"]["Nose tip"]["delta_px"], 0)

    def test_invalid_annotations(self):
        for marks in ({}, {"unknown": [0,0]}, {"Chin": [2,2]},
                      {"Chin": [0,float("nan")]}, {"Upper lip": [0]}):
            self.view.update(side="left", landmarks=marks)
            with self.assertRaises(ValueError):
                self.run_trial()

    def pair(self, right_x=-2, duplicate=False):
        from tools.profile_holdout import evaluate_pair

        def capture(side, image, x):
            view = dict(self.view, side=side, reference_sha256=digest(image),
                        projection=[[1,0,x,0],[0,1,0,0],[0,0,0,1]],
                        landmarks={"Nose tip": [.46,30/90], "Chin": [.5,.9]})
            return image, json.dumps(view).encode()
        return evaluate_pair(*self.assets[:2], capture("left", png(20), 2),
                             capture("right", png(20 if duplicate else 21, 0), right_x),
                             self.inputs)

    def test_pair_keeps_single_side_regression(self):
        report = self.pair()
        self.assertEqual(report["contour_regressions"], [("right", "Nose tip")])
        self.assertEqual(len(report["unresolved"]), 4)
        self.assertIn(("left", "Chin"), report["unresolved"])

    def test_pair_rejects_reuse_and_wrong_camera(self):
        with self.assertRaisesRegex(ValueError, "duplicate profile"):
            self.pair(duplicate=True)
        for x in (0, 2):
            with self.assertRaisesRegex(ValueError, "side-facing"):
                self.pair(x)

    def test_mirror_with_hidden_rgb_is_reuse(self):
        from tools.profile_holdout import evaluate_pair
        with Image.open(io.BytesIO(self.assets[2])) as im:
            mirrored = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        mirrored.putpixel((0,0), (99,20,1,0))
        out = io.BytesIO()
        mirrored.save(out, "PNG")
        mirror = out.getvalue()
        with self.assertRaisesRegex(ValueError, "duplicate profile"):
            evaluate_pair(*self.assets[:2], (self.assets[2], b""),
                          (mirror, b""), self.inputs)
        self.inputs["reconstruction"].append(mirror)
        self.bind()
        with self.assertRaisesRegex(ValueError, "reused in reconstruction"):
            self.run_trial()

    def test_padding_and_translation_cannot_hide_reuse(self):
        from tools.profile_holdout import evaluate_pair
        padded = Image.new("RGBA", (128,128))
        with Image.open(io.BytesIO(self.assets[2])) as im:
            padded.paste(im, (10,21))
        out = io.BytesIO()
        padded.save(out, "PNG")
        reused = out.getvalue()
        self.inputs["fitting"].append(reused)
        self.bind()
        with self.assertRaisesRegex(ValueError, "reused in fitting"):
            self.run_trial()
        with self.assertRaisesRegex(ValueError, "duplicate profile"):
            evaluate_pair(*self.assets[:2], (self.assets[2], b""),
                          (reused, b""), self.inputs)
