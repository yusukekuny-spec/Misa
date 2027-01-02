import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

if not importlib.util.find_spec("numpy"):
    raise unittest.SkipTest("Requires NumPy")

import numpy as np

HAVE = importlib.util.find_spec("scipy")
ROOT = Path(__file__).parent.parent
MID = np.array([0, 1.34, 0])
if HAVE:
    from tools import hairstyle, refine
    spec = importlib.util.spec_from_file_location("face_asset", Path(__file__).parent/"fake"/"face_asset.py")
    fake = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fake)


def character(shift=(0, 0, 0), shell=.125, hair=(60, 50, 90), nose=.018, clothes=False, wide=1.):
    """A round head with a nose: skin in front, hair (a wider ball) everywhere else, and a neck."""
    v, f = hairstyle.ball(5)
    face = (v[:, 2] > .35) & (v[:, 1] < .5)
    r = .11+nose*np.exp(-(v[:, 0]**2+(v[:, 1]+.1)**2)/.02)
    skin, over = v*r[:, None]*[wide, 1, 1]+MID, v*shell*[wide, 1, 1]+MID
    a = np.linspace(0, 2*np.pi, 24, endpoint=False)
    neck = np.concatenate([np.column_stack((.05*np.cos(a), 0*a+y, .05*np.sin(a))) for y in (1.05, 1.15, 1.25)])
    ring = np.array([(i*24+k, i*24+(k+1) % 24, (i+1)*24+k) for i in range(2) for k in range(24)])
    n = len(v)
    parts = [f[face[f].all(1)], ring+2*n, f[~face[f].any(1)]+n]
    points = [skin, over, neck]
    if clothes:
        points.append(v[:, :]*.05+[0, .9, 0])
        parts.append(f+2*n+len(neck))
    xyz, faces = np.concatenate(points)+shift, np.concatenate(parts)
    pixels = np.zeros((8, 8, 3), np.uint8)
    pixels[:] = hair
    normal = xyz-xyz.mean(0)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    used, idx = np.unique(faces, return_inverse=True)
    blob = fake.glb(xyz[used].astype("<f4"), normal[used].astype("<f4"), np.zeros((len(used), 2), "<f4"), idx.reshape(-1, 3).astype("<u4"), pixels, rigged=True)
    model = refine.Model(blob)
    first = len(parts[0])+len(parts[1])
    refine.separate(model, dict(source_sha256=model.digest, parts=dict(Hair=list(range(first, len(faces))))))
    return model.encode()


@unittest.skipUnless(HAVE, "Requires SciPy")
class Hairstyle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plain = character()
        cls.blob, cls.report = hairstyle.scalp(cls.plain)

    def test_scalp_continues_the_head_and_stays_under_the_hair(self):
        s = refine.Model(self.blob, "Scalp")
        r = np.linalg.norm(s.xyz[s.xyz[:, 1] > 1.33]-MID, axis=1)          # away from the narrow neck
        self.assertLess(r.max(), .125)
        self.assertGreater(r.min(), .08)
        self.assertLess(np.abs(np.median(r)-.11), .012)
        self.assertGreater(s.xyz[:, 1].max(), 1.43)
        self.assertLess(self.report["rim_gap_mm"]["median"], 6)
        # Outside faces out, and it follows the head bone at the top.
        p = s.xyz[s.faces]
        self.assertGreater(((np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])*(p.mean(1)-MID)).sum(1) > 0).mean(), .97)
        j, w = hairstyle.skinning(s)
        self.assertTrue((j[s.xyz[:, 1].argmax(), w[s.xyz[:, 1].argmax()].argmax()] == 0).all())

    def test_nothing_else_changes(self):
        for name in ("Body", "Hair"):
            a, b = refine.Model(self.plain, name), refine.Model(self.blob, name)
            np.testing.assert_array_equal(a.xyz, b.xyz)
            np.testing.assert_array_equal(a.faces, b.faces)
        with self.assertRaisesRegex(ValueError, "already"):
            hairstyle.scalp(self.blob)

    def test_swap_fits_the_other_head_and_can_be_taken_back(self):
        other = character((.02, -.015, .01), .121, (200, 40, 40), clothes=True)
        out, report = hairstyle.swap(self.blob, other)
        self.assertLess(report["faces_apart_mm"], 3)
        self.assertGreater(report["left_out"], 1000)              # the clothes stay behind
        hair = refine.Model(out, "Hair")
        np.testing.assert_allclose(np.median(np.linalg.norm(hair.xyz-MID, axis=1)), .121, atol=.002)
        self.assertEqual(tuple(refine.texture(hair)[0][0, 0, :3]), (200, 40, 40))
        scalp = refine.Model(out, "Scalp")
        self.assertLess(np.linalg.norm(scalp.xyz[scalp.xyz[:, 1] > 1.28]-MID, axis=1).max(), .1215)
        body = refine.Model(out, "Body")
        self.assertEqual(tuple(refine.texture(body)[0][0, 0, :3]), (60, 50, 90))
        # And the first hair again on the result: the same surface as at the start.
        back, _ = hairstyle.swap(out, self.plain)
        from scipy.spatial import cKDTree
        gap = cKDTree(refine.Model(self.plain, "Hair").xyz).query(refine.Model(back, "Hair").xyz)[0]
        self.assertLess(gap.max(), .002)
        self.assertEqual(hairstyle.swap(self.blob, other)[0], out)

    def test_refusals(self):
        with self.assertRaisesRegex(ValueError, "scalp first"):
            hairstyle.swap(self.plain, self.plain)
        with self.assertRaisesRegex(ValueError, "skeletons differ"):
            hairstyle.swap(self.blob, self.renamed())
        with self.assertRaisesRegex(ValueError, "another head"):
            hairstyle.swap(self.blob, character(wide=1.6))

    def renamed(self):
        """The hair hangs on a bone that the other character does not have."""
        model = refine.Model(self.plain, "Hair")
        node = next(n for n in model.doc["nodes"] if n.get("name") == "Neck")
        node["name"] = "Nek"
        data = np.ones((len(model.xyz), 4), "u1")
        model.prim["attributes"]["JOINTS_0"] = model.append_array(data, "VEC4", 5121, 34962)
        return model.encode()

    def test_command_line_keeps_the_input(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d/"a.glb").write_bytes(self.plain)
            run = lambda *a: subprocess.run([sys.executable, str(ROOT/"tools/hairstyle.py"), *map(str, a)], capture_output=True, text=True)
            made = run("scalp", d/"a.glb", d/"new")
            self.assertEqual(made.returncode, 0, made.stderr)
            self.assertEqual((d/"a.glb").read_bytes(), self.plain)
            self.assertFalse(json.loads((d/"new/report.json").read_text())["visual_approval"])
            self.assertNotEqual(run("scalp", d/"a.glb", d/"new").returncode, 0)


if __name__ == "__main__":
    unittest.main()
