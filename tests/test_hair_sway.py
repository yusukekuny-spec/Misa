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
if HAVE:
    from tools import hair_sway, refine
    spec = importlib.util.spec_from_file_location("face_asset", Path(__file__).parent/"fake"/"face_asset.py")
    fake = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fake)


def tube(path, radius, sides=16):
    """Closed tube along a line of points."""
    path = np.asarray(path, float)
    a = np.linspace(0, 2*np.pi, sides, endpoint=False)
    along = np.gradient(path, axis=0)
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    side = np.cross(along, [1., 0, 0])
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    up = np.cross(side, along)
    v = np.concatenate([p+r*(np.cos(a)[:, None]*s+np.sin(a)[:, None]*u) for p, r, s, u in zip(path, radius, side, up)])
    f = []
    for i in range(len(path)-1):
        for k in range(sides):
            a0, a1, b0, b1 = i*sides+k, i*sides+(k+1) % sides, (i+1)*sides+k, (i+1)*sides+(k+1) % sides
            f += [(a0, a1, b1), (a0, b1, b0)]
    return v, np.array(f)


def head(tail=True):
    """A ball of hair from 1.3 to 1.6 m around the skull, and a tail hanging from its back."""
    t = np.linspace(-1, 1, 30)
    ball = tube(np.column_stack((0*t, 1.45+.13*t, 0*t)), .13*np.sqrt(1-(.98*t)**2), 24)
    if not tail:
        return ball
    s = np.linspace(0, 1, 40)
    line = np.column_stack((0*s, 1.5-.45*s, -.12-.09*np.sin(s*np.pi/2)))
    hang = tube(line, np.full(40, .03), 14)
    # One joined surface: the tail's first ring is tied to the nearest points of the ball.
    near = np.array([np.linalg.norm(ball[0]-p, axis=1).argmin() for p in hang[0][:14]])
    n = len(ball[0])
    tie = [(near[k], n+k, n+(k+1) % 14) for k in range(14)]
    return np.concatenate((ball[0], hang[0])), np.concatenate((ball[1], hang[1]+n, tie))


def character(tail=True):
    v, f = head(tail)
    blob = fake.glb(v.astype("<f4"), np.tile(np.array([0, 0, 1], "<f4"), (len(v), 1)), np.zeros((len(v), 2), "<f4"), f.astype("<u4"),
                    np.zeros((8, 8, 3), np.uint8), rigged=True)
    model = refine.Model(blob)
    model.doc["nodes"][model.node]["name"] = "Hair"
    return model.encode()


@unittest.skipUnless(HAVE, "Requires SciPy")
class Sway(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = refine.Model(character(), "Hair")
        cls.new = refine.Model(character(), "Hair")
        cls.report = hair_sway.build(cls.new, "Hair", 4)
        cls.new = refine.Model(cls.new.encode(), "Hair")
        cls.names = [cls.new.doc["nodes"][j]["name"] for j in cls.new.doc["skins"][0]["joints"]]
        cls.j = cls.new.read(cls.new.attrs["JOINTS_0"], "VEC4", (5121, 5123))
        cls.w = cls.new.read(cls.new.attrs["WEIGHTS_0"], "VEC4")

    def share(self, bone):
        return np.where(self.j == self.names.index(bone), self.w, 0).sum(1)

    def test_chain_runs_down_the_tail(self):
        self.assertEqual(self.names, ["Head", "Neck", "Hair_1", "Hair_2", "Hair_3", "Hair_4"])
        joints = np.array(self.report["joints"])
        self.assertTrue((np.diff(joints[:, 1]) < -.05).all())
        self.assertAlmostEqual(joints[-1, 1], 1.05, delta=.03)
        self.assertLess(np.abs(joints[:, 0]).max(), .01)
        self.assertAlmostEqual(self.report["half_width_m"][2], .03, delta=.03)

    def test_only_the_tail_changes_and_nothing_moves_at_rest(self):
        np.testing.assert_array_equal(self.new.xyz, self.old.xyz)
        np.testing.assert_allclose(self.w.sum(1), 1, atol=1e-6)
        front = self.old.xyz[:, 2] > -.05
        np.testing.assert_array_equal(self.w[front], self.old.read(self.old.attrs["WEIGHTS_0"], "VEC4")[front])
        self.assertLess(self.report["rest_error"], 1e-5)
        self.assertGreater(self.share("Hair_4")[self.old.xyz[:, 1] < 1.09].min(), .9)

    def test_weights_have_no_jump(self):
        from collections import defaultdict
        total = np.column_stack([self.share(n) for n in ("Hair_1", "Hair_2", "Hair_3", "Hair_4")])
        tail = len(self.old.xyz)-40*14
        rows = total[tail:].reshape(40, 14, 4)
        # One row is a fifth of a bone here. Where the root's ramp and a bone's ramp overlap, a share may change by two fifths.
        self.assertLess(np.abs(np.diff(rows, axis=0)).max(), .42)

    def test_refusals(self):
        with self.assertRaisesRegex(ValueError, "No loose tail"):
            hair_sway.build(refine.Model(character(False), "Hair"), "Hair", 4)
        with self.assertRaisesRegex(ValueError, "already has bones"):
            hair_sway.build(refine.Model(self.new.encode(), "Hair"), "Hair", 4)

    def test_command(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d/"a.glb").write_bytes(character())
            run = lambda *a: subprocess.run([sys.executable, str(ROOT/"tools"/"hair_sway.py"), *map(str, a)], capture_output=True, text=True)
            done = run(d/"a.glb", d/"out", "--bones", 3)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(len(json.loads((d/"out"/"report.json").read_text())["bones"]), 3)
            self.assertIn("new output", run(d/"a.glb", d/"out").stderr)
            self.assertIn("No single mesh", run(d/"a.glb", d/"other", "--part", "Beard").stderr)


if __name__ == "__main__":
    unittest.main()
