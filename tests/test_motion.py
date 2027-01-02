import importlib.util
from pathlib import Path
import unittest

if not importlib.util.find_spec("numpy"):
    raise unittest.SkipTest("Requires NumPy")

import numpy as np

HAVE = importlib.util.find_spec("scipy")
if HAVE:
    from scipy.spatial.transform import Rotation
    from tools import motion, refine
    spec = importlib.util.spec_from_file_location("face_asset", Path(__file__).parent/"fake"/"face_asset.py")
    fake = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fake)


def person(size=1., legs=1., arms=40, roll=0, clip=True, mirror=False, slip=None):
    """A stick figure. arms: degrees below level at rest. roll: every bone turned about itself by that much."""
    hip = .9*legs
    at = dict(Hips=(None, (0, hip, 0)), Spine=("Hips", (0, hip+.1, 0)), Chest=("Spine", (0, hip+.2, 0)), Neck=("Chest", (0, hip+.5, 0)),
              Head=("Neck", (0, hip+.6, 0)))
    c, s = np.cos(np.deg2rad(arms)), np.sin(np.deg2rad(arms))
    for side, x in (("Left", -1 if mirror else 1), ("Right", 1 if mirror else -1)):
        def arm(d): return (x*(.15+d*c), hip+.45-d*s, 0)
        at.update({side+"Shoulder": ("Chest", (x*.05, hip+.45, 0)), side+"UpperArm": (side+"Shoulder", arm(0)), side+"LowerArm": (side+"UpperArm", arm(.28)),
                   side+"Hand": (side+"LowerArm", arm(.5)), side+"UpperLeg": ("Hips", (x*.1, .85*legs, 0)), side+"LowerLeg": (side+"UpperLeg", (x*.1, .45*legs, .01)),
                   side+"Foot": (side+"LowerLeg", (x*.1, .08, 0))})
    names = list(at)
    p = np.array([at[n][1] for n in names])*size
    turn = [Rotation.from_euler("yx", [roll*(1+i % 3), roll], degrees=True).as_matrix() for i in range(len(names))]
    rest = np.tile(np.eye(4), (len(names), 1, 1))
    rest[:, :3, :3], rest[:, :3, 3] = turn, p
    n = len(names)
    points = np.concatenate([p+[.01, 0, 0], p+[0, .01, 0], p+[0, 0, .01]]).astype("<f4")
    faces = np.column_stack((np.arange(n), np.arange(n)+n, np.arange(n)+2*n)).astype("<u4")
    model = refine.Model(fake.glb(points, np.tile(np.array([0, 0, 1], "<f4"), (3*n, 1)), np.zeros((3*n, 2), "<f4"), faces, np.zeros((4, 4, 3), np.uint8), rigged=True))
    d = model.doc
    del d["animations"]
    d["nodes"] = d["nodes"][:1]
    for i, name in enumerate(names):
        up = np.eye(4) if at[name][0] is None else rest[names.index(at[name][0])]
        local = np.linalg.inv(up)@rest[i]
        q = Rotation.from_matrix(local[:3, :3]).as_quat()
        if name == slip:                   # the node rests elsewhere than where the skin was bound
            q = (Rotation.from_quat(q)*Rotation.from_euler("x", 90, degrees=True)).as_quat()
        d["nodes"].append(dict(name=name, translation=local[:3, 3].tolist(), rotation=q.tolist()))
        if at[name][0]:
            d["nodes"][1+names.index(at[name][0])].setdefault("children", []).append(1+i)
    d["scenes"][0]["nodes"] = [0, 1]
    j = np.tile(np.arange(n), 3)
    model.prim["attributes"]["JOINTS_0"] = model.append_array(np.column_stack((j, 0*j, 0*j, 0*j)).astype("u1"), "VEC4", 5121, 34962)
    w = np.zeros((3*n, 4), "<f4")
    w[:, 0] = 1
    model.prim["attributes"]["WEIGHTS_0"] = model.append_array(w, "VEC4", 5126, 34962)
    d["skins"] = [dict(joints=list(range(1, n+1)), inverseBindMatrices=model.append_array(np.linalg.inv(rest).transpose(0, 2, 1).reshape(-1, 16).astype("<f4"), "MAT4", 5126))]
    if clip:
        t = model.append_array(np.linspace(0, 1, 5).astype("<f4")[:, None], "SCALAR", 5126)
        samplers, channels = [], []
        for name, angle in (("LeftUpperLeg", 30), ("RightUpperLeg", -30), ("LeftLowerLeg", 25), ("RightUpperArm", 20), ("Chest", 8), ("LeftFoot", 10)):
            i = names.index(name)
            swing = Rotation.from_euler("x", angle*np.sin(np.linspace(0, 2*np.pi, 5))[:, None], degrees=True).as_matrix()
            up = rest[names.index(at[name][0]), :3, :3]
            local = up.T@swing@rest[i, :3, :3]
            samplers.append(dict(input=t, output=model.append_array(Rotation.from_matrix(local).as_quat().astype("<f4"), "VEC4", 5126)))
            channels.append(dict(sampler=len(samplers)-1, target=dict(node=1+i, path="rotation")))
        lift = np.tile(p[0], (5, 1))+np.array([[0, y, 0] for y in (0, .05, 0, .05, 0)])*size
        samplers.append(dict(input=t, output=model.append_array(lift.astype("<f4"), "VEC3", 5126)))
        channels.append(dict(sampler=len(samplers)-1, target=dict(node=1, path="translation")))
        d["animations"] = [dict(name="walk-loop", samplers=samplers, channels=channels)]
    return model.encode()


@unittest.skipUnless(HAVE, "Requires SciPy")
class Motion(unittest.TestCase):
    def test_same_steps_on_other_proportions_other_arms_and_other_axes(self):
        source = person()
        for how in (dict(), dict(size=1.2), dict(legs=.8), dict(arms=75), dict(roll=35), dict(size=.7, legs=1.1, arms=10, roll=-70)):
            with self.subTest(how):
                target = person(clip=False, **how)
                out, report = motion.share(source, target)
                clip = report["clips"]["shared-walk-loop"]
                self.assertLess(max(clip["limb_error"].values()), .02, clip)
                self.assertLess(clip["loop_gap_degrees"], .1)
                rig = motion.Rig(out)
                pose = rig.play(rig.clip("shared-walk-loop"), np.array([.25]))
                away = pose["LeftUpperLeg"][0, :3, :3]@rig.rest["LeftUpperLeg"][:3, :3].T
                np.testing.assert_allclose(Rotation.from_matrix(away).as_rotvec(degrees=True)[0], 30, atol=1.5)
                lift = pose["Hips"][0, 1, 3]-rig.rest["Hips"][1, 3]
                self.assertAlmostEqual(lift, .05*report["leg_ratio"], places=4)

    def test_the_skeleton_itself_does_not_change(self):
        target = person(roll=20, size=1.1)
        out, _ = motion.share(person(), target)
        a, b = motion.Rig(target), motion.Rig(out)
        for n in a.names:
            np.testing.assert_array_equal(a.rest[n], b.rest[n])
        self.assertEqual([c["name"] for c in b.d["animations"]], ["walk-loop", "shared-walk-loop"])
        with self.assertRaisesRegex(ValueError, "already"):
            motion.share(person(), out)

    def test_wrong_skeletons_are_named(self):
        self.assertEqual(motion.Rig(person()).problems(), [])
        self.assertEqual(motion.Rig(person(roll=50)).problems(), [])
        self.assertIn("Left and right are exchanged", motion.Rig(person(mirror=True)).problems())
        found = motion.Rig(person(slip="LeftUpperArm")).problems()
        self.assertIn("LeftUpperArm does not rest where the skin was bound", found)
        with self.assertRaisesRegex(ValueError, "target: .*does not rest"):
            motion.share(person(), person(slip="LeftUpperArm"))
        m = refine.Model(person())
        next(n for n in m.doc["nodes"] if n["name"] == "Neck")["name"] = "Nek"
        self.assertIn("Neck is missing", motion.Rig(m.encode()).problems())


if __name__ == "__main__":
    unittest.main()
