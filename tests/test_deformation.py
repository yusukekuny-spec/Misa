"""tools/deformation.py on a bending tube with known answers. Run: python3 -m unittest tests.test_deformation"""
import importlib.util
import unittest

if not all(importlib.util.find_spec(m) for m in ("numpy", "PIL", "scipy")):
    raise unittest.SkipTest("Requires NumPy, Pillow and SciPy")     # Misa's own Python has them, the system's may not

import numpy as np

from tests.test_outfits import character, figure, paint, tube
from tools import assemble, deformation, motion


def arm(blend, seam=False):
    """A tube along her left upper and lower arm, bending within `blend` metres of the elbow."""
    c = assemble.Character(figure())
    a,b,e = (c.rest["Left"+n][:3,3] for n in ("UpperArm","LowerArm","Hand"))
    v,n,uv,f = tube(.03,0,1,rows=61)
    d = (b-a)/np.linalg.norm(b-a)
    side = np.cross(d,[0,0,1.])
    side /= np.linalg.norm(side)
    turn = np.stack((side,d,np.cross(side,d)))
    size = np.linalg.norm(b-a)
    x = a+(v*[1,2*size,1])@turn
    f = f if np.linalg.det(turn)>0 else f[:,::-1]
    t = (((v[:,1]*2*size-size)/blend).clip(-1,1)+1)/2
    c.piece("Body",(x,assemble.normals(x,f),uv,f),paint(1,2,3),c.weights({"LeftUpperArm":1-t,"LeftLowerArm":t},len(x)))
    return c.encode()


class Deformation(unittest.TestCase):
    def test_rest_and_axes(self):
        rig = motion.Rig(character())
        world = deformation.turned(rig,[])
        for n in rig.names:
            np.testing.assert_allclose(world[n],rig.rest[n],atol=1e-6)
        up = deformation.turned(rig,deformation.stress(rig)["left arm up"])
        self.assertGreater(up["LeftHand"][1,3],up["LeftUpperArm"][1,3])
        up = deformation.turned(rig,deformation.stress(rig)["right arm forward"])
        self.assertGreater(up["RightHand"][2,3],up["RightUpperArm"][2,3]+.1)
        up = deformation.turned(rig,deformation.stress(rig)["left leg lifted"])
        self.assertGreater(up["LeftLowerLeg"][2,3],up["LeftUpperLeg"][2,3]+.1)

    def test_sharp_bend_folds_and_wide_bend_does_not(self):
        sharp,wide = (deformation.check(arm(b),fps=2) for b in (.004,.12))
        a,b = (x["poses"]["left elbow bent"]["parts"]["Body"] for x in (sharp,wide))
        self.assertGreater(a["folded"],0)
        self.assertEqual(a["folded_near"],"LeftLowerArm")
        self.assertEqual(b["folded"],0)
        self.assertEqual(sharp["poses"]["rest"]["parts"]["Body"]["folded"],0)
        self.assertEqual(sharp["poses"]["right elbow bent"]["parts"]["Body"]["folded"],0)
        out = deformation.compare(sharp,wide)
        self.assertIn(["left elbow bent","Body","folded_cm2"],[r[:3] for r in out["better"]])

    def test_open_seam(self):
        x = np.random.default_rng(1).random((12,3))
        class Part:
            pass
        a,b = Part(),Part()
        a.x,b.x = x,np.r_[x[::-1],x+5]
        (_,i,_,k),= deformation.rims([a,b])
        np.testing.assert_allclose(a.x[i],b.x[k])
        self.assertEqual(len(i),12)

    def test_clip_plays_the_turns(self):
        blob = character()
        out,when = deformation.range_clip(blob)
        rig = motion.Rig(out)
        clip = rig.clip("range-check")
        want = deformation.turned(rig,deformation.stress(rig)["left arm up"])
        world = rig.play(clip,np.array([when["left arm up"],when["left arm up"]+.5]))
        np.testing.assert_allclose(world["LeftHand"][0],want["LeftHand"],atol=1e-4)
        np.testing.assert_allclose(world["LeftHand"][1],rig.rest["LeftHand"],atol=1e-4)
        with self.assertRaisesRegex(ValueError,"already"):
            deformation.range_clip(out)


if __name__=="__main__":
    unittest.main()
