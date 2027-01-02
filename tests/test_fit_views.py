"""tools/fit_views.py on a made-up head with known mistakes. Run: python3 -m unittest tests.test_fit_views"""
import io
import importlib.util
import unittest

if not all(importlib.util.find_spec(m) for m in ("numpy", "PIL", "scipy")):
    raise unittest.SkipTest("Requires NumPy, Pillow and SciPy")     # Misa's own Python has them, the system's may not

import numpy as np
from PIL import Image

from tests.test_outfits import figure, paint
from tools import assemble, calibrate_views as cal, fit_views as fit, refine

EYE = .032


def head(wrong=None):
    """An egg with a nose, lips and a chin on the made-up skeleton."""
    c = assemble.Character(figure())
    centre = c.rest["Head"][:3,3]+[0,.09,.01]
    for n,s in (("LeftEye",1),("RightEye",-1)):
        m = np.eye(4)
        m[:3,3] = centre+[s*EYE,.01,.085]
        c.bone(n,m,"Head")
    a,b = np.meshgrid(np.linspace(0,2*np.pi,121),np.linspace(.02,np.pi-.02,121))
    v = np.stack((np.sin(b)*np.sin(a)*.075,np.cos(b)*.115,np.sin(b)*np.cos(a)*.095),-1).reshape(-1,3)
    front = np.exp(-(v[:,0]/.012)**2)*(v[:,2]>0)
    v[:,2] += front*(.022*np.exp(-((v[:,1]+.03)/.013)**2)+.006*np.exp(-((v[:,1]+.056)/.006)**2)+.006*np.exp(-((v[:,1]+.07)/.006)**2)+.008*np.exp(-((v[:,1]+.092)/.01)**2))
    v += centre
    g = np.arange(121*121).reshape(121,121)
    q = np.stack((g[:-1,:-1],g[1:,:-1],g[1:,1:],g[:-1,1:]),-1).reshape(-1,4)
    f = np.r_[q[:,[0,1,2]],q[:,[0,2,3]]]
    eyes = [c.rest[n][:3,3] for n in ("LeftEye","RightEye")]
    if wrong is not None:
        v = v+np.tensordot(wrong,fit.fields(v,*eyes),1)
    c.piece("Face",(v,assemble.normals(v,f),np.random.default_rng(0).random((len(v),2)),f),paint(217,176,133),c.weights({"Head":1.},len(v)),role="face")
    return c.encode()


def picture(blob, camera, size=(420,420)):
    m = refine.Model(blob,"Face")
    mask = cal.silhouette(cal.project(m.xyz.astype(float),camera),m.faces,size)
    im = np.where(mask[...,None],np.array([217,176,133],"u1"),np.array([210,210,210],"u1")).astype("u1")
    out = io.BytesIO()
    Image.fromarray(im).save(out,"PNG")
    return out.getvalue()


def cameras(blob):
    c = refine.Model(blob,"Face").xyz.astype(float).mean(0)
    s = 1400
    side = lambda a: np.array([[s*np.cos(a),0,-s*np.sin(a),0],[0,-s,0,0],[0,0,0,1.]])
    out = {}
    for n,a in (("front",0),("left",np.pi/2),("right",-np.pi/2)):
        p = side(a)
        p[:2,3] = 210-p[:2,:3]@c
        out[n] = p
    return out


class Views(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.good = head()
        cls.cameras = cameras(cls.good)
        cls.pictures = {n:picture(cls.good,p) for n,p in cls.cameras.items()}

    def views(self, judge="right"):
        return [(n,self.pictures[n],p,"judge" if n==judge else "fit") for n,p in self.cameras.items()]

    def test_wrong_head_is_repaired_and_unseen_side_agrees(self):
        wrong = np.array([0,0,-.003,0,-.005,0,-.002,0])
        blob = head(wrong)
        out,report = fit.run(blob,self.views())
        self.assertTrue(report["accepted"],report["problems"])
        seen = report["views"]["right"]
        self.assertEqual(seen["use"],"judge")
        self.assertGreater(seen["before_mm"]["nose"],1.7*seen["after_mm"]["nose"])
        self.assertLess(max(seen["after_mm"].values()),1)
        truth,old,new = (refine.Model(b,"Face") for b in (self.good,blob,out))
        self.assertLess(np.linalg.norm(new.xyz-truth.xyz,axis=1).max(),.65*np.linalg.norm(old.xyz-truth.xyz,axis=1).max())
        np.testing.assert_array_equal(old.faces,new.faces)
        eyes = [np.array(x["translation"]) for x in old.doc["nodes"] if x.get("name")=="LeftEye"]
        self.assertTrue(eyes)
        self.assertFalse(report["visual_approval"])

    def test_good_head_stays(self):
        out,report = fit.run(self.good,self.views())
        self.assertIsNone(out)
        self.assertIn("no gain in the pictures that were kept back",report["problems"])

    def test_eyes_and_neck_are_held(self):
        left,right = np.array([.03,1.6,.1]),np.array([-.03,1.6,.1])
        x = np.array([left,right,[0,1.6-.06*2.5,.05]])
        self.assertLess(np.abs(fit.fields(x,left,right)).max(),1e-3)

    def test_refusals(self):
        v = self.views()
        with self.assertRaisesRegex(ValueError,"at least one of each"):
            fit.run(self.good,[(n,p,c,"fit") for n,p,c,_ in v])
        v[2] = (v[2][0],v[1][1],*v[2][2:])
        with self.assertRaisesRegex(ValueError,"twice"):
            fit.run(self.good,v)


if __name__=="__main__":
    unittest.main()
