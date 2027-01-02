"""tools/assemble.py and tools/outfits.py on a small made-up character. Run: python3 tests/test_outfits.py"""
import sys
import importlib.util
import unittest
from pathlib import Path

if not all(importlib.util.find_spec(m) for m in ("numpy", "PIL", "scipy")):
    raise unittest.SkipTest("Requires NumPy, Pillow and SciPy")     # Misa's own Python has them, the system's may not

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tests.test_motion import person as figure  # noqa: E402
from tools import assemble, clipping, motion, outfits, refine  # noqa: E402
from tools.compose import body_name  # noqa: E402


def tube(radius, low, high, around=16, rows=9, centre=(0,0)):
    a = np.linspace(0,2*np.pi,around+1)
    y = np.linspace(low,high,rows)
    v = np.stack([np.column_stack((centre[0]+radius*np.sin(a),np.full(around+1,h),centre[1]+radius*np.cos(a))) for h in y]).reshape(-1,3)
    g = np.arange(len(v)).reshape(rows,-1)
    q = np.stack((g[:-1,:-1],g[:-1,1:],g[1:,1:],g[1:,:-1]),-1).reshape(-1,4)
    uv = np.column_stack((np.tile(a/a[-1],rows),np.repeat(np.linspace(0,1,rows),around+1)))
    return v,assemble.normals(v,q[:,[0,1,2]]),uv,np.r_[q[:,[0,1,2]],q[:,[0,2,3]]]


def paint(*rgb):
    return np.tile(np.array(rgb,"u1"),(8,8,1))


def character(shirt=(200,30,30), hair=.09, wide=1., source=None, sleeve=.02, tail=-.25, joints=None, hang="Hair_1"):
    """A trunk, a head with one face shape, a hanging tail and one garment."""
    c = assemble.Character(source or figure(),joints)
    c.bones("Hair_",[(0,1.6,-hair),(0,1.4,-hair-.02),(0,1.2,-hair-.03)],"Head")
    def rigid(bone, n):
        return c.weights({bone:1.},n)
    v,n,uv,f = tube(.10*wide,1.0,1.45)
    c.piece("Body",(v,n,uv,f),paint(220,170,130),rigid("Chest",len(v)))
    v,n,uv,f = tube(.08,1.5,1.7)
    smile = np.zeros(v.shape)
    smile[v[:,2]>.05,1] = .01
    c.piece("Face",(v,n,uv,f),paint(222,172,132),rigid("Head",len(v)),targets=[("smile",smile,np.zeros(v.shape))],role="face")
    v,n,uv,f = tube(.02,1.6+tail*2,1.6,centre=(0,-hair-.05))
    c.piece("Tail",(v,n,uv,f),paint(70,60,110),rigid(hang,len(v)),role="hair")
    v,n,uv,f = tube(.10*wide+sleeve,1.1,1.35)
    c.piece("Shirt",(v,n,uv,f),paint(*shirt),rigid("Chest",len(v)),role="garment")
    return c.encode()


class Pieces(unittest.TestCase):
    def test_file(self):
        blob = character()
        self.assertEqual(outfits.pieces(blob),{"Body":"body","Face":"face","Tail":"hair","Shirt":"garment"})
        m = refine.Model(blob,"Face")
        self.assertEqual(m.doc["meshes"][m.mesh]["extras"]["targetNames"],["smile"])
        world = {n["name"]:w for n,w in zip(m.doc["nodes"],outfits.globals_of(m.doc))}
        np.testing.assert_allclose(world["Hair_2"][:3,3],(0,1.4,-.11),atol=1e-6)
        names,_,rest,bind = outfits.skeleton(blob)
        np.testing.assert_allclose(rest@bind.transpose(0,2,1),np.tile(np.eye(4),(len(names),1,1)),atol=1e-5)

    def test_clips_follow_new_joints(self):
        old = figure()
        names = outfits.skeleton(old)[0]
        at = outfits.skeleton(old)[2][names.index("Hips"),:3,3]
        c = assemble.Character(old,{"Hips":at+[0,.1,0]})
        np.testing.assert_allclose(c.rest["Hips"][:3,3],at+[0,.1,0])
        for _,rows in c.clips:
            for bone,path,_,_,x in rows:
                if path=="translation":
                    self.assertEqual(bone,"Hips")
                    self.assertLess(np.abs(x[0]-c.rest["Hips"][:3,3]).max(),.2)

    def test_swing(self):
        c = assemble.Character(figure())
        c.bones("Hair_",[(0,1.6,-.1),(0,1.4,-.1),(0,1.2,-.1)],"Head")
        c.swing("walk-loop","Hair_1",[1,0,0],lambda t:20*np.sin(2*np.pi*t))
        v,n,uv,f = tube(.1,1.0,1.45)
        c.piece("Body",(v,n,uv,f),paint(1,2,3),c.weights({"Chest":1},len(v)))
        rig = motion.Rig(c.encode())
        clip = rig.clip("walk-loop")
        # The head follows the bending chest; what is left is the added turn, back is up for a negative one.
        world = rig.play(clip,np.array([0,.25,.5,.75,1.]))
        tip = [(np.linalg.inv(world["Head"][k])@world["Hair_2"][k])[:3,3]-(np.linalg.inv(world["Head"][0])@world["Hair_2"][0])[:3,3] for k in range(5)]
        self.assertAlmostEqual(np.linalg.norm(tip[1]),.4*np.sin(np.deg2rad(10)),delta=.002)
        self.assertAlmostEqual(tip[1][2],-tip[3][2],places=3)
        self.assertLess(np.linalg.norm(tip[4]),1e-6)

    def test_reject(self):
        c = assemble.Character(figure())
        v,n,uv,f = tube(.1,1,1.4)
        with self.assertRaisesRegex(ValueError,"without a bone"):
            c.piece("Body",(v,n,uv,f),paint(1,2,3),np.zeros((len(v),len(c.names))))
            c.encode()
        with self.assertRaisesRegex(ValueError,"Two pieces"):
            c.piece("Body",(v,n,uv,f),paint(1,2,3),c.weights({"Hips":1},len(v)))
        with self.assertRaisesRegex(ValueError,"No bone called Wing"):
            assemble.Character(figure(),{"Wing":(0,0,0)})

    def test_shared_normals(self):
        v,_,_,f = tube(.1,0,1)
        half = len(f)//2
        a,b = assemble.welded_normals(v,f[:half],(v,f[half:]))
        np.testing.assert_allclose(a,b,atol=1e-9)
        np.testing.assert_allclose(a[0],a[16],atol=1e-9)         # where the tube closes


class Swap(unittest.TestCase):
    def test_there_and_back(self):
        a,b = character(),character(shirt=(20,120,60))
        first = outfits.wear(a,a)
        worn = outfits.wear(a,b)
        self.assertEqual(outfits.untouched(a,worn),[])
        self.assertNotEqual(outfits.fingerprint(a)["Shirt"],outfits.fingerprint(worn)["Shirt"])
        self.assertEqual(outfits.fingerprint(worn)["Shirt"],outfits.fingerprint(b)["Shirt"])
        self.assertEqual(outfits.wear(worn,a),first)              # the very same file
        self.assertEqual(outfits.fingerprint(first),outfits.fingerprint(a))
        self.assertLess(abs(len(worn)-len(a)),2000)               # nothing left behind

    def test_hair_only(self):
        a,b = character(),character(shirt=(1,2,3),tail=-.1)
        worn = outfits.wear(a,b,("hair",))
        self.assertEqual(outfits.untouched(a,worn,("hair",)),[])
        self.assertNotEqual(outfits.fingerprint(a)["Tail"],outfits.fingerprint(worn)["Tail"])

    def test_other_skeleton(self):
        with self.assertRaisesRegex(ValueError,"rest pose at Hips|rest pose"):
            outfits.wear(character(),character(joints={"Hips":(0,1.0,0)}))
        self.assertIn("different bones",outfits.same_skeleton(character(),figure()))

    def test_table_names_the_clash(self):
        # The second one is tied to the hips: a bending chest pushes the shirt through it.
        rows = outfits.table({"slim":character(sleeve=.005),"wide":character(sleeve=.012)},{"free":character(),"tied":character(hang="Hips",tail=-.2)},limit=1.)
        self.assertEqual([(r["outfit"],r["hair"],r["compatible"]) for r in rows],
                         [("slim","free",True),("slim","tied",False),("wide","free",True),("wide","tied",False)])
        self.assertRegex(rows[3]["reason"],"Tail goes [0-9.]+ mm into Shirt in walk-loop")
        self.assertGreater(rows[3]["worst_mm"],rows[1]["worst_mm"])
        rows = outfits.table({"red":character()},{"through":figure()})
        self.assertFalse(rows[0]["compatible"])
        self.assertIn("different bones",rows[0]["reason"])


class Recorded(unittest.TestCase):
    """Poses from a running game instead of a clip."""
    def poses(self, blob, move):
        rig = motion.Rig(blob)
        frames = []
        for x in move:
            row = []
            for n in rig.names[::-1]:             # the engine has its own order
                m = rig.rest[n].copy()
                if n=="Hair_1":
                    m[:3,3] += x
                row += [*m[:3,0],*m[:3,1],*m[:3,2],*m[:3,3]]
            frames.append(row)
        return dict(fps=60,clip="walk-loop",bones=rig.names[::-1],frames=frames)

    def test_between_frames(self):
        blob = character(hair=.2)
        still = clipping.check(blob,"Tail","Shirt",None,poses=self.poses(blob,[(0,0,0)]*3))
        self.assertEqual(still["worst_mm"],0)
        # From behind the shirt to in front of it within one frame: both frames are clean.
        jump = clipping.check(blob,"Tail","Shirt",None,step=.02,poses=self.poses(blob,[(0,0,0),(0,0,.5)]))
        self.assertTrue(jump["only_between_frames"])
        self.assertGreater(jump["worst_mm"],1)

    def test_other_skeleton(self):
        blob = character()
        p = self.poses(blob,[(0,0,0)]*2)
        p["bones"][0] = "Wing"
        with self.assertRaisesRegex(ValueError,"another skeleton"):
            clipping.check(blob,"Tail","Shirt",None,poses=p)


class Fit(unittest.TestCase):
    def test_same_ease_on_a_wider_body(self):
        source,target = character(),character(wide=1.4)
        out,report = outfits.fit(target,source)
        r = report["Shirt"]
        self.assertEqual(r["points_inside"],0)
        self.assertAlmostEqual(r["ease_mm"]["median"],20,delta=2)
        self.assertGreater(r["stretch"]["median"],1)
        self.assertEqual(outfits.untouched(target,out,("garment",)),[])
        x = refine.Model(out,"Shirt").xyz
        self.assertAlmostEqual(float(np.hypot(x[:,0],x[:,2]).mean()),.16,delta=.004)

    def test_carry_follows_a_turned_body(self):
        v,_,_,f = tube(.1,0,1)
        cloth = v*[1.2,1,1.2]
        turn = np.array([[0,0,1.],[0,1,0],[-1,0,0]])
        moved,_,_ = outfits.carry(cloth,v,f,v@turn.T+[1,2,3])
        np.testing.assert_allclose(moved,cloth@turn.T+[1,2,3],atol=2e-3)
        with self.assertRaisesRegex(ValueError,"same points"):
            outfits.carry(cloth,v,f,v[:-1])


if __name__=="__main__":
    unittest.main()
