import copy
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
    from tools import hair_locks, refine
    from tests.test_hair_sway import character, fake, head, tube


def hair(order=None, loose=False):
    """The ball with its tail, and a strand hanging down each side of the face. loose: also a clip that touches nothing."""
    v,f = head()
    for x in (-.1,.1):
        s = np.linspace(0,1,24)
        a,b = tube(np.column_stack((x+.02*np.sign(x)*s,1.44-(.2 if x<0 else .16)*s,.08+0*s)),np.linspace(.014,.003,24),8)
        near = np.array([np.linalg.norm(v-p,axis=1).argmin() for p in a[:8]])
        n = len(v)
        f = np.concatenate((f,b+n,[(near[k],n+k,n+(k+1)%8) for k in range(8)]))
        v = np.concatenate((v,a))
    if loose:
        a,b = tube([[0,1.2,.3],[0,1.21,.3],[0,1.22,.3]],[.01,.01,.01],8)
        f,v = np.concatenate((f,b+len(v))),np.concatenate((v,a))
    if order is not None:
        f = f[order]
    blob = fake.glb(v.astype("<f4"),np.tile(np.array([0,0,1],"<f4"),(len(v),1)),np.zeros((len(v),2),"<f4"),f.astype("<u4"),
                    np.zeros((8,8,3),np.uint8),rigged=True)
    model = refine.Model(blob)
    model.doc["nodes"][model.node]["name"] = "Hair"
    return model.encode()


@unittest.skipUnless(HAVE,"Requires SciPy")
class Locks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.blob = hair()
        cls.model = refine.Model(cls.blob,"Hair")
        cls.rows = hair_locks.locks(cls.model)
        cls.by = {r["name"]:r for r in cls.rows}

    def test_finds_the_tail_and_both_strands_and_names_them_by_place(self):
        self.assertEqual(sorted(self.by),["HairSideL1","HairSideR1","HairTail1"])
        self.assertGreater(self.by["HairSideR1"]["length_m"],self.by["HairSideL1"]["length_m"])
        for r in self.rows:
            self.assertTrue(r["attached"])
            self.assertGreater(r["line"][0][1],r["line"][-1][1])

    def test_a_head_without_loose_hair_has_no_locks(self):
        with self.assertRaises(ValueError):
            hair_locks.locks(refine.Model(character(False),"Hair"))

    def test_names_and_places_survive_another_triangle_order(self):
        n = len(self.model.faces)
        order = np.random.default_rng(3).permutation(n)
        other = {r["name"]:r for r in hair_locks.locks(refine.Model(hair(order),"Hair"))}
        self.assertEqual(sorted(other),sorted(self.by))
        for name,r in self.by.items():
            self.assertEqual(sorted(order[other[name]["triangles"]].tolist()),r["triangles"])
            np.testing.assert_allclose(other[name]["root"],r["root"],atol=1e-4)

    def test_check_sees_a_reversed_line_though_its_points_are_the_same(self):
        self.assertEqual(hair_locks.check(self.model,self.rows),[])
        rows = copy.deepcopy(self.rows)
        rows[0]["line"].reverse()
        self.assertIn("from tip to root",hair_locks.check(self.model,rows)[0])

    def test_check_sees_doubles_a_moved_root_and_a_lock_that_hangs_on_nothing(self):
        rows = copy.deepcopy(self.rows)
        problems = " ".join(hair_locks.check(self.model,rows+[rows[0]]))
        self.assertIn("used twice",problems)
        self.assertIn("shares triangles",problems)
        rows[1]["root"][1] += .1
        self.assertIn("mm from where the lock is attached",hair_locks.check(self.model,rows)[0])
        clip = refine.Model(hair(loose=True),"Hair")
        n = len(clip.faces)
        bit = dict(name="Clip",triangles=list(range(n-32,n)),line=[[0,1.22,.3],[0,1.2,.3]],root=[0,1.22,.3],attached=True)
        self.assertEqual(hair_locks.check(clip,[bit]),["Clip: hangs on nothing"])
        self.assertEqual(hair_locks.check(clip,[dict(bit,attached=False)]),[])

    def test_split_keeps_every_triangle_and_says_what_each_lock_is(self):
        m = refine.Model(self.blob,"Hair")
        hair_locks.split(m,self.rows,"Hair")
        blob = m.encode()
        total = 0
        for name in ("Hair",*self.by):
            part = refine.Model(blob,name)
            total += len(part.faces)
            if name in self.by:
                extra = part.doc["nodes"][part.node]["extras"]["hair_lock"]
                self.assertEqual(extra["root"],self.by[name]["root"])
                self.assertEqual(len(part.faces),len(self.by[name]["triangles"]))
        self.assertEqual(total,len(self.model.faces))

    def test_leaving_one_lock_out_changes_nothing_else(self):
        whole,less = refine.Model(self.blob,"Hair"),refine.Model(self.blob,"Hair")
        for m in (whole,less):
            hair_locks.split(m,self.rows,"Hair")
        hair_locks.without(less,["HairSideL1"])
        a,b = whole.encode(),less.encode()
        used = lambda m:{m.doc["nodes"][i].get("name") for n in m.doc["nodes"] for i in n.get("children",[])}|{
            m.doc["nodes"][i].get("name") for s in m.doc["scenes"] for i in s.get("nodes",[])}
        self.assertEqual(used(refine.Model(a,"Hair"))-used(refine.Model(b,"Hair")),{"HairSideL1"})
        for name in ("Hair","HairSideR1","HairTail1"):
            p,q = refine.Model(a,name),refine.Model(b,name)
            self.assertEqual(p.xyz.tobytes(),q.xyz.tobytes())
            self.assertEqual(p.faces.tobytes(),q.faces.tobytes())
        with self.assertRaises(ValueError):
            hair_locks.without(less,["Hair"])

    def test_command_line_round_trip_and_wrong_file(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d/"a.glb").write_bytes(self.blob)
            tool = [sys.executable,str(ROOT/"tools"/"hair_locks.py")]
            subprocess.run([*tool,str(d/"a.glb"),str(d/"out")],check=True,capture_output=True)
            plan = d/"out"/"locks.json"
            self.assertFalse(json.loads((d/"out"/"report.json").read_text())["visual_approval"])
            self.assertIn("fine",subprocess.run([*tool,"--check",str(plan),str(d/"a.glb")],check=True,capture_output=True,text=True).stdout)
            subprocess.run([*tool,str(d/"a.glb"),str(d/"again"),"--locks",str(plan)],check=True,capture_output=True)
            self.assertEqual((d/"out"/"locks-preview.glb").read_bytes(),(d/"again"/"locks-preview.glb").read_bytes())
            bad = subprocess.run([*tool,"--check",str(plan),str(d/"out"/"locks-preview.glb")],capture_output=True,text=True)
            self.assertIn("belong to another file",bad.stderr)


if __name__ == "__main__":
    unittest.main()
