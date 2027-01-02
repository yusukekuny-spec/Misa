"""tools/pools.py with drawn pictures. Run: python3 -m unittest tests.test_pools"""
import subprocess
import sys
import tempfile
import importlib.util
import unittest
from pathlib import Path

if not all(importlib.util.find_spec(m) for m in ("numpy", "PIL", "scipy")):
    raise unittest.SkipTest("Requires NumPy, Pillow and SciPy")     # Misa's own Python has them, the system's may not

import numpy as np
from PIL import Image, ImageDraw

from tools import pools


def drawing(path, seed, mirror=False, crop=False):
    r = np.random.default_rng(seed)
    im = Image.new("RGB",(240,400),(210,210,210))
    d = ImageDraw.Draw(im)
    d.ellipse((80,20,160,110),fill=tuple(int(x) for x in r.integers(20,190,3)))
    for _ in range(14):
        x,y = r.integers(60,150),r.integers(90,330)
        w,h = r.integers(12,60,2)
        d.rectangle((x,y,x+w,y+h),fill=tuple(int(x) for x in r.integers(0,190,3)))
    if mirror:
        im = im.transpose(0)
    if crop:
        im = im.crop((30,10,210,260))
    im.save(path)
    return path


class Pools(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.doc = pools.fresh()

    def add(self, name, seed, family, pool, uses=("evaluation",), parents=(), **kind):
        return pools.add(self.doc,self.root,drawing(self.root/(name+".png"),seed,**kind),name,family,pool,"me",uses,parents)

    def model(self, text):
        p = self.root/(text+".glb")
        p.write_text(text)
        return p

    def test_a_copy_cannot_change_pools(self):
        self.add("front",1,"hero","development")
        for kind in ({},dict(mirror=True),dict(crop=True)):
            with self.subTest(**kind), self.assertRaisesRegex(ValueError,"looks like front|already in"):
                self.add("secret"+str(len(kind))+str(kind.get("crop")),1,"other","final",**kind)
        with self.assertRaisesRegex(ValueError,"another pool"):
            self.add("late",2,"hero","final")
        self.add("fresh",3,"other","final")

    def test_rights_follow_the_parents(self):
        self.add("a",1,"hero","development",("evaluation","fitting"))
        with self.assertRaisesRegex(ValueError,"more than"):
            self.add("b",2,"hero","development",("training",),("a",))
        self.add("c",3,"hero","development",("fitting",),("a",))
        self.add("d",4,"hero","development",("fitting",),("c",))
        self.add("n",5,"unknown","development",())
        self.assertEqual(set(pools.eligible(self.doc,"fitting")),{"a","c","d"})
        self.assertEqual(pools.eligible(self.doc,"training"),{})
        self.assertIn("n: no use is allowed yet",pools.check(self.doc,self.root)["problems"])
        self.assertEqual(pools.withdraw(self.doc,"a"),["a","c","d"])
        self.assertEqual(pools.eligible(self.doc,"fitting"),{})

    def test_final_pool_judges_one_model(self):
        self.add("a",1,"hero","development",("training",))
        self.add("f",2,"other","final",("evaluation","training"))
        self.assertEqual(set(pools.eligible(self.doc,"training")),{"a"})
        one,two = self.model("one"),self.model("two")
        row = pools.open_final(self.doc,self.root,one,"reviewer")
        self.assertEqual(row["pictures"],["f"])
        self.assertIs(pools.open_final(self.doc,self.root,one,"reviewer"),row)
        with self.assertRaisesRegex(ValueError,"already judged"):
            pools.open_final(self.doc,self.root,two,"reviewer")
        self.assertEqual(pools.changed(self.doc,one),["f"])
        with self.assertRaisesRegex(ValueError,"no unused"):
            pools.open_final(self.doc,self.root,two,"reviewer")
        self.add("g",9,"third","final")
        self.assertEqual(pools.open_final(self.doc,self.root,two,"reviewer")["pictures"],["g"])

    def test_changed_file_and_command_line(self):
        drawing(self.root/"x.png",1)
        call = lambda *a: subprocess.run([sys.executable,str(Path(pools.__file__)),str(self.root/"ledger.json"),*a],capture_output=True,text=True)
        r = call("add",str(self.root/"x.png"),"--id","x","--family","h","--pool","final","--creator","me","--uses","evaluation")
        self.assertEqual(r.returncode,0,r.stderr)
        self.assertEqual(call("check").returncode,0)
        drawing(self.root/"x.png",2)
        r = call("check")
        self.assertEqual(r.returncode,1)
        self.assertIn("was changed",r.stdout)


if __name__=="__main__":
    unittest.main()
