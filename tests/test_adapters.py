"""Which picture reaches which input of the 3D model, and which file comes back as what. No model is read."""
import itertools
import os
import tempfile
import unittest

import _load as L

A = L.load_misa()
VIEWS = ("front", "left", "back", "right")


def echo(graph):
    """A stand-in for a 3D model: says which pictures its inputs got."""
    return A.graph_views3d(graph)


class Adapters(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        A.PATHS.reset(self.tmp)
        A.ensure_dirs()
        self.models = {k: {"path": os.path.join(self.tmp, "models", "diffusion_models", k+".safetensors")}
                       for k in ("bg_removal", "dino", "pixal3d", "pixal3d_mv", "trellis2", "moge", "shape_vae", "texture_vae")}
        self.p3 = {"res": 1024, "texture": True, "texture_size": 2048, "faces": 20000, "bake": True, "remove_bg": True, "remesh": 768,
                   "engine": "pixal3d", "notes": [], "master": True}

    def graph(self, views, **p3):
        return A.build_graph3d(self.models, dict(self.p3, **p3), "front.png", 1, views=views)

    def test_all_orders_reach_the_same_inputs(self):
        for order in itertools.permutations(VIEWS):
            for bg in (True, False):
                self.assertEqual(echo(self.graph({v: v+".png" for v in order}, remove_bg=bg)), {v: v+".png" for v in VIEWS}, order)

    def test_a_missing_view_moves_no_other(self):
        for gone in VIEWS:
            views = {v: v+".png" for v in VIEWS if v != gone}
            self.assertEqual(echo(self.graph(views)), views)

    def test_models_for_one_picture_say_so(self):
        four = {v: v+".png" for v in VIEWS}
        self.assertEqual(echo(self.graph(four, engine="trellis2")), {"front": "front.png"})
        self.assertNotEqual(echo(self.graph(four, engine="trellis2")), four)       # so make_3d refuses to start
        for engine in ("trellis2", "pixal3d"):
            self.assertEqual(echo(self.graph(None, engine=engine, upscale="x4.pth")), {"front": "front.png"})

    def test_wrong_wiring_is_seen(self):
        g = self.graph({v: v+".png" for v in VIEWS})
        cond = g["6"]["inputs"]
        cond["left"], cond["right"] = cond["right"], cond["left"]
        self.assertEqual(echo(g)["left"], "right.png")
        g["6"]["inputs"].pop("back")
        self.assertNotIn("back", echo(g))
        two = self.graph({v: v+".png" for v in VIEWS})
        crop = two[two["6"]["inputs"]["left"][0]]["inputs"]
        crop["images"] = ["60", 0]                                              # the front's pixels under the left's mask
        with self.assertRaisesRegex(ValueError, "2 pictures"):
            echo(two)

    def test_sets_of_views(self):
        def files(**content):
            out = {}
            for v, data in content.items():
                out[v] = os.path.join(self.tmp, v+".png")
                with open(out[v], "wb") as f:
                    f.write(data)
            return out
        self.assertEqual(A.check_views3d(files(front=b"1", left=b"2", back=b"3", right=b"4")), [])
        self.assertEqual(A.check_views3d(files(front=b"1", left=b"2", right=b"4")), [])
        self.assertEqual(A.check_views3d(files(front=b"1", left=b"2", right=b"2")), [("left", "right")])      # said, not refused
        for bad, why in ((files(left=b"2", back=b"3"), "front view is missing"),
                         (files(front=b"1", rigth=b"2"), "unknown view: rigth"), (files(front=b"1"), "at least one more")):
            with self.assertRaisesRegex(ValueError, why):
                A.check_views3d(bad)

    def saved(self, name, triangles=1):
        import glb_tools        # tests/fake
        path = os.path.join(A.PATHS.outputs, name)
        glb_tools.make_glb(path, size=(.5, .8, .1*triangles))
        return {"3d": [{"filename": name, "subfolder": "", "type": "output"}]}

    def test_roles_of_the_results(self):
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "fake"))
        self.addCleanup(sys.path.pop, 0)
        game, dense = self.saved("hero_00001_.glb"), self.saved("hero_master_00001_.glb", 2)
        roles = lambda **nodes: A.reconstruction_outputs({"outputs": {k[1:]: v for k, v in nodes.items()}}, True)
        for entry in (dict(n40=game, n100=dense), dict(n100=dense, n40=game)):
            files, (master, count) = roles(**entry)
            self.assertEqual([os.path.basename(p) for p in files+[master]], ["hero_00001_.glb", "hero_master_00001_.glb"])
            self.assertGreater(count, 0)
        with self.assertRaisesRegex(RuntimeError, "exchanged"):
            roles(n40=dense, n100=game)
        with self.assertRaisesRegex(RuntimeError, "node 100"):
            roles(n40=game)
        with self.assertRaisesRegex(RuntimeError, "node 40"):
            roles(n100=dense)
        with self.assertRaisesRegex(RuntimeError, "same model"):
            roles(n40=game, n100=game)
        with self.assertRaisesRegex(RuntimeError, "same model"):             # the game model under the master's name
            roles(n40=self.saved("hero_00002_.glb", 3), n100=self.saved("hero_master_00002_.glb", 3))
        # A character that is itself called "master".
        roles(n40=self.saved("my_master_00001_.glb", 4), n100=self.saved("my_master_master_00001_.glb", 5))
        with open(os.path.join(A.PATHS.outputs, "hero_master_00001_.glb"), "r+b") as f:
            f.truncate(60)
        with self.assertRaisesRegex(RuntimeError, "Invalid dense"):
            roles(n40=game, n100=dense)


if __name__ == "__main__":
    unittest.main()
