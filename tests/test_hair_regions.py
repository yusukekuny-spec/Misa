"""Hair, what sits in it, and dark clothes, on a made-up figure. No real character involved."""
import importlib.util
import io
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
SKIN, HAIR, WHITE, GOLD = (226, 170, 140), (62, 52, 92), (225, 220, 215), (190, 140, 30)
if HAVE:
    from tools import hair_regions, hairstyle, refine
    spec = importlib.util.spec_from_file_location("face_asset", Path(__file__).parent/"fake"/"face_asset.py")
    fake = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fake)


def tube(radius, y, z=0., depth=1., n=48):
    a = np.linspace(0, 2*np.pi, n, endpoint=False)
    points = np.concatenate([np.column_stack((r*np.sin(a), 0*a+h, z_+depth*r*np.cos(a))) for r, h, z_ in zip(radius, y, np.broadcast_to(z, len(y)))])
    faces = [(i*n+k, i*n+(k+1) % n, (i+1)*n+k) for i in range(len(y)-1) for k in range(n)]
    faces += [(i*n+(k+1) % n, (i+1)*n+(k+1) % n, (i+1)*n+k) for i in range(len(y)-1) for k in range(n)]
    return points, np.array(faces)[:, ::-1]


def figure(cape=HAIR, ribbon=True, hair=HAIR, skin=SKIN):
    """A ball for a head with skin in front, hair elsewhere, a pony tail behind, a neck, and a cape that the tail rests on.
    Returns the model and what each triangle really is."""
    v, f = hairstyle.ball(6)
    centre = v[f].mean(1)
    parts, kinds, start = [(v*.11+MID, f)], [], 0
    kind = np.full(len(f), "hair", object)
    kind[(centre[:, 2] > .35) & (centre[:, 1] < .5)] = "skin"
    eyes = np.min([np.linalg.norm(centre-np.array([s, .1, 2.])/np.linalg.norm([s, .1, 2.]), axis=1) for s in (-.8, .8)], axis=0) < .13
    kind[eyes] = "eye"
    if ribbon:
        kind[(np.abs(centre[:, 0]-.75) < .07) & (centre[:, 1] > .2) & (centre[:, 2] < .2) & (centre[:, 2] > -.4)] = "ribbon"
    kinds.append(kind)
    y = np.linspace(1.42, .95, 40)
    tail = tube(np.interp(y, [.95, 1., 1.42], [.004, .035, .04]), y, -.13)
    neck = tube(np.full(9, .045), np.linspace(1.27, 1.12, 9))
    y = np.linspace(1.13, .8, 30)
    cloak = tube(np.interp(y, [.8, 1.1, 1.13], [.17, .1, .05]), y, 0, .62)
    legs = tube(np.full(12, .1), np.linspace(.8, .02, 12))
    for (p, t), name in ((tail, "hair"), (neck, "skin"), (cloak, "cape"), (legs, "white")):
        parts.append((p, t))
        kinds.append(np.full(len(t), name, object))
    kind = np.concatenate(kinds)
    offset = np.cumsum([0]+[len(p) for p, _ in parts[:-1]])
    xyz = np.concatenate([p for p, _ in parts])
    faces = np.concatenate([t+o for (_, t), o in zip(parts, offset)])
    names = ["hair", "skin", "eye", "ribbon", "cape", "white"]
    colours = [hair, skin, (30, 24, 40), GOLD, cape, WHITE]
    pixels = np.zeros((16, 96, 3), np.uint8)
    for i, c in enumerate(colours):
        pixels[:, i*16:i*16+16] = c
    # Corners are not shared between triangles, so every triangle has its own colour.
    corners = faces.ravel()
    uv = np.repeat([[(names.index(k)+.5)/6, .5] for k in kind], 3, axis=0)
    p = xyz[corners]
    n = np.repeat(np.cross(p[1::3]-p[::3], p[2::3]-p[::3]), 3, axis=0)
    n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1e-12)
    blob = fake.glb(p.astype("<f4"), n.astype("<f4"), uv.astype("<f4"), np.arange(len(p)).reshape(-1, 3).astype("<u4"), pixels, rigged=True)
    return refine.Model(blob), kind


@unittest.skipUnless(HAVE, "Requires SciPy")
class HairRegions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.kind = figure()
        cls.found, cls.report = hair_regions.regions(cls.model)

    def share(self, mask, kind, kinds=None):
        return mask[(self.kind if kinds is None else kinds) == kind].mean()

    def test_hair_is_found_and_a_cape_of_the_same_colour_is_left_alone(self):
        self.assertGreater(self.share(self.found["hair"], "hair"), .97)
        for other in ("cape", "white", "skin"):
            self.assertLess(self.share(self.found["hair"], other), .02, other)

    def test_a_ribbon_is_listed_and_moves_with_the_hair(self):
        self.assertGreater(self.share(self.found["accessory"], "ribbon"), .9)
        self.assertEqual(self.share(self.found["accessory"], "skin"), 0)
        plan, report = hair_regions.propose(self.model)
        self.assertTrue(set(plan["accessory"]) <= set(plan["parts"]["Hair"]))
        self.assertEqual(plan["source_sha256"], self.model.digest)
        self.assertEqual(report["triangles"]["accessory"], len(plan["accessory"]))
        refine.separate(refine.Model(self.model.encode()), dict(plan, source_sha256=refine.Model(self.model.encode()).digest))

    def test_dark_eyes_on_the_face_are_not_hair(self):
        self.assertLess(self.share(self.found["hair"], "eye"), .05)

    def test_hair_like_skin_is_refused(self):
        with self.assertRaisesRegex(ValueError, "same colour"):
            hair_regions.regions(figure(hair=(224, 172, 146))[0])

    def test_the_cut_takes_the_cheapest_border(self):
        s = hair_regions.Surface(self.model)
        x = s.centre[:, 1]
        yes, no = np.where(x < 1.2, 1., 0), np.where(x > 1.3, 1., 0)
        side = hair_regions.cut(s, yes, no, s.length)
        self.assertTrue(side[x > 1.32].mean() > .99 and side[x < 1.18].mean() < .01)

    def test_command_writes_plan_and_picture_once(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d/"a.glb").write_bytes(self.model.encode())
            call = [sys.executable, str(ROOT/"tools"/"hair_regions.py"), str(d/"a.glb"), str(d/"out")]
            self.assertEqual(subprocess.run(call, capture_output=True).returncode, 0)
            self.assertTrue((d/"out"/"regions.png").exists())
            self.assertIn("Hair", json.loads((d/"out"/"proposal.json").read_text())["parts"])
            again = subprocess.run(call, capture_output=True, text=True)
            self.assertNotEqual(again.returncode, 0)


if __name__ == "__main__":
    unittest.main()
