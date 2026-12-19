"""The character preset: FIGURES_SCRIPT's shape check on drawn pictures (this Python's Pillow), the preset only
filling values still at their defaults, and a REAL Misa process making a character with the fake tools."""
import importlib.util, json, os, shutil, subprocess, sys, tempfile, unittest
import _load as L

A = L.load_misa()
HAVE_PIL = importlib.util.find_spec("PIL") is not None


def draw(path, kind, bg=(255, 255, 255, 255)):
    from PIL import Image, ImageDraw
    im = Image.new("RGBA", (400, 600), bg)
    d = ImageDraw.Draw(im)
    c = (90, 60, 40, 255)
    if kind in ("character", "robed"):
        d.ellipse((170, 40, 230, 110), fill=c)             # head
        d.rectangle((192, 108, 208, 125), fill=c)          # neck
        d.rectangle((140, 125, 260, 330), fill=c)          # body + shoulders
        d.rectangle((105, 130, 140, 310), fill=c)          # arms
        d.rectangle((260, 130, 295, 310), fill=c)
        if kind == "character":
            d.rectangle((150, 330, 192, 560), fill=c)      # two legs with a gap
            d.rectangle((208, 330, 250, 560), fill=c)
        else:
            d.polygon([(140, 330), (260, 330), (290, 560), (110, 560)], fill=c)   # a robe to the floor
    elif kind == "crate":
        d.rectangle((80, 180, 320, 420), fill=c)
    elif kind == "sword":
        d.polygon([(190, 40), (200, 20), (210, 40)], fill=c)
        d.rectangle((190, 40, 210, 430), fill=c)           # blade
        d.rectangle((140, 430, 260, 450), fill=c)          # guard
        d.rectangle((193, 450, 207, 540), fill=c)          # grip
    elif kind == "bottle":
        d.rectangle((180, 40, 220, 70), fill=c)            # cap
        d.rectangle((182, 70, 218, 160), fill=c)           # neck
        d.polygon([(182, 160), (218, 160), (280, 230), (120, 230)], fill=c)
        d.rectangle((120, 230, 280, 560), fill=c)          # body
    elif kind == "tree":
        d.ellipse((60, 40, 340, 360), fill=(40, 120, 40, 255))
        d.rectangle((180, 350, 220, 560), fill=c)
    im.save(path)


@unittest.skipUnless(HAVE_PIL, "Pillow is not installed for this Python")
class Shapes(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def shape(self, kind, bg=(255, 255, 255, 255)):
        p = os.path.join(self.tmp, kind + ".png")
        draw(p, kind, bg)
        r = subprocess.run([sys.executable, "-I", "-c", A.FIGURES_SCRIPT, p], capture_output=True, text=True, timeout=60)
        line = [x for x in r.stdout.splitlines() if x.startswith("MISA_FIGURES ")]
        self.assertTrue(line, r.stdout + r.stderr)
        res = json.loads(line[0].split(" ", 1)[1])
        self.assertEqual(len(res["shapes"]), 1, res)
        return res["shapes"][0]

    def test_characters_are_found(self):
        for kind in ("character", "robed"):
            sh = self.shape(kind)
            self.assertTrue(A.looks_like_character(sh), (kind, sh))
        sh = self.shape("character", bg=(0, 0, 0, 0))                     # transparent background
        self.assertTrue(sh["legs"] and A.looks_like_character(sh), sh)

    def test_objects_are_not_characters(self):
        for kind in ("crate", "sword", "bottle", "tree"):
            sh = self.shape(kind)
            self.assertFalse(A.looks_like_character(sh), (kind, sh))


class Preset(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        A.PATHS.reset(self.tmp)
        A.ensure_dirs()
        A.RT.overrides = {}

    def tearDown(self):
        A.RT.overrides = {}
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_hand_set_and_command_line_values_win(self):
        s = A.Settings()
        self.assertEqual(A.character_preset(s), A.CHARACTER_PRESET)
        s["faces_3d"] = 30000
        A.RT.overrides = {"size_m": "2.4"}
        self.assertEqual(A.character_preset(s), {"size_axis_3d": "height"})

    def test_kind_setting_and_flag_skip_the_look(self):
        s = A.Settings()
        s["kind_3d"] = "object"
        self.assertEqual(A.asset_kind(s, "/nonexistent.png"), ("object", False))
        A.RT.overrides = {"kind_3d": "character"}
        self.assertEqual(A.asset_kind(s, "/nonexistent.png"), ("character", False))

    def test_character_remesh_only_at_1024_and_up(self):
        s = A.Settings()
        A.RT.overrides = {"character_3d": True}
        self.assertEqual(A.compute_plan3d(s, {}, {"free_mb": 23000})["remesh"], 1024)
        self.assertEqual(A.compute_plan3d(s, {}, {"free_mb": 8000})["remesh"], 512)
        A.RT.overrides = {}
        self.assertEqual(A.compute_plan3d(s, {}, {"free_mb": 23000})["remesh"], 768)

    def test_graph_carries_the_remesh(self):
        L.write_3d_set(A.PATHS.models)
        models, _ = A.models_3d(A.Settings())
        A.RT.overrides = {"character_3d": True}
        p3 = A.compute_plan3d(A.Settings(), {}, {"free_mb": 23000})
        g = A.build_graph3d(models, p3, "x.png", 1)
        self.assertEqual(g["30"]["inputs"]["resolution"], 1024)


class Upscale(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        A.PATHS.reset(self.tmp)
        A.ensure_dirs()
        A.RT.overrides = {}

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def look(self, tall, side):
        return {"width": side, "height": side, "shapes": [{"height_px": tall}]}

    def test_only_small_subjects_and_only_with_the_upscaler(self):
        self.assertIsNone(A.upscale_for_3d(self.look(400, 600)))                 # no upscale model yet
        L.write_st(os.path.join(A.PATHS.models, "upscale_models", "RealESRGAN_x4plus.safetensors"),
                   {"model.0.weight": ("F32", [64, 3, 3, 3])})
        self.assertEqual(A.upscale_for_3d(self.look(400, 600)), "RealESRGAN_x4plus.safetensors")
        self.assertIsNone(A.upscale_for_3d(self.look(1200, 1400)))              # big enough already
        self.assertIsNone(A.upscale_for_3d(self.look(500, 3000)))               # small subject, huge picture
        self.assertIsNone(A.upscale_for_3d(self.look(400, 600), views={"front": "a.png"}))
        self.assertIsNone(A.upscale_for_3d({}))

    def test_graph_feeds_the_upscaled_picture_to_cut_out_and_crop(self):
        L.write_3d_set(A.PATHS.models)
        models, _ = A.models_3d(A.Settings())
        p3 = dict(A.compute_plan3d(A.Settings(), {}, {"free_mb": 23000}), upscale="RealESRGAN_x4plus.safetensors")
        g = A.build_graph3d(models, p3, "x.png", 1)
        self.assertEqual(g["46"]["inputs"]["image"], ["1", 0])
        self.assertEqual(g["3"]["inputs"]["image"], ["46", 0])
        self.assertEqual(g["4"]["inputs"]["images"], ["46", 0])
        self.assertEqual(A.graph_problems(g), [])
        g = A.build_graph3d(models, dict(p3, remove_bg=False), "x.png", 1)   # the alpha mask has the old size
        self.assertNotIn("46", g)


if __name__ == "__main__":
    unittest.main()
