import json
import unittest

from tools.precision_pairs import compare


def campaign(engine="trellis2"):
    views = {k: str(i)*64 for i,k in enumerate(("front", "back", "left", "right"))}
    plan = dict(schema=1, code="f"*64, seeds=[3,1,2], views=views, height=1.7,
                resolution=1536, faces=60000, texture=2048,
                variants=[engine+":bf16", engine+":int8"])
    rows = {}
    for precision, times in (("int8",[1,10,100]), ("bf16",[2,90,105])):
        for seed, seconds in zip(plan["seeds"], times):
            key = f"{engine}_{precision}_{seed}"
            rows[key] = dict(ok=True, variant=engine+":"+precision, seed=seed,
                engine="pixal3d_mv" if engine=="pixal3d" else engine,
                views=list(views) if engine=="pixal3d" else ["front"],
                asset="bench_"+key+"_111", weights="private_"+precision,
                precision=precision, misa="0.2", comfyui="0.48.0", bake=True,
                master_sha256="a"*64, raw_sha256="b"*64, export_sha256="c"*64,
                master_triangles=1000+seed, triangles=500, seconds=seconds,
                wall_seconds=seconds+2, peak_vram_mb=1000 if precision=="int8" else 1500,
                memory=dict(device="private_GPU", source="ComfyUI system_stats",
                            interval_s=1, samples=2, total_mib=8192))
    return dict(plan=plan, results=rows)


class PrecisionPairs(unittest.TestCase):
    def test_median_of_paired_differences(self):
        for engine in ("trellis2","pixal3d"):
            report = campaign(engine)
            report["summary"] = {"untrusted": "ignored"}
            result = compare(report,engine)
            self.assertEqual(result["median_paired_delta"], dict(seconds=5,wall_seconds=5,
                             peak_vram_mb=500,master_triangles=0,triangles=0))
            self.assertEqual([p["seed"] for p in result["pairs"]], [3,1,2])
            self.assertEqual(result["pairs"][1]["bf16"]["master_triangles"],1001)
            self.assertNotIn("private",json.dumps(result))

    def test_missing_peak_is_not_zero(self):
        report = campaign()
        report["results"]["trellis2_int8_1"]["peak_vram_mb"] = None
        result = compare(report,"trellis2")
        self.assertIsNone(result["median_paired_delta"]["peak_vram_mb"])
        self.assertIsNone(result["pairs"][1]["delta"]["peak_vram_mb"])

    def test_bad_pair(self):
        for change in (dict(precision="int8"),dict(seed=2),dict(bake=False),dict(misa="0.1"),
                       dict(engine="pixal3d_mv"),dict(ok=False),dict(weights="changed"),
                       dict(views=["left"]),dict(seconds=float("nan")),dict(triangles=-1),
                       dict(peak_vram_mb=9000),dict(master_sha256=""),dict(asset="other")):
            report = campaign()
            report["results"]["trellis2_bf16_1"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare(report,"trellis2")

    def test_device_and_plan(self):
        for case in range(5):
            report = campaign()
            if case == 0:
                del report["results"]["trellis2_int8_1"]
            elif case == 1:
                report["plan"]["seeds"].append(1)
            elif case == 2:
                report["plan"]["variants"].pop()
            elif case == 3:
                report["results"]["trellis2_int8_1"]["memory"]["device"] = "CPU"
            else:
                report["results"]["trellis2_bf16_99"] = {}
            with self.assertRaises(ValueError):
                compare(report,"trellis2")
