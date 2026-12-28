"""Offline comparison of one engine's INT8 and BF16 benchmark.json rows.

Use python tools/precision_pairs.py benchmark.json --engine trellis2.
Deltas are BF16 minus INT8. The report describes stored weights and measured
costs, not inference arithmetic or visual quality. No assets are read.
"""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median


METRICS = ("seconds", "wall_seconds", "peak_vram_mb", "master_triangles", "triangles")


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _validate(row, engine, precision, seed):
    variant = f"{engine}:{precision}"
    actual = "pixal3d_mv" if engine == "pixal3d" else engine
    views = ["back", "front", "left", "right"] if engine == "pixal3d" else ["front"]
    if (row["ok"] is not True or row["variant"] != variant or row["engine"] != actual
            or row["precision"] != precision or type(row["seed"]) is not int
            or row["seed"] != seed or sorted(row["views"]) != views
            or not re.fullmatch(f"bench_{engine}_{precision}_{seed}_[0-9]+", row["asset"])):
        raise ValueError("failed or mismatched benchmark row")
    for field in ("weights", "misa", "comfyui"):
        if not isinstance(row[field], str) or not row[field].strip():
            raise ValueError("missing weights or software version")
    for role in ("raw", "master", "export"):
        if not re.fullmatch("[0-9a-f]{64}", row[role + "_sha256"]):
            raise ValueError("invalid artifact digest")
    if (type(row["bake"]) is not bool or not _positive(row["seconds"])
            or not _positive(row["wall_seconds"]) or any(
                type(row[k]) is not int or row[k] <= 0 for k in ("master_triangles", "triangles"))):
        raise ValueError("invalid benchmark measurement")
    memory = row["memory"]
    if (not memory["device"] or not _positive(memory["total_mib"])
            or memory["source"] != "ComfyUI system_stats" or not _positive(memory["interval_s"])):
        raise ValueError("unverified memory device or sampling configuration")
    peak = row["peak_vram_mb"]
    if peak is not None and (not _positive(peak) or peak > memory["total_mib"]
                             or type(memory["samples"]) is not int or memory["samples"] < 1):
        raise ValueError("invalid peak VRAM measurement")
    return (row["misa"], row["comfyui"], row["bake"], memory["device"],
            memory["total_mib"], memory["interval_s"])


def compare(report, engine):
    """Require every planned seed for the selected engine in a single campaign."""
    try:
        return _compare(report, engine)
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("malformed or incomplete benchmark report") from exc


def _compare(report, engine):
    plan, rows = report["plan"], report["results"]
    seeds = plan["seeds"]
    variants = plan["variants"]
    if (engine not in ("pixal3d", "trellis2") or plan["schema"] != 1
            or len(variants) != len(set(variants))
            or not {engine+":int8", engine+":bf16"} <= set(variants)
            or not seeds or len(set(seeds)) != len(seeds)
            or any(type(s) is not int or not 0 <= s <= 2147483647 for s in seeds)):
        raise ValueError("expected both precisions and unique planned seeds")
    if (set(plan["views"]) != {"front", "left", "back", "right"}
            or len(set(plan["views"].values())) != 4
            or any(not re.fullmatch("[0-9a-f]{64}", h)
                   for h in [plan["code"], *plan["views"].values()])):
        raise ValueError("invalid campaign provenance")
    if (not _positive(plan["height"]) or not .01 <= plan["height"] <= 1000
            or plan["resolution"] not in (512,1024,1536,2048)
            or plan["texture"] not in (512,1024,2048,4096)
            or type(plan["faces"]) is not int or not 500 <= plan["faces"] <= 2000000):
        raise ValueError("invalid campaign settings")
    expected = {v.replace(":", "_")+"_"+str(s) for v in variants for s in seeds}
    if set(rows) - expected:
        raise ValueError("unplanned benchmark rows")
    setups, weights, pairs = set(), {}, []
    for seed in seeds:
        pair = {"seed": seed}
        for precision in ("int8", "bf16"):
            row = rows[f"{engine}_{precision}_{seed}"]
            setups.add(_validate(row, engine, precision, seed))
            if weights.setdefault(precision, row["weights"]) != row["weights"]:
                raise ValueError("changed weights within a precision")
            pair[precision] = {k: row[k] for k in METRICS}
        pair["delta"] = {k: None if None in (pair["bf16"][k], pair["int8"][k])
                         else pair["bf16"][k] - pair["int8"][k] for k in METRICS}
        pairs.append(pair)
    if len(setups) != 1 or weights["int8"] == weights["bf16"]:
        raise ValueError("inconsistent environment, bake or model assignment")
    deltas = {k: [p["delta"][k] for p in pairs] for k in METRICS}
    return dict(engine=engine, direction="bf16 - int8", pairs=pairs,
                median_paired_delta={k: median(values) if None not in values else None
                                     for k, values in deltas.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--engine", choices=("trellis2","pixal3d"), required=True)
    args = parser.parse_args()
    try:
        result = compare(json.loads(args.report.read_text(encoding="utf8")), args.engine)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
