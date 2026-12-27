"""Compare installed reconstruction models using one PNG kit. Dry run unless --execute.

Example from the installation folder:
python3 tools/benchmark_characters.py kit.zip results --size-m 1.7 --seeds 41 42 43 \
    --variants pixal3d:int8 trellis2:int8 trellis2:bf16 --execute

Repeat the command to resume. Keep results and logs private. Pixal3D receives all
kit views and TRELLIS.2 receives only the front. Scores from different view counts
measure end-to-end workflows. Compare precision within a single engine and view set.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import runpy
import statistics
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
pictures = runpy.run_path(str(Path(__file__).with_name("reference_profile.py")))["pictures"]
VARIANTS = tuple(f"{e}:{p}" for e in ("pixal3d", "trellis2") for p in ("int8", "bf16"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def plan(args):
    if not .01 <= args.size_m <= 1000:
        raise ValueError("Invalid height")
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= s <= 2147483647 for s in args.seeds):
        raise ValueError("Use distinct seeds in the range 0 through 2147483647")
    if len(set(args.variants)) != len(args.variants):
        raise ValueError("Duplicate variant")
    views = pictures(args.source)
    if len(views) != 4:
        raise ValueError("Expected front, left, back and right PNGs in one folder or ZIP")
    hashes = {k: hashlib.sha256(v).hexdigest() for k, v in views.items()}
    if len(set(hashes.values())) != 4 or any(not b.startswith(b"\x89PNG\r\n\x1a\n") for b in views.values()):
        raise ValueError("Use four distinct PNG images")
    return dict(schema=1, views=hashes, seeds=args.seeds, variants=args.variants, height=args.size_m,
                resolution=args.res, texture=args.texture_size, faces=args.faces, code=digest(ROOT/"misa.py"))


def command(source, campaign, variant, seed):
    engine, precision = variant.split(":")
    name = f"bench_{engine}_{precision}_{seed}"
    return [str(ROOT/"misa.sh"), "--make3d", str(source), "--name", name, "--kind", "character",
            "--engine3d", engine, "--precision", precision, "--seed", str(seed), "--master",
            "--size-m", str(campaign["height"]), "--res", str(campaign["resolution"]),
            "--faces", str(campaign["faces"]), "--texture-size", str(campaign["texture"]),
            "--no-rig", "--jsonl"]


def inspect(root, aid, campaign, variant, seed):
    engine, precision = variant.split(":")
    if not isinstance(aid, str) or not re.fullmatch(f"bench_{engine}_{precision}_{seed}_[0-9]+", aid):
        raise ValueError("Unexpected asset ID")
    base = root/"assets"/aid
    spec = json.loads((base/"spec.json").read_text(encoding="utf8"))
    qa = json.loads((base/"qa.json").read_text(encoding="utf8"))
    g = spec["generate"]
    actual = "pixal3d_mv" if engine == "pixal3d" else engine
    expected = campaign["views"] if engine == "pixal3d" else {"front": campaign["views"]["front"]}
    if spec["id"] != aid or spec["kind"] != "character" or spec["seed"] != seed:
        raise ValueError("Asset or seed mismatch")
    if g["engine"] != actual or spec["engine"] != actual or g["precision"] != precision:
        raise ValueError("Engine or precision changed")
    if spec["view_sha256"] != expected or set(spec["views"]) != set(expected):
        raise ValueError("Input view hashes differ from plan")
    for view, sha in expected.items():
        if digest(base/"reference"/Path(spec["views"][view]).name) != sha:
            raise ValueError("Changed input " + view)
    if (g["res"], g["texture_size"], g["faces"], spec["size_m"]) != (
            campaign["resolution"], campaign["texture"], campaign["faces"], campaign["height"]):
        raise ValueError("Settings differ from plan, possibly due to memory fallback")
    if qa["asset"] != aid or qa["verdict"] not in ("pass", "pass with notes") or qa.get("fails"):
        raise ValueError("Asset QA failed")
    if not qa.get("godot", {}).get("ok") or not qa.get("blender", {}).get("finished"):
        raise ValueError("Missing Blender or Godot verification")
    artifacts = {"raw": (base/"raw"/(aid+"_raw.glb"), spec["raw_sha256"]),
                 "master": (base/"raw"/(aid+"_master.glb"), spec["master_sha256"]),
                 "export": (base/"exports"/(aid+".glb"), qa["export_sha256"])}
    for role, (path, sha) in artifacts.items():
        if not path.stat().st_size or digest(path) != sha:
            raise ValueError("Invalid artifact " + role)
    if spec["master_triangles"] <= 0 or not math.isfinite(g["seconds"]) or g["seconds"] < 0:
        raise ValueError("Invalid master or timing")
    return dict(asset=aid, engine=actual, precision=precision, seed=seed, views=list(expected),
                weights=g["weights"], misa=spec["misa"], comfyui=spec["comfyui"],
                raw_sha256=spec["raw_sha256"], master_sha256=spec["master_sha256"],
                export_sha256=qa["export_sha256"], master_triangles=spec["master_triangles"],
                triangles=qa["export"]["triangles"], seconds=g["seconds"], bake=g.get("bake"),
                peak_vram_mb=g.get("peak_vram_mb"), memory=g.get("memory"), warnings=qa.get("warnings", []))


def save(path, report):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    os.replace(tmp, path)


def launch(cmd, log):
    start = time.monotonic()
    with log.open("ab") as out:
        result = subprocess.run(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=out)
        out.write(result.stdout)
    lines = result.stdout.splitlines()
    row = json.loads(lines[-1]) if lines else {}
    if result.returncode or row.get("event") != "result" or not row.get("ok"):
        raise ValueError(f"Misa exited {result.returncode}. See {log.name}")
    return row["asset"], round(time.monotonic() - start, 3)


def run(args, campaign):
    directory = args.output
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory/"benchmark.json"
    data = dict(plan=campaign, results={}, summary={})
    if path.exists():
        data = json.loads(path.read_text(encoding="utf8"))
        if data["plan"] != campaign:
            raise ValueError("Changed plan or source code. Choose a fresh output folder.")
    elif any(directory.iterdir()):
        raise ValueError("Choose an empty output folder")
    save(path, data)
    results = data["results"]
    for seed in campaign["seeds"]:
        for variant in campaign["variants"]:
            key = f"{variant.replace(':','_')}_{seed}"
            prev = results.get(key, {})
            if prev.get("ok"):
                try:
                    checked = inspect(ROOT, prev["asset"], campaign, variant, seed)
                    if all(prev.get(k) == v for k, v in checked.items()):
                        continue
                except (KeyError, TypeError, ValueError, OSError):
                    pass
            print("Running", key, flush=True)
            results[key] = dict(ok=False, variant=variant, seed=seed, error="interrupted")
            data["summary"] = {}
            save(path, data)
            try:
                aid, elapsed = launch(command(args.source, campaign, variant, seed), directory/(key+".log"))
                row = inspect(ROOT, aid, campaign, variant, seed)
                results[key] = dict(ok=True, variant=variant, wall_seconds=elapsed, **row)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                results[key]["error"] = str(exc)
                print(key, exc, file=sys.stderr)
            save(path, data)
    for variant in campaign["variants"]:
        rows = [r for r in results.values() if r["ok"] and r["variant"] == variant]
        complete = len(rows) == len(campaign["seeds"]) and len({(r["weights"],r["bake"]) for r in rows}) == 1
        data["summary"][variant] = dict(verified=len(rows), planned=len(campaign["seeds"]),
            complete=complete, median_generation_s=statistics.median(r["seconds"] for r in rows) if complete else None)
    save(path, data)
    print(json.dumps(data["summary"], indent=2))
    return 0 if all(v["complete"] for v in data["summary"].values()) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[41, 42, 43])
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=["pixal3d:int8", "trellis2:int8"])
    parser.add_argument("--size-m", type=float, required=True)
    parser.add_argument("--res", type=int, choices=[512,1024,1536,2048], default=1536)
    parser.add_argument("--texture-size", type=int, choices=[512,1024,2048,4096], default=2048)
    parser.add_argument("--faces", type=int, default=60000)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    args.source = args.source.resolve()
    if not 500 <= args.faces <= 2000000:
        parser.error("Use 500–2000000 triangles")
    try:
        campaign = plan(args)
        if args.execute:
            return run(args, campaign)
        print(json.dumps(dict(plan=campaign, jobs=[command(args.source,campaign,v,s)
              for s in args.seeds for v in args.variants]), indent=2))
        return 0
    except (ValueError, OSError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
