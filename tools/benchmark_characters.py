"""Compare installed reconstruction models using one PNG kit. Dry run unless --execute.

Example from the installation folder:
python3 tools/benchmark_characters.py kit.zip results --size-m 1.7 --seeds 41 42 43 \
    --variants pixal3d:int8 trellis2:int8 trellis2:bf16 --execute

Repeat the command to resume. Keep results and logs private. Pixal3D receives all
kit views and TRELLIS.2 receives only the front. Scores from different view counts
measure end-to-end workflows. Compare precision within a single engine and view set.
"""
import argparse
import fcntl
from functools import lru_cache
import uuid
from contextlib import contextmanager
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


@lru_cache(maxsize=1)
def glb_reader():
    return runpy.run_path(str(Path(__file__).resolve().parents[1]/"misa.py"))["glb_info"]


def inspect(root, aid, campaign, variant, seed, *, failed_import=False):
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
    if any(x.get("placeholder") or x.get("fallback") for x in (spec,g,qa)):
        raise ValueError("Placeholder or fallback")
    if qa["asset"] != aid or qa.get("blender", {}).get("finished") is not True:
        raise ValueError("Unverified Blender output")
    imported = qa.get("godot", {}).get("ok")
    if failed_import:
        failures = qa.get("fails")
        if (qa["verdict"] != "fail" or imported is not False or not isinstance(failures,list)
                or len(failures)!=1 or not str(failures[0]).startswith("Godot could not import the model: ")):
            raise ValueError("Not a recoverable import failure")
    elif imported is not True or qa["verdict"] not in ("pass", "pass with notes") or qa.get("fails"):
        raise ValueError("Asset QA failed")
    artifacts = {"raw": (base/"raw"/(aid+"_raw.glb"), spec["raw_sha256"]),
                 "master": (base/"raw"/(aid+"_master.glb"), spec["master_sha256"]),
                 "export": (base/"exports"/(aid+".glb"), qa["export_sha256"])}
    for role, (path, sha) in artifacts.items():
        if digest(path) != sha or glb_reader()(str(path)).get("ok") is not True:
            raise ValueError("Invalid artifact " + role)
    if spec["master_triangles"] <= 0 or not math.isfinite(g["seconds"]) or g["seconds"] < 0:
        raise ValueError("Invalid master or timing")
    return dict(asset=aid, engine=actual, precision=precision, seed=seed, views=list(expected),
                weights=g["weights"], misa=spec["misa"], comfyui=spec["comfyui"],
                raw_sha256=spec["raw_sha256"], master_sha256=spec["master_sha256"],
                export_sha256=qa["export_sha256"], master_triangles=spec["master_triangles"],
                triangles=qa["export"]["triangles"], seconds=g["seconds"], bake=g.get("bake"),
                peak_vram_mb=g.get("peak_vram_mb"), memory=g.get("memory"), warnings=qa.get("warnings", []))


@contextmanager
def commit_lock(directory):
    with (directory/".publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def save(path, report):
    tmp = path.with_name("." + uuid.uuid4().hex)
    try:
        with tmp.open("x") as out:
            json.dump(report, out, indent=2, allow_nan=False)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def claim(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield fd
    finally:
        os.close(fd)


def terminal(lines, identity, code):
    events = [json.loads(line) for line in lines]
    if (not events or any(type(e) is not dict for e in events)
            or any(e.get("event") == "result" for e in events[:-1])):
        raise ValueError("Invalid benchmark stream")
    row = events[-1]
    if (row.get("event") != "result" or type(row.get("ok")) is not bool
            or type(row.get("exit_code")) is not int or row["exit_code"] != code
            or any(row.get(k) != v for k,v in identity.items())
            or not isinstance(row.get("asset"), str) or not row["asset"]
            or row.get("placeholder") or row.get("fallback")
            or (code,row.get("status"),row["ok"]) not in
               ((0,"done",True),(4,"quality_failed",False))):
        raise ValueError("Invalid or stale benchmark terminal")
    return row


def launch(cmd, stage, identity, locks, export=None):
    env = dict(os.environ, **{"MISA_BENCH_"+k.upper():v for k,v in identity.items()})
    if export:
        env["MISA_BENCH_EXPORT"] = export
    start = time.monotonic()
    with (stage/"worker.log").open("xb") as out:
        result = subprocess.run(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=out, pass_fds=locks, env=env)
        out.write(result.stdout)
    if result.returncode in (129,130,143,-1,-2,-15):
        save(stage.parent/"cancelled", True)
        raise ValueError("Worker cancelled")
    row = terminal(result.stdout.splitlines(), identity, result.returncode)
    return row, round(time.monotonic()-start,3)


def run(args, campaign):
    directory = args.output
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    device = Path.home()/".cache"/"misa"/"benchmark-device"
    device.mkdir(mode=0o700, parents=True, exist_ok=True)
    with claim(directory) as first, claim(device) as second:
        return execute(args, campaign, (first,second))


def execute(args, campaign, locks):
    directory = args.output
    path = directory/"benchmark.json"
    stop = directory/"cancelled"
    if stop.exists():
        return 130
    data = dict(plan=campaign, results={}, summary={})
    if path.exists():
        data = json.loads(path.read_text())
        if data["plan"] != campaign:
            raise ValueError("Changed plan or source code. Choose a fresh output folder.")
    elif any(directory.iterdir()):
        raise ValueError("Choose an empty output folder")
    results = data["results"]
    pending = data.pop("pending", None)
    if pending:
        # A crash before commit cannot create a published result.
        attempt = uuid.UUID(hex=pending["attempt"]).hex
        stage = directory/attempt
        if stage.exists():
            stage.rename(directory/("quarantine-"+attempt))
    save(path, data)
    for seed in campaign["seeds"]:
        for variant in campaign["variants"]:
            if stop.exists():
                return 130
            key = f"{variant.replace(':','_')}_{seed}"
            prev = results.get(key, {})
            retry = prev.get("retry")
            if prev.get("ok") is True:
                try:
                    checked = inspect(ROOT, prev["asset"], campaign, variant, seed)
                    if all(prev.get(k) == v for k,v in checked.items()):
                        continue
                except (KeyError, TypeError, ValueError, OSError, AttributeError):
                    pass
                data.setdefault("previous", {})[key] = prev
            identity = dict(job=key,attempt=uuid.uuid4().hex,stage="import" if retry else "generate")
            stage = directory/identity["attempt"]
            data.update(pending=identity,summary={})
            save(path,data)
            stage.mkdir(mode=0o700)
            save(stage/"request.json",identity)
            result = dict(ok=False,variant=variant,seed=seed,**identity)
            try:
                cmd = command(args.source,campaign,variant,seed)
                if retry:
                    verified = inspect(ROOT,retry["asset"],campaign,variant,seed,failed_import=True)
                    if verified != retry:
                        raise ValueError("Changed import inputs")
                    cmd = [str(ROOT/"misa.sh"),"--recheck",retry["asset"],"--jsonl"]
                if stop.exists():
                    return 130
                existing = {p.name for p in (ROOT/"assets").glob("bench_*")}
                row,elapsed = launch(cmd,stage,identity,locks,retry and retry["export_sha256"])
                aid = row["asset"]
                if not retry and aid in existing:
                    raise ValueError("Generation returned a pre-existing asset")
                checked = inspect(ROOT,aid,campaign,variant,seed,failed_import=not row["ok"])
                if retry and checked != retry:
                    raise ValueError("Retry changed verified artifacts")
                if not row["ok"]:
                    result["retry"] = checked
                    raise ValueError("Godot import failed")
                result.update(checked,ok=True,wall_seconds=elapsed)
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                result["error"] = str(exc)
                print(key, exc, file=sys.stderr)
            save(stage/"result.json",result)
            with commit_lock(directory):
                if stop.exists():
                    return 130
                if not result["ok"]:
                    stage.rename(directory/("quarantine-"+identity["attempt"]))
                results[key] = result
                del data["pending"]
                save(path,data)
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--cancel", action="store_true", help="Stop before the next publication")
    mode.add_argument("--clear-cancel", action="store_true")
    args = parser.parse_args(argv)
    args.source = args.source.resolve()
    if not 500 <= args.faces <= 2000000:
        parser.error("Use 500–2000000 triangles")
    try:
        if args.cancel or args.clear_cancel:
            if not (args.output/"benchmark.json").is_file():
                raise ValueError("No campaign")
            marker = args.output/"cancelled"
            if args.cancel:
                with commit_lock(args.output):
                    save(marker, True)
            else:
                with claim(args.output), commit_lock(args.output):
                    marker.unlink(missing_ok=True)
            return 0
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
