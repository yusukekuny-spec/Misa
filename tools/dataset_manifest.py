"""Validate local approvals and write a character-disjoint dataset index. Requires Pillow.

Run python3 tools/dataset_manifest.py approvals.json manifest.json
Keep both JSON files beside the source folders. Each entry approves a GLB and its
four matching reference PNGs together. Use one stable character ID across outfits,
poses and seeds. Example input structure (repeat the file descriptor for all roles):

{"schema": 1, "entries": [{"character":"hero", "sample":"hero_coat_01",
 "training_approved":true, "license":"Studio-owned", "origin":"Collection A / item 7",
 "files":{"mesh":{"path":"hero/body.glb","sha256":"<64 lowercase hex digits>"},
          "front":{}, "left":{}, "back":{}, "right":{}}}]}

An approval is the curator's assertion about the specified bytes. The tool does
not determine rights, infer common identities, or approve assets automatically.
Splits stay stable when new characters arrive. Small sets may have empty splits.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import runpy
import sys

GLB_INFO = runpy.run_path(str(Path(__file__).resolve().parents[1]/"misa.py"))["glb_info"]
ROLES = ("mesh", "front", "left", "back", "right")
SPLITS = ("train", "validation", "test")


def split_for(character, seed):
    key = f"misa-dataset-1/{seed}/{character}".encode()
    bucket = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % 100
    return "train" if bucket < 80 else "validation" if bucket < 90 else "test"


def _file(root, item, role):
    name = item.get("path") if isinstance(item, dict) else None
    if not isinstance(name, str) or not name or "\\" in name or ":" in name:
        raise ValueError(f"Invalid path for {role}")
    rel = PurePosixPath(name)
    if rel.is_absolute() or ".." in rel.parts or str(rel) != name:
        raise ValueError(f"Non-local path for {role}")
    path = root / rel
    if not path.resolve(strict=True).is_relative_to(root) or not path.is_file():
        raise ValueError(f"File outside dataset for {role}")
    if path.suffix.lower() != (".glb" if role == "mesh" else ".png"):
        raise ValueError(f"Wrong extension for {role}")
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    sha = h.hexdigest()
    if sha != item.get("sha256"):
        raise ValueError(f"Missing approval hash or changed bytes for {name}")
    result = dict(path=name, sha256=sha)
    if role == "mesh":
        info = GLB_INFO(str(path))
        if not info["ok"] or not info.get("triangles"):
            raise ValueError(f"Invalid GLB for {name}")
        result["triangles"] = info["triangles"]
        return result, sha
    from PIL import Image
    with Image.open(path, formats=["PNG"]) as image:
        if image.is_animated or image.width * image.height > 24000000:
            raise ValueError(f"Unsupported image for {name}")
        result["pixels"] = list(image.size)
        # Re-encoding a view or changing its metadata must not evade the split check.
        pixels = hashlib.sha256(str(image.size).encode())
        pixels.update(image.convert("RGBA").tobytes())
        result["pixel_sha256"] = pixels.hexdigest()
    return result, result["pixel_sha256"]


def build(source, seed=0):
    root = source.resolve(strict=True).parent
    doc = json.loads(source.read_text(encoding="utf8"))
    if (not isinstance(doc, dict) or type(doc.get("schema")) is not int or doc["schema"] != 1
            or not isinstance(doc.get("entries"), list) or not doc["entries"]):
        raise ValueError("Expected schema 1 with approved entries")
    rows, samples, owners, pairs = [], set(), {}, set()
    for entry in doc["entries"]:
        if not isinstance(entry, dict) or entry.get("training_approved") is not True:
            raise ValueError("Explicit training approval required for every entry")
        for key in ("character", "sample"):
            if not isinstance(entry.get(key), str) or not re.fullmatch("[a-z][a-z0-9_]{0,79}", entry[key]):
                raise ValueError("Invalid " + key)
        for key in ("origin", "license"):
            text = entry.get(key)
            if not isinstance(text, str) or text.strip().casefold() in {"", "unknown", "none", "pending", "n/a"}:
                raise ValueError("Missing " + key)
        character, sample = entry["character"], entry["sample"]
        if sample in samples:
            raise ValueError(f"Duplicate sample ID {sample}")
        samples.add(sample)
        if not isinstance(entry.get("files"), dict) or set(entry["files"]) != set(ROLES):
            raise ValueError(f"Expected mesh and four views for {sample}")
        files, seen = {}, set()
        for role in ROLES:
            files[role], key = _file(root, entry["files"][role], role)
            if key in seen:
                raise ValueError(f"Duplicated view in {sample}")
            seen.add(key)
            if owners.setdefault(key, character) != character:
                raise ValueError(f"Content reused across character IDs in {sample}")
        pair = frozenset(seen)
        if pair in pairs:
            raise ValueError(f"Duplicate training pair in {sample}")
        pairs.add(pair)
        rows.append(dict(sample=sample, character=character, split=split_for(character, seed),
                         training_approved=True, origin=entry["origin"], license=entry["license"], files=files))
    counts = Counter(row["split"] for row in rows)
    return dict(schema=1, seed=seed, characters=len(set(owners.values())),
                counts={k: counts[k] for k in SPLITS}, entries=sorted(rows, key=lambda r: r["sample"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        if args.destination.parent.resolve() != args.source.resolve().parent:
            raise ValueError("Write the manifest alongside the approvals file")
        report = build(args.source, args.seed)
        data = json.dumps(report, sort_keys=True, indent=2) + "\n"
        with args.destination.open("x", encoding="utf8") as output:
            output.write(data)
    except (OSError, ValueError, ImportError) as exc:
        parser.error(str(exc))
    print(json.dumps(report["counts"]))
    if not all(report["counts"].values()):
        print("Incomplete evaluation set. Some splits are empty.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
