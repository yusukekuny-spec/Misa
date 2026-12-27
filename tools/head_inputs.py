"""Prepare matched head views for a standing character using the original reference PNGs.

Run python tools/head_inputs.py views.zip profile.json new-directory --identity hero
after tools/reference_profile.py. NumPy and Pillow are required. Zooming resamples
existing detail. The manifest preserves native dimensions and camera mappings.
"""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import runpy
import shutil

HERE = Path(__file__).resolve().parent
reference = runpy.run_path(str(HERE / "reference_profile.py"))
validate = runpy.run_path(str(HERE.parent / "misa.py"))["validated_masks"]


def framing(views):
    """Fit one common span in character heights. Never stretch a narrower profile."""
    fraction = .285
    centers = {}
    for key, v in views.items():
        w, h = v["pixels"]
        body = v["span"] * h
        edges = [x * w for row in v["silhouette"][:9] if row for x in row]
        points = list(v["landmarks"].values())
        for label, polygon in v["masks"].items():
            if label not in ("Clothing", "Neck", "Ponytail", "Back hair"):
                points.extend(polygon)
        edges.extend(x * w for x, _ in points)
        if not edges:
            raise ValueError("No visible head in " + key)
        top = v["box"][1] * h
        if points:
            top = min(top, min(y * h for _, y in points))
            fraction = max(fraction, .065 + (max(y * h for _, y in points) - top) / body)
        fraction = max(fraction, .06 + (max(edges) - min(edges)) / body)
        centers[key] = (min(edges) + max(edges)) / 2, top - .032 * body
    if fraction > .55:
        raise ValueError("Head area too broad. Check the pose and head annotations.")
    return {k: (round(x - side / 2), round(y), side)
            for k, (x, y) in centers.items()
            for side in [math.ceil(fraction * views[k]["pixels"][1] * views[k]["span"])]}


def mapping(view, box, size):
    """Use image-edge units for normalized points, integer pixel centres for camera matrices."""
    x, y, side = box
    w, h = view["pixels"]
    a, b, c, d = view["plane"]
    scale = size / side

    def local(point):
        return [(point[0] * w - x) / side, (point[1] * h - y) / side]

    def pixels(s, dx, dy):
        return [[s, 0, dx], [0, s, dy], [0, 0, 1]]

    return dict(source_sha256=view["sha256"], source_pixels=[w, h], source_box_xywh=[x, y, side, side],
                pixels=[size, size], resample_factor=scale, flags=view["flags"],
                source_to_crop_index=pixels(scale, (.5-x)*scale-.5, (.5-y)*scale-.5),
                crop_to_source_index=pixels(1/scale, x+.5/scale-.5, y+.5/scale-.5),
                plane=[a*side/w, b+a*x/w, c*side/h, d+c*y/h],
                landmarks={k:local(p) for k,p in view["landmarks"].items()},
                masks={k:list(map(local, poly)) for k,poly in view["masks"].items()})


def prepare(source, profile, destination, identity, size=1024):
    from PIL import Image
    if type(size) is not int or not 256 <= size <= 4096:
        raise ValueError("Output size must be 256 to 4096 pixels")
    if not isinstance(profile, dict) or profile.get("identity") != identity:
        raise ValueError("Identity mismatch")
    images = reference["pictures"](Path(source))
    validate(profile, images)
    # Recompute bounds from signed-off image bytes. Only the user's edits are mutable.
    registered = reference["build"](images, identity, profile["total_height_m"])
    views = registered["views"]
    for key, v in views.items():
        edits = profile["views"][key]
        v.update(landmarks=edits["landmarks"], masks=edits["masks"])
    boxes = framing(views)
    result = dict(schema="misa-head-1", identity=identity, total_height_m=profile["total_height_m"],
                  coordinates="normalized xy from top left, unclipped. Index matrices use pixel centres.",
                  missing=registered["missing"], views={})
    out = Path(destination)
    out.mkdir(parents=True, exist_ok=False)
    try:
        for name, data in images.items():
            box = boxes[name]
            row = mapping(views[name], box, size)
            x, y, side = box
            with Image.open(io.BytesIO(data), formats=["PNG"]) as src:
                # Transparent padding preserves the image origin even for an off-centre subject.
                tile = src.convert("RGBA").crop((x, y, x+side, y+side))
                crop = tile.resize((size, size), Image.Resampling.LANCZOS)
            filename = identity + "_" + name + ".png"
            path = out / filename
            crop.save(path)
            row.update(file=filename, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            result["views"][name] = row
        (out / "head.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        raise
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--identity", required=True)
    parser.add_argument("--size", type=int, default=1024)
    args = parser.parse_args()
    if args.profile.stat().st_size > 2000000:
        parser.error("Profile exceeds 2 MB")
    profile = json.loads(args.profile.read_bytes())
    result = prepare(args.source, profile, args.destination, args.identity, args.size)
    for name, v in result["views"].items():
        print(f"{name}  {v['source_box_xywh'][2]} px to {args.size} px  {v['file']}")


if __name__ == "__main__":
    main()
