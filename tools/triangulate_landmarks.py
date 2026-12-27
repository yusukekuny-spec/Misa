"""Match annotated reference points to fitted Misa cameras. Requires NumPy.

python3 tools/triangulate_landmarks.py CALIBRATION.json PROFILE.json OUTPUT.json
Mark a feature only where it is visible in at least two nonparallel views.
Coordinates use the static GLB's space. The output does not modify the mesh.
"""
import argparse
import itertools
import json
import math
from pathlib import Path
import re
import runpy

import numpy as np

FEATURES = runpy.run_path(str(Path(__file__).resolve().parents[1]/"misa.py"))["_LANDMARKS"]
MIN_ANGLE = 12.0
MAX_ERROR = .006  # fraction of the longer image dimension, with a two-pixel floor


def observation(p, uv, pixels):
    xy = np.asarray(uv, dtype=float)*pixels
    # Each image coordinate defines a plane through the viewing ray.
    planes = p[:2]-xy[:, None]*p[2]
    lengths = np.linalg.norm(planes[:, :3], axis=1)
    if min(lengths) <= 1e-10:
        raise ValueError("Degenerate camera planes")
    planes /= lengths[:, None]
    ray = np.cross(planes[0, :3], planes[1, :3])
    length = np.linalg.norm(ray)
    if length <= 1e-8:
        raise ValueError("Invalid camera ray")
    return p, xy, planes, ray/length, max(2., MAX_ERROR*max(pixels))


def solve(obs, subset):
    # Orthographic cameras are valid. They have no finite camera centre.
    planes = np.vstack([obs[k][2] for k in subset])
    return np.linalg.lstsq(planes[:, :3], -planes[:, 3], rcond=None)[0]


def errors(obs, xyz):
    residuals = {}
    for k, (p, xy, _, _, _) in obs.items():
        a = p[:, :3]@xyz+p[:, 3]
        residuals[k] = float(np.linalg.norm(a[:2]/a[2]-xy)) if a[2] > 1e-8 else None
    return residuals


def fit(obs):
    result = dict(xyz=None, usable=False, views=list(obs), inliers=[], residual_px={}, flags=[])

    def reject(reason):
        result["flags"].append(reason)
        return result

    if len(obs) < 2:
        return reject("mark in a second visible view")
    angles = {pair: math.degrees(math.acos(min(1., abs(obs[pair[0]][3]@obs[pair[1]][3]))))
              for pair in itertools.combinations(obs, 2)}
    if max(angles.values()) < MIN_ANGLE:
        return reject("parallel or nearly parallel views")
    # At most eleven subsets for four cameras. Pair-only proposals can miss a
    # consistent three-view solution when opposite side views have small errors.
    candidates = {}
    for n in range(len(obs), 1, -1):
        for group in itertools.combinations(obs, n):
            if max(angles[pair] for pair in itertools.combinations(group, 2)) < MIN_ANGLE:
                continue
            xyz = solve(obs, group)
            err = errors(obs, xyz)
            if all(err[k] is not None and err[k] <= obs[k][4] for k in group):
                candidates[group] = (xyz, err)
        if candidates:
            break
    if not candidates:
        return reject("inconsistent projections or point behind camera")
    size = max(map(len, candidates))
    best = [keys for keys in candidates if len(keys) == size]
    if len(best) != 1 or size*2 <= len(obs):
        return reject("ambiguous camera consensus")
    keys = best[0]
    xyz, residuals = candidates[keys]
    if len(keys) < len(obs):
        result["flags"].append("excluded views: " + ", ".join(k for k in obs if k not in keys))
    result.update(usable=True, xyz=xyz.tolist(), inliers=list(keys), residual_px=residuals,
                  max_ray_angle_deg=max(angles[pair] for pair in itertools.combinations(keys, 2)))
    return result


def triangulate(calibration, profile):
    if not isinstance(calibration, dict) or not isinstance(profile, dict):
        raise ValueError("Expected calibration and reference profile objects")
    mesh = calibration.get("mesh_sha256")
    identity = profile.get("identity")
    if (calibration.get("schema") != 1 or profile.get("schema") != 1
            or profile.get("coordinates") != "normalized image xy, origin top left"
            or calibration.get("coordinates") != "glTF world XYZ1 to homogeneous pixel xyw, top-left origin, pixel centres at .5"
            or not isinstance(identity, str) or not re.fullmatch("[a-z][a-z0-9_]{0,47}", identity)
            or not isinstance(mesh, str) or not re.fullmatch("[a-f0-9]{64}", mesh)):
        raise ValueError("Invalid input schema, identity or mesh hash")
    cams, views = calibration.get("views"), profile.get("views")
    if (not isinstance(cams, dict) or not isinstance(views, dict) or cams.keys() != views.keys()
            or "front" not in cams or not cams.keys() <= {"front", "left", "back", "right"}):
        raise ValueError("Mismatched views")
    rows, hashes = {}, {}
    for view, cam in cams.items():
        src = views[view]
        if not isinstance(src, dict) or not isinstance(cam, dict):
            raise ValueError("Invalid view")
        sha, pixels = cam.get("sha256"), cam.get("pixels")
        if (not isinstance(sha, str) or not re.fullmatch("[a-f0-9]{64}", sha)
                or sha != src.get("sha256") or sha in hashes.values()
                or not isinstance(pixels, list) or len(pixels) != 2 or pixels != src.get("pixels")
                or not all(type(i) is int and 64 <= i <= 8192 for i in pixels)):
            raise ValueError("Mismatched or duplicate reference image for " + view)
        hashes[view] = sha
        p = np.asarray(cam.get("projection"), dtype=float)
        if p.shape != (3, 4) or not np.isfinite(p).all() or np.linalg.matrix_rank(p) != 3:
            raise ValueError("Invalid camera matrix for " + view)
        marks = src.get("landmarks")
        if not isinstance(marks, dict) or not marks.keys() <= FEATURES:
            raise ValueError("Unknown landmark or invalid edits")
        for key, uv in marks.items():
            if (not isinstance(uv, list) or len(uv) != 2
                    or not all(type(x) in (float, int) and 0 <= x <= 1 for x in uv)):
                raise ValueError("Invalid point for " + key)
            rows.setdefault(key, {})[view] = observation(p, uv, pixels)
    result = {key: fit(obs) for key, obs in rows.items()}
    for item in result.values():
        for k in item["inliers"]:
            if cams[k].get("flags"):
                item["flags"].append("check camera " + k)
    return dict(schema=1, identity=identity, mesh_sha256=mesh, coordinates="glTF world XYZ",
                view_sha256=hashes, min_ray_angle_deg=MIN_ANGLE, max_error_fraction=MAX_ERROR,
                landmarks=result, usable_count=sum(item["usable"] for item in result.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("calibration", "profile", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = triangulate(*(json.loads(p.read_text(encoding="utf8")) for p in (args.calibration, args.profile)))
    data = json.dumps(report, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf8") as f:
        f.write(data)
    print(report["usable_count"], "of", len(report["landmarks"]), "landmarks usable")
