"""Opt-in extra-view evaluation with an externally supplied camera."""
import hashlib
import io
import json

import numpy as np
from PIL import Image

from tools import calibrate_views as calibration
from tools.character_lab import profile_errors, scores


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def pixels(blob):
    calibration.references["inspect_png"](blob)
    with Image.open(io.BytesIO(blob)) as image:
        return image.size, digest(image.convert("RGBA").tobytes())


def evaluate(original, candidate, reference, camera, inputs):
    """Accept GLB, GLB, PNG and camera JSON bytes plus stage -> PNG byte lists.

    Stage lists must include all contributing images, including source images
    of derived crops. The caller must attest completeness outside this tool.
    """
    view = json.loads(camera)
    if view.get("source") != "capture_metadata":
        raise ValueError("expected independent capture metadata")
    for key, data in (("original", original), ("candidate", candidate),
                      ("reference", reference)):
        if view.get(key + "_sha256") != digest(data):
            raise ValueError("changed " + key)
    held = pixels(reference)
    if list(held[0]) != view.get("pixels"):
        raise ValueError("camera resolution mismatch")
    if not {"reconstruction", "calibration", "fitting"} <= inputs.keys():
        raise ValueError("missing stage")
    hashes = {}
    for stage, images in inputs.items():
        if not isinstance(images, (tuple, list)) or not images:
            raise ValueError("missing stage images")
        hashes[stage] = []
        for image in images:
            if pixels(image) == held:
                raise ValueError("reference reused in " + stage)
            hashes[stage].append(digest(image))

    if hashes != view.get("input_sha256"):
        raise ValueError("changed stage inputs")
    p = np.asarray(view["projection"])
    if (p.shape != (3, 4) or p.dtype.kind not in "iuf" or not np.isfinite(p).all()
            or np.linalg.matrix_rank(p) != 3):
        raise ValueError("invalid camera")
    a, faces = calibration.mesh(original)
    b, other = calibration.mesh(candidate)
    if a.shape != b.shape or not np.array_equal(faces, other):
        raise ValueError("changed topology")
    target, size = calibration.foreground(reference)

    def render(projected):
        uv = projected * (np.array(target.shape[::-1]) / size)
        if not np.isfinite(uv).all():
            raise ValueError("invalid projection")
        mask = calibration.silhouette(uv, faces, target.shape)
        if not mask.any():
            raise ValueError("empty render")
        return mask

    old, new = calibration.project(a, p), calibration.project(b, p)
    before, after = render(old), render(new)
    contour = {}
    if "landmarks" in view:
        marks = view["landmarks"]
        if (not isinstance(marks, dict) or not marks
                or set(marks) - {"Nose tip", "Upper lip", "Chin"}):
            raise ValueError("expected profile landmarks")
        for value in marks.values():
            xy = np.asarray(value)
            if (xy.shape != (2,) or xy.dtype.kind not in "iuf"
                    or not np.isfinite(xy).all() or (xy < 0).any() or (xy > 1).any()):
                raise ValueError("expected normalized landmark")
        contour = profile_errors(view.get("side"), marks, size, faces, old, new)
    return dict(contour=contour, camera_sha256=digest(camera), inputs=hashes,
                pixel_changes=scores(target, before, after),
                iou=[float(calibration.iou(target, m)) for m in (before, after)])
