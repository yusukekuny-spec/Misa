"""Propose profile landmarks for review from a full-resolution binary face mask.

Run python -m tools.face_profile mask.png bands.json. Input masks must be
white face on black, with hair, clothing and occluders excluded. The JSON
supplies side and bands, e.g. {"side":"left","bands":{"Nose tip":[0.3,0.5]}}.
Each normalized interval must bracket one feature with clear shoulders.
These estimates are never fed to fitting or evaluation automatically.
"""
import argparse
import json
import math

import numpy as np


FEATURES = ("Nose tip", "Upper lip", "Chin")


def _peak(rows, side, start, width, min_prominence):
    """Locate a supported outward excursion relative to local facial slope."""
    n = len(rows)
    if n < 9:
        return {"status": "insufficient_resolution"}
    if side == "left":
        rows = rows[:, ::-1]
    if not rows.any(axis=1).all():
        return {"status": "missing_rows"}
    if rows[:, -1].any():
        return {"status": "clipped"}
    # More than one run could put eyelashes or a hand in front of the face.
    if ((~rows[:, :-1] & rows[:, 1:]).sum(axis=1) + rows[:, 0] > 1).any():
        return {"status": "multiple_contours"}
    edge = width - np.argmax(rows[:, ::-1], axis=1)
    # Ignore isolated one-row spikes without introducing a scale-dependent blur.
    filtered = np.median(np.lib.stride_tricks.sliding_window_view(
        np.pad(edge, 1, mode="edge"), 3), axis=1)
    k = max(2, n // 8)
    a, b = np.median(filtered[:k]), np.median(filtered[-k:])
    baseline = a + (b-a)*(np.arange(n)-(k-1)/2)/(n-k)
    residual = filtered - baseline
    peak = float(residual.max())
    if peak < min_prominence:
        return {"status": "weak_contour"}
    candidates = np.flatnonzero(residual >= peak - max(.5, .1*peak))
    if candidates[0] < k or candidates[-1] >= n-k:
        return {"status": "band_boundary"}
    if np.any(np.diff(candidates) > 1) or len(candidates) > n/3:
        return {"status": "ambiguous_peak"}
    row = int(candidates[len(candidates)//2])
    if abs(edge[row] - filtered[row]) > max(2, .25*peak):
        return {"status": "unstable_edge"}
    x = float(edge[row])
    if side == "left":
        x = width - x
    return {"status": "review", "edge_px": x, "row": start+row,
            "prominence_px": peak}


def propose(mask, side, bands, *, min_prominence_px=2.0):
    """Return normalized review candidates and a diagnostic for each feature.

    Coordinates refer to the original mask's image boundaries, with row
    centers at y+0.5. Supply a bool mask in the reference image's pixel grid.
    """
    image = np.asarray(mask)
    if image.ndim != 2 or image.dtype.kind != "b" or min(image.shape) < 2:
        raise ValueError("expected a two-dimensional bool mask")
    if side not in ("left", "right"):
        raise ValueError("expected left or right")
    if not isinstance(bands, dict) or not bands or set(bands) - set(FEATURES):
        raise ValueError("expected named facial bands")
    if not math.isfinite(min_prominence_px) or min_prominence_px <= .5:
        raise ValueError("expected prominence above half a pixel")
    height, width = image.shape
    previous = 0
    report = {"side": side, "pixels": [width, height], "candidates": {}, "diagnostics": {}}
    for name in FEATURES:
        if name not in bands:
            report["diagnostics"][name] = {"status": "not_requested"}
            continue
        pair = np.asarray(bands[name])
        if (pair.shape != (2,) or pair.dtype.kind not in "iuf"
                or not previous <= pair[0] < pair[1] <= 1):
            raise ValueError("expected ordered nonoverlapping normalized bands")
        previous = pair[1]
        start, stop = (math.ceil(float(x)*height - .5) for x in pair)
        result = _peak(image[start:stop], side, start, width, min_prominence_px)
        report["diagnostics"][name] = result
        if result["status"] == "review":
            report["candidates"][name] = [result["edge_px"]/width, (result["row"]+.5)/height]
    return report


def compare_review(mask, side, bands, review):
    """Score a frozen independent annotation set without feeding it to propose.

    mask_sha256 binds the row-major uint8 0/1 array, with shape checked
    separately. Collection history must still be verified by the reviewer.
    """
    import hashlib
    report = propose(mask, side, bands)
    key = hashlib.sha256(np.asarray(mask, dtype=np.uint8).tobytes()).hexdigest()
    if (review.get("side") != side or review.get("pixels") != report["pixels"]
            or review.get("mask_sha256") != key or review.get("source") != "blind_manual"):
        raise ValueError("manual review does not match the proposal input")
    marks = review.get("landmarks")
    if not isinstance(marks, dict) or set(marks) != set(bands):
        raise ValueError("each requested feature requires a mark or explicit null")
    result = {}
    for name, mark in marks.items():
        guess = report["candidates"].get(name)
        if mark is None:
            result[name] = dict(status="unexpected_proposal" if guess else "correct_abstention")
            continue
        xy = np.asarray(mark)
        if (xy.shape != (2,) or xy.dtype.kind not in "iuf" or not np.isfinite(xy).all()
                or (xy < 0).any() or (xy > 1).any()):
            raise ValueError("invalid normalized manual landmark")
        if guess is None:
            result[name] = dict(status="miss", reason=report["diagnostics"][name]["status"])
            continue
        delta = (np.asarray(guess) - xy) * report["pixels"]
        result[name] = dict(status="measured", dx_px=float(delta[0]), dy_px=float(delta[1]),
                            distance_px=float(np.linalg.norm(delta)))
    return result


def main():
    from PIL import Image
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mask")
    parser.add_argument("settings")
    args = parser.parse_args()
    with open(args.settings, encoding="utf-8") as stream:
        config = json.load(stream)
    with Image.open(args.mask, formats=["PNG"]) as image:
        if (image.mode not in ("1", "L") or image.is_animated or "transparency" in image.info
                or image.width*image.height > 24_000_000):
            raise ValueError("expected a still opaque grayscale mask up to 24 megapixels")
        data = np.asarray(image.convert("L"))
        if ((data != 0) & (data != 255)).any():
            raise ValueError("expected only black and white pixels")
        report = propose(data == 255, config["side"], config["bands"])
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
