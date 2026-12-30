"""Read-only inspection of co-registered, reviewed hair masks and depth layers."""
import numpy as np


def inspect_layers(rgb, reviewed_hair, protected_face, hair_depth, face_depth, *, margin):
    """Return an RGB overlay and counts. Smaller positive depth is nearer.

    Orange marks visible hair outside its reviewed mask over a protected
    region. Cyan marks expected hair behind the face. No pixel is repainted
    in the input. Review flags are diagnostic only.
    """
    image = np.asarray(rgb)
    hair, face = map(np.asarray, (reviewed_hair, protected_face))
    a, b = map(np.asarray, (hair_depth, face_depth))
    if (image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3
            or any(x.shape != image.shape[:2] for x in (hair, face, a, b))
            or hair.dtype.kind != "b" or face.dtype.kind != "b"
            or a.dtype.kind not in "iuf" or b.dtype.kind not in "iuf"
            or not isinstance(margin, (float, int)) or not np.isfinite(margin) or margin < 0):
        raise ValueError("expected matching RGB8, boolean masks, numeric depths and margin")
    valid = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    delta = np.zeros(a.shape, dtype=float)
    np.subtract(b, a, where=valid, out=delta, dtype=float)
    leak = valid & face & ~hair & (delta > margin)
    hidden = valid & hair & (delta < -margin)
    out = image.copy()
    out[leak] = [255, 128, 0]
    out[hidden] = [0, 220, 255]
    return out, dict(unexpected_cover=int(leak.sum()), hidden_hair=int(hidden.sum()),
                     valid=int(valid.sum()), excluded=int((~valid).sum()))
