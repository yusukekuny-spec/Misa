"""Offline topology check for an explicitly labelled head/body triangle mesh."""

from operator import index
from collections import defaultdict


def neck_loop(faces, head_faces):
    """Return the shared vertex loop or raise ValueError for an unsafe join.

    Supply triangle vertex indices and the indices of all head triangles.
    Check only the interface. Coordinates and likeness are outside this test.
    """
    head = set(head_faces)
    if not head or not head < set(range(len(faces))):
        raise ValueError("expected a nonempty head and body")

    edges = defaultdict(list)
    for i, face in enumerate(faces):
        a, b, c = map(index, face)
        if len({a, b, c}) != 3 or min(a, b, c) < 0:
            raise ValueError("invalid triangle")
        for u, v in ((a, b), (b, c), (c, a)):
            edges[min(u, v), max(u, v)].append((i in head, u, v))

    successor = {}
    for uses in edges.values():
        if len({side for side, _, _ in uses}) == 1:
            continue
        if len(uses) != 2:
            raise ValueError("nonmanifold neck edge")
        (_, u, v), (_, x, y) = sorted(uses, reverse=True)
        if (u, v) != (y, x):
            raise ValueError("inconsistent neck winding")
        if u in successor:
            raise ValueError("branching neck seam")
        successor[u] = v

    if not successor:
        raise ValueError("no welded neck edges")
    start = current = min(successor)
    loop = []
    while current in successor:
        loop.append(current)
        current = successor.pop(current)
    if current != start or successor:
        raise ValueError("expected one closed neck seam")
    return loop


def neck_changes(before, after, faces, head_faces):
    """Compare all faces touching the seam in the same frame and vertex order."""
    import numpy as np

    seam = set(neck_loop(faces, head_faces))
    ids = [i for i, face in enumerate(faces) if seam.intersection(face)]
    triangles = np.asarray(faces)[ids]

    def measure(points):
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("expected XYZ positions")
        a, b, c = points[triangles].transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        areas = np.linalg.norm(normals, axis=1) / 2
        if not np.all(np.isfinite(areas) & (areas > 0)):
            raise ValueError("collapsed or nonfinite seam triangle")
        return areas, normals / (2 * areas[:, None])

    if len(before) != len(after):
        raise ValueError("vertex count changed")
    with np.errstate(all="raise"):
        base, original = measure(before)
        current, fitted = measure(after)
        ratios = current / base
        cosine = np.sum(original * fitted, axis=1)
        angles = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    return {
        "faces_checked": len(ids),
        "min_area_ratio": float(ratios.min()),
        "max_area_ratio": float(ratios.max()),
        "max_normal_change_deg": float(angles.max()),
        "worst_normal_face": ids[int(angles.argmax())],
    }
