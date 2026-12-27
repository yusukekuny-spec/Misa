"""Opt-in extraction from explicit hair triangle IDs. No inferred labels."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Patch:
    vertices: np.ndarray
    faces: np.ndarray
    source_vertices: np.ndarray
    source_faces: np.ndarray


def split_hair(vertices, faces, hair_faces):
    """Return independent (hair, remainder) patches with local triangle indices.

    Use source_vertices for point attributes and source_faces for per-face
    and per-corner data. Unreferenced points stay in the original mesh.
    """
    points = np.asarray(vertices)
    triangles = np.asarray(faces)
    ids = np.asarray(hair_faces)
    if (points.ndim != 2 or points.shape[1] != 3 or points.dtype.kind not in "iuf"
            or not np.isfinite(points).all()):
        raise ValueError("expected finite XYZ positions")
    if (triangles.ndim != 2 or triangles.shape[1] != 3
            or triangles.dtype.kind not in "iu" or np.any(triangles < 0)
            or np.any(triangles >= len(points))):
        raise ValueError("invalid indexed triangles")
    if (ids.ndim != 1 or ids.dtype.kind not in "iu"
            or not 0 < ids.size < len(triangles)
            or np.any(ids < 0) or np.any(ids >= len(triangles))
            or np.unique(ids).size != ids.size):
        raise ValueError("expected unique hair face IDs and a nonempty remainder")

    selected = np.zeros(len(triangles), dtype=bool)
    selected[ids] = True

    def extract(mask):
        rows = np.flatnonzero(mask)
        source, local = np.unique(triangles[rows].ravel(), return_inverse=True)
        return Patch(points[source], local.reshape(-1, 3), source, rows)

    return extract(selected), extract(~selected)


def scalp_loops(hair, remainder):
    """Trace shared cuts in source IDs, oriented like the removed hair.

    Pass both outputs of split_hair. Detached geometry has no shared cut.
    Reject ambiguous contacts instead of inferring joins from positions.
    """
    from collections import defaultdict

    shared = set(np.intersect1d(hair.source_vertices, remainder.source_vertices))
    if not shared:
        return []
    edges = defaultdict(list)
    for side, patch in enumerate((hair, remainder)):
        for face in patch.source_vertices[patch.faces]:
            a, b, c = map(int, face)
            for u, v in ((a, b), (b, c), (c, a)):
                if u in shared and v in shared:
                    edges[min(u, v), max(u, v)].append((side, u, v))

    following = {}
    incoming = set()
    for uses in edges.values():
        if uses[0][0] == uses[-1][0]:
            continue
        if len(uses) != 2:
            raise ValueError("nonmanifold cut edge")
        (_, u, v), (_, x, y) = uses
        if u == v or (u, v) != (y, x):
            raise ValueError("invalid cut winding")
        if u in following or v in incoming:
            raise ValueError("branching cut")
        following[u] = v
        incoming.add(v)
    if incoming != shared or following.keys() != shared:
        raise ValueError("open cut or point contact")

    loops = []
    for start in sorted(following):
        if start not in following:
            continue
        loop = []
        current = start
        while current in following:
            loop.append(current)
            current = following.pop(current)
        if len(loop) < 3:
            raise ValueError("short cut")
        loops.append(loop)
    return loops
