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
