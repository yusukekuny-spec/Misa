"""Offline linear skinning checks for independently weighted mesh patches."""
from dataclasses import replace

import numpy as np

from tools.hair_patch import cap_scalp, _check_cap_clearance


def _numeric(data):
    a = np.asarray(data)
    if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("expected finite real data")
    return a.astype(float)


def _check_fan(patch, edges, center):
    """Check each skinned triangle with only its welded edge exempt."""
    offset = patch.vertices[edges] - center
    scale = np.max(np.abs(offset))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("collapsed fan")
    unit = offset / scale
    normals = np.cross(unit[:, 0], unit[:, 1])
    axis = normals.sum(axis=0)
    length = np.linalg.norm(axis)
    if length <= 1e-10 or np.any(normals @ (axis / length) <= 1e-10):
        raise ValueError("folded fan")
    for edge, pair, normal in zip(edges, unit, normals):
        triangle = np.vstack((pair, np.zeros(3)))
        _check_cap_clearance(patch, edge, center, scale, triangle,
                             normal / np.linalg.norm(normal))


def check_motion(first, second, poses, *, tolerance, scalp=False, center_weights=None):
    """Check split_with_attributes pairs with dense point['weights'].

    poses is (samples, joints, 3, 4) of bind-relative affine transforms
    in mesh space. Return maximum shared-point distance in mesh units.
    With scalp=True pass hair first and rebuild a centroid fan per sample.
    """
    matrices = _numeric(poses)
    if matrices.ndim != 4 or matrices.shape[2:] != (3, 4) or not matrices.size:
        raise ValueError("expected nonempty affine pose sequence")
    limit = _numeric(tolerance)
    if limit.ndim or limit < 0:
        raise ValueError("expected nonnegative scalar tolerance")
    prepared = []
    for patch, attrs in (first, second):
        w = _numeric(attrs["point"]["weights"])
        xyz = _numeric(patch.vertices)
        if (w.shape != (len(xyz), matrices.shape[1]) or (w < 0).any()
                or not np.allclose(w.sum(axis=1), 1, atol=1e-6, rtol=0)):
            raise ValueError("invalid skin weights")
        prepared.append((patch, w, np.column_stack((xyz, np.ones(len(xyz))))))
    shared, a, b = np.intersect1d(first[0].source_vertices, second[0].source_vertices,
                                  return_indices=True)
    if not shared.size:
        raise ValueError("no shared vertices")
    adjacent = []
    for patch, indices in ((first[0], a), (second[0], b)):
        adjacent.append(patch.faces[np.isin(patch.faces, indices).any(axis=1)])
    if center_weights is not None:
        weights = _numeric(center_weights)
        if (not scalp or weights.shape != (matrices.shape[1],) or (weights < 0).any()
                or abs(weights.sum()-1) > 1e-6):
            raise ValueError("expected scalp mode and normalized center weights")
        vertices, triangles = cap_scalp(first[0], second[0])
        edges = triangles[len(second[0].faces):, :2]
        bind_center = np.append(vertices[-1], 1.)
    worst = 0.0
    for index, pose in enumerate(matrices):
        moved = []
        for patch, w, points in prepared:
            transforms = (w @ pose.reshape(len(pose), 12)).reshape(-1, 3, 4)
            positions = np.einsum("nij,nj->ni", transforms, points)
            moved.append(replace(patch, vertices=_numeric(positions)))
        gap = np.linalg.norm(moved[0].vertices[a] - moved[1].vertices[b], axis=1).max()
        if gap > limit:
            raise ValueError(f"sample {index}: seam gap {gap}")
        for patch, faces in zip(moved, adjacent):
            u, v, w = patch.vertices[faces].transpose(1, 0, 2)
            area = np.linalg.norm(np.cross(v-u, w-u), axis=1)
            if not np.all(np.isfinite(area) & (area > 0)):
                raise ValueError(f"sample {index}: collapsed seam triangle")
        worst = max(worst, float(gap))
        if scalp:
            try:
                capped, _ = cap_scalp(*moved)
                if center_weights is not None:
                    skinned = _numeric(weights @ (pose @ bind_center))
                    _check_fan(moved[1], edges, skinned)
                    if np.linalg.norm(skinned - capped[-1]) > limit:
                        raise ValueError("skinned cap center drift")
            except ValueError as error:
                raise ValueError(f"sample {index}: {error}") from error
    return worst
