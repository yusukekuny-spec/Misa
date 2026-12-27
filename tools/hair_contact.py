"""Offline surface intersection checks for aligned preview patches."""
import numpy as np

from tools.hair_patch import _clip_contact


def _bounds(triangles, ids):
    group = triangles[ids]
    lo, hi = group.min(axis=(0, 1)), group.max(axis=(0, 1))
    if len(ids) <= 12:
        return lo, hi, ids, ()
    axis = np.argmax(hi - lo)
    mid = len(ids) // 2
    order = np.argpartition(group[:, :, axis].mean(axis=1), mid)
    children = tuple(_bounds(triangles, ids[part]) for part in (order[:mid], order[mid:]))
    return lo, hi, None, children


def _query(node, low, high):
    lo, hi, ids, children = node
    if (low > hi).any() or (high < lo).any():
        return
    if children:
        for child in children:
            yield from _query(child, low, high)
    else:
        yield ids


def _geometry(patch):
    xyz = patch.vertices[patch.faces].astype(float)
    normals = np.cross(xyz[:,1]-xyz[:,0], xyz[:,2]-xyz[:,0])
    lengths = np.linalg.norm(normals, axis=1)
    if not len(xyz) or not np.all(np.isfinite(lengths) & (lengths > 0)):
        raise ValueError("invalid contact triangle")
    return xyz, normals / lengths[:, None]


def first_contact(hair, rest):
    """Return local face indices or None. Only exact shared roots are exempt.

    Use patches from the same split or prepare_swap. This tests surface
    contact, not containment, self-intersection or swept volume.
    """
    a, normals = _geometry(hair)
    b, _ = _geometry(rest)
    tree = _bounds(b, np.arange(len(b)))
    lows, highs = b.min(axis=1), b.max(axis=1)
    for i, triangle in enumerate(a):
        origin = triangle[0]
        scale = np.abs(triangle - origin).max()
        slack = 1e-10
        lo = triangle.min(axis=0) - slack*scale
        hi = triangle.max(axis=0) + slack*scale
        p = (triangle - origin) / scale
        sides = np.cross(normals[i], np.roll(p, -1, axis=0) - p)
        limits = (sides*p).sum(axis=1)
        roots = hair.source_vertices[hair.faces[i]]
        for ids in _query(tree, lo, hi):
            hit = ((highs[ids] >= lo) & (lows[ids] <= hi)).all(axis=1)
            for j in ids[hit]:
                points = (b[j] - origin) / scale
                shared = (rest.source_vertices[rest.faces[j], None] == roots)
                shared &= (b[j][:, None] == triangle).all(axis=2)
                free = ~shared.any(axis=1)
                z = points @ normals[i]
                z[~free] = 0
                if free.any() and ((z[free] > slack).all() or (z[free] < -slack).all()):
                    continue
                if _clip_contact(points, sides, limits-slack, slack, z, free):
                    return i, int(j)
    return None
