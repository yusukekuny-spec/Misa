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


def _closed_shell(faces):
    """Require opposite edge pairs on a single connected surface."""
    edges = {}
    neighbors = [[] for _ in faces]
    for i, triangle in enumerate(faces.tolist()):
        for u, v in zip(triangle, triangle[1:] + triangle[:1]):
            if (u, v) in edges:
                raise ValueError("duplicate directed head edge")
            edges[u, v] = i
    for (u, v), i in edges.items():
        if (v, u) not in edges:
            raise ValueError("open head surface")
        neighbors[i].append(edges[v, u])
    seen = set()
    stack = [0]
    while stack:
        face = stack.pop()
        if face not in seen:
            seen.add(face)
            stack.extend(neighbors[face])
    if len(seen) != len(faces):
        raise ValueError("disconnected head surface")


def _representatives(hair, rest):
    # Once crossings are excluded, points connected away from welded roots
    # have the same containment. Strands meeting only at a root stay separate.
    roots = np.isin(hair.source_vertices, rest.source_vertices)
    owner = {}
    links = [[] for _ in hair.faces]
    for i, face in enumerate(hair.faces):
        for v in face:
            if not roots[v]:
                j = owner.setdefault(v, i)
                if i != j:
                    links[i].append(j)
                    links[j].append(i)
    seen = set()
    for i in range(len(links)):
        if i in seen:
            continue
        yield i
        stack = [i]
        while stack:
            k = stack.pop()
            if k not in seen:
                seen.add(k)
                stack.extend(links[k])


def _inside(point, triangles):
    # Sum signed solid angles. Reversing the entire winding is harmless.
    total = 0.
    for start in range(0, len(triangles), 8192):
        rays = triangles[start:start+8192] - point
        lengths = np.linalg.norm(rays, axis=2)
        if not np.all(np.isfinite(lengths) & (lengths > 0)):
            raise ValueError("ambiguous containment")
        a, b, c = (rays / lengths[..., None]).transpose(1, 0, 2)
        num = np.sum(a * np.cross(b, c), axis=1)
        den = 1 + np.sum(a*b + b*c + c*a, axis=1)
        total += np.arctan2(num, den).sum()
    winding = abs(total / (2*np.pi))
    if winding < 1e-6:
        return False
    if abs(winding - 1) < 1e-6:
        return True
    raise ValueError("ambiguous containment")


def check_capped_hair(hair, rest, vertices, faces, *, containment=False):
    """After retained surface checks, test the fan and optional closed volume."""
    from tools.hair_patch import Patch

    fan = faces[len(rest.faces):]
    # Use a new identity even when donor IDs overlap local cap indices.
    center_id = max(int(hair.source_vertices.max()), int(rest.source_vertices.max())) + 1
    cap = Patch(vertices, fan, np.append(rest.source_vertices.astype(np.int64), center_id),
                np.arange(len(fan)))
    hit = first_contact(hair, cap)
    if hit is not None:
        raise ValueError(f"hair touches scalp fan at local faces {hit}")
    if containment:
        _closed_shell(faces)
        triangles = vertices[faces]
        for i in _representatives(hair, rest):
            point = hair.vertices[hair.faces[i]].mean(axis=0)
            if _inside(point, triangles):
                raise ValueError(f"enclosed hair at local face {i}")
