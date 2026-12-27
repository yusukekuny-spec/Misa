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


def cap_scalp(hair, remainder):
    """Return new XYZ and triangle arrays for a single planar convex cut.

    Existing remainder indices stay fixed. The final vertex and appended
    triangles are synthetic and require their own attributes before export.
    """
    loops = scalp_loops(hair, remainder)
    if len(loops) != 1:
        raise ValueError("expected one shared scalp loop")
    local = {int(v): i for i, v in enumerate(remainder.source_vertices)}
    ring = np.array([local[v] for v in loops[0]])
    points = remainder.vertices[ring].astype(float)
    center = points.mean(axis=0)
    offset = points - center
    scale = np.max(np.abs(offset))
    if not np.isfinite(scale) or scale == 0:
        raise ValueError("invalid scalp extent")
    p = offset / scale
    normal = np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0)
    length = np.linalg.norm(normal)
    if length < 1e-10:
        raise ValueError("degenerate scalp polygon")
    normal /= length
    if np.max(np.abs(p @ normal)) > 1e-6:
        raise ValueError("nonplanar scalp polygon")

    # Every other vertex must lie strictly inside each directed half-plane.
    # Local turn signs alone would also accept a regular pentagram.
    for i, a in enumerate(p):
        j = (i + 1) % len(p)
        side = (p - a) @ np.cross(normal, p[j] - a)
        side[[i, j]] = np.inf
        if np.min(side) <= 1e-10:
            raise ValueError("expected a simple strictly convex scalp polygon")

    _check_cap_clearance(remainder, ring, center, scale, p, normal)
    fan = np.column_stack((ring, np.roll(ring, -1),
                           np.full_like(ring, len(remainder.vertices))))
    return np.vstack((remainder.vertices, center)), np.vstack((remainder.faces, fan))


def _check_cap_clearance(remainder, ring, center, scale, p, normal):
    """Conservatively clip retained triangles to the thin convex cap slab."""
    xyz = (remainder.vertices.astype(float) - center) / scale
    heights = xyz @ normal
    slack = np.max(np.abs(p @ normal)) + 1e-10
    # Treat shared vertices as lying on the cap. Triangles meeting only
    # along their welded edge or point are expected.
    boundary = np.zeros(len(xyz), dtype=bool)
    boundary[ring] = True
    heights[ring] = 0
    h = heights[remainder.faces]
    candidates = (h.min(axis=1) <= slack) & (h.max(axis=1) >= -slack)
    sides = np.cross(normal, np.roll(p, -1, axis=0) - p)
    limits = (sides * p).sum(axis=1)
    for face in remainder.faces[candidates]:
        free = ~boundary[face]
        z = heights[face]
        if free.any() and (np.all(z[free] > slack) or np.all(z[free] < -slack)):
            continue
        if _clip_contact(xyz[face], sides, limits, slack, z, free):
            raise ValueError("scalp cap intersects retained geometry")


def split_with_attributes(vertices, faces, hair_faces, *, point=None, face=None, corner=None):
    """Return (patch, attributes) pairs for hair and remainder before capping.

    Each optional mapping holds named numeric arrays on its source domain.
    Corner arrays use (triangle, corner, ...) order. No welding or interpolation.
    """
    patches = split_hair(vertices, faces, hair_faces)
    domains = (("point", point, (len(vertices),)),
               ("face", face, (len(faces),)),
               ("corner", corner, (len(faces), 3)))
    results = tuple((patch, {}) for patch in patches)
    for domain, channels, shape in domains:
        for patch, attributes in results:
            attributes[domain] = {}
        if channels is None:
            continue
        for name, values in channels.items():
            data = np.asarray(values)
            if (data.shape[:len(shape)] != shape or data.dtype.kind not in "biuf"
                    or not np.isfinite(data).all()):
                raise ValueError(f"invalid {domain} attribute {name}")
            for patch, attributes in results:
                indices = patch.source_vertices if domain == "point" else patch.source_faces
                attributes[domain][name] = data[indices]
    return results


def _clip_contact(points, sides, limits, slack, z, free):
    # Clip in barycentric coordinates to distinguish seam-only contact
    # from a triangle entering the cap through a shared vertex.
    distances = np.column_stack((points @ sides.T - limits,
                                 slack + z, slack - z))
    if (distances.max(axis=0) < 0).any():
        return False
    poly = list(np.eye(3))
    for plane in distances.T:
        clipped = []
        for a, b in zip(poly, poly[1:] + poly[:1]):
            da, db = a @ plane, b @ plane
            if (da < 0) != (db < 0):
                clipped.append(a + (b - a) * (da / (da - db)))
            if db >= 0:
                clipped.append(b)
        poly = clipped
        if not poly:
            break
    return bool(poly) and (not free.any() or any(w[free].sum() > 1e-8 for w in poly))
