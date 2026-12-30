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


class MotionError(ValueError):
    def __init__(self, index, reason):
        self.index = index
        super().__init__(f"sample {index}: {reason}")


def check_motion(first, second, poses, *, tolerance, scalp=False, center_weights=None, contacts=False, containment=False):
    """Check split_with_attributes pairs with dense point['weights'].

    poses is (samples, joints, 3, 4) of bind-relative affine transforms
    in mesh space. Return maximum shared-point distance in mesh units.
    With scalp=True pass hair first and rebuild a centroid fan per sample.
    """
    if containment and not (scalp and contacts):
        raise ValueError("containment requires scalp and contacts")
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
            raise MotionError(index, f"seam gap {gap}")
        for patch, faces in zip(moved, adjacent):
            u, v, w = patch.vertices[faces].transpose(1, 0, 2)
            area = np.linalg.norm(np.cross(v-u, w-u), axis=1)
            if not np.all(np.isfinite(area) & (area > 0)):
                raise MotionError(index, "collapsed seam triangle")
        if contacts:
            from tools.hair_contact import first_contact
            try:
                hit = first_contact(*moved)
            except ValueError as error:
                raise MotionError(index, error) from error
            if hit is not None:
                raise MotionError(index, f"surface contact at local faces {hit}")
        worst = max(worst, float(gap))
        if scalp:
            try:
                capped, capped_faces = cap_scalp(*moved)
                if center_weights is not None:
                    skinned = _numeric(weights @ (pose @ bind_center))
                    _check_fan(moved[1], edges, skinned)
                    if np.linalg.norm(skinned - capped[-1]) > limit:
                        raise ValueError("skinned cap center drift")
                    capped[-1] = skinned
                if contacts:
                    from tools.hair_contact import check_capped_hair
                    check_capped_hair(*moved, capped, capped_faces, containment=containment)
            except ValueError as error:
                raise MotionError(index, error) from error
    return worst


def check_clip(first, second, sample_pose, times, *, subdivisions, tolerance,
               scalp=False, center_weights=None, contacts=False, containment=False):
    """Sample the rig's own pose evaluator at keys and equal subintervals.

    sample_pose(time) returns bind-relative mesh-space (joints, 3, 4).
    Sampled clearance cannot guarantee continuous clearance.
    """
    keys = _numeric(times)
    if (keys.ndim != 1 or len(keys) < 2 or np.any(keys[1:] <= keys[:-1])
            or isinstance(subdivisions, bool) or not isinstance(subdivisions, int)
            or subdivisions < 1):
        raise ValueError("expected increasing times and positive integer subdivisions")
    schedule = np.concatenate([np.linspace(a, b, subdivisions, endpoint=False)
                               for a, b in zip(keys, keys[1:])] + [keys[-1:]])
    if not np.isfinite(schedule).all() or (schedule[1:] <= schedule[:-1]).any():
        raise ValueError("unrepresentable sample times")
    # Rig evaluators may return a single mutable scratch buffer.
    matrices = np.stack([_numeric(sample_pose(float(t))).copy() for t in schedule])
    try:
        gap = check_motion(first, second, matrices, tolerance=tolerance, scalp=scalp,
                           center_weights=center_weights, contacts=contacts,
                           containment=containment)
    except MotionError as error:
        raise ValueError(f"time {float(schedule[error.index])}: {error}") from error
    return dict(samples=len(schedule), max_gap=gap)


def prepare_swap(donor, recipient, correspondence, *, tolerance, align=False):
    """Prepare a preview from two split_with_attributes results in one rig space.

    Strict by default. align=True snaps a copy up to and including tolerance.
    correspondence pairs donor and recipient source vertex IDs on the cut.
    Return a copied hair pair for check_clip with recipient[1]. Synthetic
    IDs apply only to preview vertices. Keep original patches for provenance.
    """
    from copy import deepcopy
    from tools.hair_patch import scalp_loops

    def border(parts):
        loops = scalp_loops(parts[0][0], parts[1][0])
        if len(loops) != 1:
            raise ValueError("expected a single attachment loop")
        return set(loops[0])

    src, dst = border(donor), border(recipient)
    pairs = np.asarray(correspondence)
    if (pairs.shape != (len(src), 2) or pairs.dtype.kind not in "iu"
            or len(src) != len(dst) or set(pairs[:,0]) != src or set(pairs[:,1]) != dst):
        raise ValueError("expected a complete one-to-one attachment map")
    mapping = dict(pairs.tolist())
    hair, attrs = deepcopy(donor[0])
    rest, channels = recipient[1]
    base = int(rest.source_vertices.max()) + 1
    hair.source_vertices = np.array([mapping.get(int(v), base+i)
                                     for i, v in enumerate(hair.source_vertices)], dtype=np.int64)
    scalp_loops(hair, rest)
    _, i, j = np.intersect1d(hair.source_vertices, rest.source_vertices, return_indices=True)
    weights = _numeric(attrs["point"]["weights"])
    target = _numeric(channels["point"]["weights"])
    if weights.ndim != 2 or target.ndim != 2 or weights.shape[1] != target.shape[1]:
        raise ValueError("expected common joint layout")
    limit = _numeric(tolerance)
    if limit.ndim or limit < 0 or type(align) is not bool:
        raise ValueError("invalid alignment options")
    original = _numeric(hair.vertices)
    destination = _numeric(rest.vertices)[j]
    distance = np.linalg.norm(original[i] - destination, axis=1)
    if np.any(distance > limit) or (not align and not np.array_equal(original[i], destination)):
        raise ValueError("unequal attachment roots")
    for patch, data in ((hair, attrs), (rest, channels)):
        uv = data.get("corner", {}).get("uv")
        if uv is not None and _numeric(uv).shape != (len(patch.faces),3,2):
            raise ValueError("invalid corner UVs")
    if align:
        snapped = original.copy()
        snapped[i] = destination
        faces = hair.faces[np.isin(hair.faces, i).any(axis=1)]
        def normals(points):
            x,y,z = points[faces].transpose(1,0,2)
            longest = np.maximum.reduce([np.sum(edge**2,axis=1)
                                         for edge in (x-y,y-z,z-x)])
            n = _numeric(np.cross(y-x,z-x))
            if np.any(np.linalg.norm(n,axis=1) <= longest*1e-8):
                raise ValueError("thin attachment face")
            return n
        if np.any(np.sum(normals(original)*normals(snapped),axis=1) <= 0):
            raise ValueError("attachment orientation changed")
        hair.vertices = snapped
    weights[i] = target[j]
    attrs["point"]["weights"] = weights
    identity = np.tile(np.eye(3, 4), (1, weights.shape[1], 1, 1))
    check_motion((hair, attrs), recipient[1], identity, tolerance=0, contacts=align, scalp=align, containment=align)
    return hair, attrs


def rigid_attachment_report(hair, head, poses, *, skull):
    """Report gap and drift separately for roots authored rigid, in mesh units.

    Poses are bind-relative mesh-space transforms. Sample index refers to
    the caller's time grid. Flexible attachments require a different policy.
    """
    matrices = _numeric(poses)
    gap = check_motion(hair, head, matrices, tolerance=np.finfo(float).max)
    if type(skull) is not int or not 0 <= skull < matrices.shape[1]:
        raise ValueError("invalid skull index")
    ids, i, _ = np.intersect1d(hair[0].source_vertices, head[0].source_vertices,
                               return_indices=True)
    roots = _numeric(hair[0].vertices[i])
    weights = _numeric(hair[1]["point"]["weights"])[i]
    report = {"max_gap": gap, "max_drift": -1.}
    for index, pose in enumerate(matrices):
        rotation = pose[skull,:,:3]
        if (not np.allclose(rotation.T@rotation, np.eye(3), atol=1e-6, rtol=0)
                or np.linalg.det(rotation) <= 0):
            raise MotionError(index, "expected rigid skull")
        transforms = (weights @ pose.reshape(len(pose),12)).reshape(-1,3,4)
        moved = np.einsum("nij,nj->ni",transforms[:,:,:3],roots)+transforms[:,:,3]
        local = np.linalg.solve(rotation,(moved-pose[skull,:,3]).T).T
        distances = _numeric(np.linalg.norm(local-roots,axis=1))
        k = int(distances.argmax())
        if distances[k] > report["max_drift"]:
            report.update(max_drift=float(distances[k]), sample=index, root=int(ids[k]))
    return report
