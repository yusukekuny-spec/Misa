"""Inspect and toggle explicit hair pieces before capping or UV expansion."""
from dataclasses import dataclass

import numpy as np

from tools.hair_patch import Patch


@dataclass(frozen=True)
class Component:
    key: int
    source_faces: tuple
    roots: tuple
    scalp_edges: tuple
    neighbors: tuple


def components(hair, remainder, *, labels=None):
    """Partition split_with_attributes pairs by indexed edges or local face labels.

    Automatic keys are minimum source triangle IDs. Point contacts alone do
    not join two pieces. Explicit nonnegative integer labels can group islands
    or mark parts on one continuous shell. Edges use source vertex IDs.
    """
    patch = hair[0]
    body = remainder[0]
    faces = patch.source_vertices[patch.faces]
    parent = list(range(len(faces)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    if labels is not None:
        labels = np.asarray(labels)
        if (labels.shape != (len(faces),) or labels.dtype.kind not in "iu"
                or (labels < 0).any()):
            raise ValueError("expected one nonnegative integer label per hair triangle")

    owners = {}
    for i, (a, b, c) in enumerate(faces.tolist()):
        if len({a, b, c}) != 3:
            raise ValueError("collapsed hair edge")
        for x, y in ((a, b), (b, c), (c, a)):
            edge = (min(x, y), max(x, y))
            users = owners.setdefault(edge, [])
            if len(users) == 2:
                raise ValueError("nonmanifold hair edge")
            if users and labels is None:
                parent[find(i)] = find(users[0])
            users.append(i)

    groups = {}
    for i in range(len(faces)):
        groups.setdefault(find(i) if labels is None else int(labels[i]), []).append(i)
    keys = [None] * len(faces)
    parts = {}
    shared = set(np.intersect1d(patch.source_vertices, body.source_vertices).tolist())
    for label, rows in groups.items():
        ids = tuple(sorted(patch.source_faces[rows].tolist()))
        key = ids[0] if labels is None else label
        roots = tuple(sorted(shared.intersection(faces[rows].ravel().tolist())))
        parts[key] = (ids, roots, set(), set())
        for i in rows:
            keys[i] = key

    for users in owners.values():
        if len(users) == 2:
            a, b = (keys[i] for i in users)
            if a != b:
                parts[a][3].add(b)
                parts[b][3].add(a)
    if shared:
        for a, b, c in body.source_vertices[body.faces].tolist():
            for x, y in ((a, b), (b, c), (c, a)):
                edge = (min(x, y), max(x, y))
                users = owners.get(edge)
                if users:
                    if len(users) != 1 or edge in parts[keys[users[0]]][2]:
                        raise ValueError("nonmanifold attachment edge")
                    parts[keys[users[0]]][2].add(edge)
    return tuple(Component(k, ids, roots, tuple(sorted(edges)), tuple(sorted(neighbors)))
                 for k, (ids, roots, edges, neighbors) in sorted(parts.items()))


def select(hair, remainder, keys, *, labels=None, allow_open=False):
    """Copy the selected pieces as one (Patch, channels) pair, retaining source IDs.

    Default selection protects scalp edges, shared roots and internal cuts.
    allow_open=True is for inspection or extracting an individual part only.
    This does not establish that the original cut is suitable for capping.
    """
    parts = components(hair, remainder, labels=labels)
    keys = np.asarray(list(keys))
    if (keys.ndim != 1 or not keys.size or keys.dtype.kind not in "iu"
            or len(np.unique(keys)) != len(keys)):
        raise ValueError("expected distinct integer component keys")
    keep = set(keys.tolist())
    if keep.difference(p.key for p in parts):
        raise ValueError("unknown hair component")
    chosen = [p for p in parts if p.key in keep]
    if not allow_open:
        roots = {v for p in chosen for v in p.roots}
        for part in parts:
            if part.key not in keep and (part.scalp_edges or not roots.issuperset(part.roots)
                                         or keep.intersection(part.neighbors)):
                raise ValueError("selection breaks attachment or opens a hair cut")

    patch, channels = hair
    ids = [f for part in chosen for f in part.source_faces]
    rows = np.flatnonzero(np.isin(patch.source_faces, ids))
    points, local = np.unique(patch.faces[rows].ravel(), return_inverse=True)
    result = Patch(patch.vertices[points], local.reshape(-1, 3),
                   patch.source_vertices[points], patch.source_faces[rows])
    attrs = {domain: {k: data[points if domain == "point" else rows]
                      for k, data in values.items()}
             for domain, values in channels.items()}
    return result, attrs
