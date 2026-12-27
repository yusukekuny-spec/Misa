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
