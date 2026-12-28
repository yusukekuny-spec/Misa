"""Opt-in index-only repair for extremely thin neck triangles."""
import numpy as np


def repair(points, uv, faces, neck):
    """Flip only internal diagonals with near-linear UV and compatible normals."""
    xyz = np.asarray(points, dtype=float)
    uv = np.asarray(uv, dtype=float)
    if (uv.shape != (len(xyz),2) or not np.isfinite(uv).all()
            or not np.isfinite(xyz).all() or neck.shape != (len(xyz),)):
        raise ValueError("invalid neck geometry")
    out = faces.copy()
    ids = np.flatnonzero(neck[faces].any(axis=1))
    tri = xyz[faces[ids]]
    edges = np.roll(tri,-1,axis=1)-tri
    lengths = np.sum(edges**2,axis=2)
    area = np.linalg.norm(np.cross(edges[:,0],edges[:,1]),axis=1)
    used = set()
    changed = 0
    for k in np.flatnonzero((area > 0) & (area < lengths.max(axis=1)*1e-4)):
        i = ids[k]
        u,v,z = np.roll(faces[i], -lengths[k].argmax())
        if i in used:
            continue
        adj = np.flatnonzero((out==u).any(1) & (out==v).any(1))
        if len(adj) != 2:
            continue
        j = next(a for a in adj if a != i)
        a,b,q = np.roll(out[j], -np.argmax(out[j]==v))
        if b != u or j in used or len({u,v,z,q}) != 4:
            continue
        if np.any((out==z).any(1) & (out==q).any(1)):
            continue
        edge = xyz[v]-xyz[u]
        t = (xyz[z]-xyz[u]) @ edge / (edge @ edge)
        if not .01 < t < .99 or np.linalg.norm(uv[u]+t*(uv[v]-uv[u])-uv[z]) > 1e-6:
            continue
        def normal(a,b,c):
            return np.cross(xyz[b]-xyz[a], xyz[c]-xyz[a])
        ref = normal(v,u,q)
        size = np.linalg.norm(ref)
        if size == 0 or normal(u,v,z) @ ref < .95*area[k]*size:
            continue
        if min(normal(z,q,v) @ ref, normal(q,z,u) @ ref) < 10*area[k]*size:
            continue
        out[i], out[j] = [z,q,v], [q,z,u]
        used.update((i,j))
        changed += 1
    return out, changed
