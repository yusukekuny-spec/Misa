"""Run from the repo root with python -m tests.godot_preview or python tests/godot_preview.py."""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.hair_patch import split_with_attributes
from tools.hair_preview import PreviewRig, RotationClip, build_preview, preview_glb
from tools.patch_motion import check_clip


def sample(seconds):
    """Independent mesh-space reference for an X neck tilt followed by local Z yaw."""
    x, z = np.deg2rad([35, -50]) * seconds
    a, b = np.cos(x), np.sin(x)
    c, d = np.cos(z), np.sin(z)
    neck = np.array([[1,0,0],[0,a,-b],[0,b,a]])
    skull = np.array([[c,-d,0],[d,c,0],[0,0,1]])
    pivot = np.array([0., -1., 0.])
    center = np.array([0., .5, 0.])
    base = pivot - neck @ pivot
    offset = base + neck @ (center - skull @ center)
    return np.stack([np.column_stack((neck, base)),
                     np.column_stack((neck @ skull, offset))])


def generate(folder):
    faces = [[i,(i+1)%4,4] for i in range(4)]
    faces += [[b,a,5] for a,b,_ in faces]
    parts = split_with_attributes(
        [[1,0,0],[0,2,0],[-1,0,0],[0,-2,0],[0,0,2],[0,0,-2]], faces, range(4),
        point={"weights": [[.75,.25]]*4 + [[0,1],[1,0]]},
        corner={"uv": np.arange(48).reshape(8,3,2)/48},
        face={"material": [2]*4 + [3]*4})
    pair = build_preview(*parts, scalp_material=4)
    bind = np.tile(np.eye(4),(2,1,1))
    bind[:,1,3] = [-1,.5]
    rig = PreviewRig(("Neck","Skull"),(-1,0),bind)
    x, z = np.deg2rad([35, -50])/2
    clip = RotationClip([0,1], {
        "Neck": [[0,0,0,1],[np.sin(x),0,0,np.cos(x)]],
        "Skull": [[0,0,0,1],[0,0,np.sin(z),np.cos(z)]]}, 24)
    print(check_clip(*parts, sample, [0,1], subdivisions=8, tolerance=1e-6,
                     scalp=True, contacts=True, containment=True,
                     center_weights=pair[1].weights[-1]), flush=True)
    (folder / "rig.glb").write_bytes(preview_glb(*pair, rig=rig, clip=clip))
    for i in range(9):
        (folder / f"pose{i}.glb").write_bytes(preview_glb(*pair, pose=sample(i/8)))


def main():
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        generate(folder)
        subprocess.run(["godot", "--headless", "--path", tmp, "--script",
                        str(Path(__file__).resolve().with_suffix(".gd")), "--", tmp],
                       timeout=60, check=True)


if __name__ == "__main__":
    main()
