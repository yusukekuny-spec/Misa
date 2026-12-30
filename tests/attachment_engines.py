"""Run python tests/attachment_engines.py with Blender and Godot on PATH."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from tools.hair_patch import split_with_attributes
from tools.hair_preview import PreviewRig, RotationClip, build_preview, preview_glb
from tools.patch_motion import prepare_swap, rigid_attachment_report

PIVOT = np.array([0., -.12, 0.])
CENTER = np.array([0., .02, 0.])
TIMES = np.linspace(0., 1., 21)
KEYS = [0., .5, 1.]
TILT = [0, 35, -25]
YAW = [0, -50, 40]


def parts(tip, offset=0):
    faces = [[i,(i+1)%4,4] for i in range(4)]
    faces += [[b,a,5] for a,b,_ in faces]
    return split_with_attributes(
        [[.08+offset,0,0],[0,.09,0],[-.08,0,0],[0,-.09,0],tip,[0,0,-.09]],
        faces, range(4), point={"weights":[[.2,.8],[.4,.6],[.3,.7],[.1,.9],[0,1],[1,0]]},
        face={"material":[2]*4+[3]*4}, corner={"uv":np.arange(48).reshape(8,3,2)/48})


def pose(t):
    x,z = np.deg2rad([np.interp(t,KEYS,k) for k in (TILT,YAW)])
    a,b,c,d = np.cos(x),np.sin(x),np.cos(z),np.sin(z)
    neck = np.array([[1,0,0],[0,a,-b],[0,b,a]])
    skull = np.array([[c,-d,0],[d,c,0],[0,0,1]])
    return np.array([np.column_stack((neck,PIVOT-neck@PIVOT)),
                     np.column_stack((neck@skull,PIVOT+neck@(CENTER-PIVOT-skull@CENTER)))])


def rotations(axis, degrees):
    angles = np.deg2rad(degrees)/2
    q = np.zeros((len(angles),4))
    q[:,axis],q[:,3] = np.sin(angles),np.cos(angles)
    return q


def main():
    bind = np.tile(np.eye(4),(2,1,1))
    bind[:,:3,3] = [PIVOT,CENTER]
    rig = PreviewRig(("Neck","Skull"),(-1,0),bind)
    clip = RotationClip(KEYS,{"Neck":rotations(0,TILT),"Skull":rotations(2,YAW)},24)
    base = parts([0,0,.1])
    other = prepare_swap(parts([.03,0,.15],.00005),base,[(i,i) for i in range(4)],
                         tolerance=.0001,align=True)
    poses = np.array([pose(t) for t in TIMES])
    with tempfile.TemporaryDirectory() as tmp:
        for name,hair in [("A",base[0]),("B",other)]:
            folder = Path(tmp)/name
            folder.mkdir()
            report = rigid_attachment_report(hair,base[1],poses,skull=1)
            np.testing.assert_allclose([report["max_gap"],report["max_drift"]],[0,.023666623],atol=1e-8)
            pair = build_preview(hair,base[1],scalp_material=4)
            (folder/"rig.glb").write_bytes(preview_glb(*pair,rig=rig,clip=clip))
            expected = []
            for i,matrix in enumerate(poses):
                frame = {}
                for label,part in zip(("Hair","Head"),pair):
                    xyz = part.vertices @ matrix[:,:,:3].transpose(0,2,1) + matrix[:,None,:,3]
                    frame[label] = np.einsum("vj,jvc->vc",part.weights,xyz).tolist()
                expected.append(frame)
                (folder/f"pose{i}.glb").write_bytes(preview_glb(*pair,pose=matrix))
            (folder/"expected.json").write_text(json.dumps(expected))
            subprocess.run(["godot","--headless","--path",folder,"--script",HERE/"godot_preview.gd",
                            "--",folder,str(len(TIMES))],check=True,timeout=90)
        subprocess.run(["blender","-t","2","-b","--factory-startup","--python-exit-code","1",
                        "-P",HERE/"blender_attachment.py","--",tmp],check=True,timeout=120)


if __name__ == "__main__":
    main()
