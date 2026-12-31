"""One-time bridge from unmodified Alpha 1/2 tarballs to versioned Misa."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ORIGIN = "https://github.com/yusukekuny-spec/Misa.git"
REVISION = "eed504cdcf6ebac5544708f004668e8f14c6c386"
KNOWN = {
    "04a9395a2d0c9523194ae80bb6a90a19b650cd05e895087271a29717e3720792": {
        "CACHYOS.md": "fffac86f499471bcaf9302a2ec861cfa60b870bd25baab6ac4e3b1fca74a1722",
        "STATUS.md": "f0273c9c867e6f987d9204dc048ef54c8ed01cb4b7959b239bda8868a099fb45",
        "docs/refinement.md": "1ad9dcdfdcc1afb2f8b1924d05bdd63b245ab94a5aea69501214b268949b7591",
        "misa.py": "04a9395a2d0c9523194ae80bb6a90a19b650cd05e895087271a29717e3720792",
        "misa.sh": "a5f0b4eeab8b72bd84bd6f0a89f5ffd08d112f1cad16637818a772057a513d44",
        "tools/audit_neck_blender.py": "80477aef4dfd4aef531e3d4bdad0f7b93ecb16c49aa9abab9aec578cb04a00dd",
        "tools/benchmark_characters.py": "c69f5ca240c34df0118cbf5dc56ad31a3b617c136bb75aa073ad0d41a44a8fcc",
        "tools/calibrate_views.py": "94f2db76f64729658def179932d1c1df792817f30ef88fe8ee9c27ffc498b7d0",
        "tools/capture_character.gd": "41e78388038a38bef14580625fb3bf1c70032e1b1316c00576409a5fa0666946",
        "tools/character_lab.py": "445584c717b3c0ab3f89d633fc2a7f0d25dd6ffdf346fcb8a16ff400894100af",
        "tools/dataset_manifest.py": "0d0a7fecf2dbd0d520b4a9e9f2da613f02f5fba4838bb6fd47f1a82f8f67309f",
        "tools/face_profile.py": "13caabb7ed0124445a549a2ffdd54654c00058ef368505eec769084cc362a6e9",
        "tools/fit_face.py": "19614b2d44f21d1871129a697d3fd827209febbbbe88b6c3c068ebfd8d9e9ff6",
        "tools/hair_components.py": "0fa154d722fd0b556c6074d36a37837ab2f895a3b177d2d427814cc38abc8497",
        "tools/hair_contact.py": "7c2c75241857e36fe85a2fa7987a248bccafaa88ed878bd2a98162f4a7f80ad8",
        "tools/hair_overlay.py": "fcc8d83ebd9311b3e2a48014d225cb190ac13eabbdab7ded2175883251845017",
        "tools/hair_patch.py": "33313ab1446ff0276a47e5bc74f047afc2b597c0c03c329546a4219ad37d7669",
        "tools/hair_preview.py": "0dccfedec265b33546408de4eb0da8df2ef4e85763cd43d75d790116ef9cdb5c",
        "tools/head_inputs.py": "6b52953586c8222aa7327648b1344ff4e55f646239c037ef8c84c85d10042e24",
        "tools/hunyuan_shape.py": "a5651157b58a578f87237df199ac2ec2884a6a38590782c32320537692f3e57d",
        "tools/neck_diagonal.py": "2207bfab77ec067f92e94d8f0fb40ce36dd386abce8ab4ab13c86009625c09bb",
        "tools/neck_seam.py": "c6eb9a7d9f7221927b9feb747a4dabb3e988c63294a2ccc4dc5b83a3b2446625",
        "tools/patch_motion.py": "6147471a0edfa10c686e723383fbe3620f4a3d2afc596870fbc72c309fdc0ed2",
        "tools/precision_pairs.py": "d23f2e9c7b8a2033e2ada41b67ee968960ee0ac7c1e7800224a9fd0f26276d8d",
        "tools/profile_holdout.py": "13d3114039ff3c31197c2e41cabaaad3ad2b44817cfb7d4f1b2c00300ab6b00b",
        "tools/prune_rig.py": "f77b7130c793a5f548c0a8b8f48fbd4ff7cfabac0fdbd8bdee3b31dbabe48159",
        "tools/reference_profile.py": "ea7dbe04a7be538df9d0e2f281feeb574643d9abbc8a6d50cbb7d9556a9441cc",
        "tools/refine.py": "5623a76f6d21cbf4dc93c47d71286ac7292d97a519735a11f3d7072bcad29bdb",
        "tools/suggest_landmarks.py": "d88a501e343cc0183d52f4941ce7978fc88c9fa8479e5fe6f67f739e72df25f6",
        "tools/triangulate_landmarks.py": "f64c4b4793ce20ffaca82e6bea989d8e67bfa245fe73614fb9cc75549ff6f7ff"
    },
    "76ad7296fb34aef651cfe7fed48b0d9bac56f7356db8bb53c14aef91d6c4eef4": {
        "CACHYOS.md": "bc9d9cfad1b6dc7286c9f73c95202bc31c48b796dada27db16b6c9f36ee31db1",
        "STATUS.md": "842280599875d27a4c3cb285e5220172be031b201b3810e2e3480cdf083e1dc1",
        "misa.py": "76ad7296fb34aef651cfe7fed48b0d9bac56f7356db8bb53c14aef91d6c4eef4",
        "misa.sh": "736f4a172c0f83e6c3ad13b8a950e3cc6784a53a6f64866fb165ea3a85ea5478",
        "tools/audit_neck_blender.py": "80477aef4dfd4aef531e3d4bdad0f7b93ecb16c49aa9abab9aec578cb04a00dd",
        "tools/benchmark_characters.py": "c69f5ca240c34df0118cbf5dc56ad31a3b617c136bb75aa073ad0d41a44a8fcc",
        "tools/calibrate_views.py": "94f2db76f64729658def179932d1c1df792817f30ef88fe8ee9c27ffc498b7d0",
        "tools/capture_character.gd": "41e78388038a38bef14580625fb3bf1c70032e1b1316c00576409a5fa0666946",
        "tools/character_lab.py": "445584c717b3c0ab3f89d633fc2a7f0d25dd6ffdf346fcb8a16ff400894100af",
        "tools/dataset_manifest.py": "0d0a7fecf2dbd0d520b4a9e9f2da613f02f5fba4838bb6fd47f1a82f8f67309f",
        "tools/face_profile.py": "13caabb7ed0124445a549a2ffdd54654c00058ef368505eec769084cc362a6e9",
        "tools/fit_face.py": "19614b2d44f21d1871129a697d3fd827209febbbbe88b6c3c068ebfd8d9e9ff6",
        "tools/hair_components.py": "0fa154d722fd0b556c6074d36a37837ab2f895a3b177d2d427814cc38abc8497",
        "tools/hair_contact.py": "7c2c75241857e36fe85a2fa7987a248bccafaa88ed878bd2a98162f4a7f80ad8",
        "tools/hair_overlay.py": "fcc8d83ebd9311b3e2a48014d225cb190ac13eabbdab7ded2175883251845017",
        "tools/hair_patch.py": "33313ab1446ff0276a47e5bc74f047afc2b597c0c03c329546a4219ad37d7669",
        "tools/hair_preview.py": "0dccfedec265b33546408de4eb0da8df2ef4e85763cd43d75d790116ef9cdb5c",
        "tools/head_inputs.py": "6b52953586c8222aa7327648b1344ff4e55f646239c037ef8c84c85d10042e24",
        "tools/hunyuan_shape.py": "a5651157b58a578f87237df199ac2ec2884a6a38590782c32320537692f3e57d",
        "tools/neck_diagonal.py": "2207bfab77ec067f92e94d8f0fb40ce36dd386abce8ab4ab13c86009625c09bb",
        "tools/neck_seam.py": "c6eb9a7d9f7221927b9feb747a4dabb3e988c63294a2ccc4dc5b83a3b2446625",
        "tools/patch_motion.py": "6147471a0edfa10c686e723383fbe3620f4a3d2afc596870fbc72c309fdc0ed2",
        "tools/precision_pairs.py": "d23f2e9c7b8a2033e2ada41b67ee968960ee0ac7c1e7800224a9fd0f26276d8d",
        "tools/profile_holdout.py": "13d3114039ff3c31197c2e41cabaaad3ad2b44817cfb7d4f1b2c00300ab6b00b",
        "tools/prune_rig.py": "f77b7130c793a5f548c0a8b8f48fbd4ff7cfabac0fdbd8bdee3b31dbabe48159",
        "tools/reference_profile.py": "ea7dbe04a7be538df9d0e2f281feeb574643d9abbc8a6d50cbb7d9556a9441cc",
        "tools/suggest_landmarks.py": "d88a501e343cc0183d52f4941ce7978fc88c9fa8479e5fe6f67f739e72df25f6",
        "tools/triangulate_landmarks.py": "f64c4b4793ce20ffaca82e6bea989d8e67bfa245fe73614fb9cc75549ff6f7ff"
    }
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(folder, *args):
    return subprocess.check_output(["git", *args], cwd=folder).decode().strip()


def upgrade(root):
    root = root.resolve(strict=True)
    if os.path.lexists(root/".git"):
        raise ValueError("Already a checkout. Use menu 7 then 4 or inspect git status.")
    old = KNOWN.get(digest(root/"misa.py"))
    if not old:
        raise ValueError("Expected an unmodified Misa Alpha 1 or 2 installation.")
    for name in ("config", "config/misa.lock", "versions"):
        if (root/name).is_symlink():
            raise ValueError("Unexpected link: "+name)
    (root/"config").mkdir(exist_ok=True)
    with (root/"config/misa.lock").open("a+") as lock, tempfile.TemporaryDirectory(dir=root) as tmp:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Exit Misa before upgrading.") from None
        src = Path(tmp)/"source"
        git(root,"clone","-q","--no-checkout","--single-branch","--branch","main",ORIGIN,str(src))
        git(src,"merge-base","--is-ancestor",REVISION,"origin/main")
        git(src,"checkout","-q","-B","main",REVISION)
        git(src,"branch","--set-upstream-to=origin/main","main")
        names = git(src,"ls-files","-z").rstrip("\0").split("\0")
        changes = []
        for name in names:
            p,q = root/name,src/name
            if (Path(name).parts[0] in {"assets","config","runtime","models","outputs","versions","logs","ComfyUI"}
                    or q.is_symlink() or not q.is_file() or p.is_symlink() or p.parent.resolve()!=p.parent
                    or any((root/parent).is_symlink() for parent in Path(name).parents)):
                raise ValueError("Unexpected path: "+name)
            if p.exists():
                if not p.is_file():
                    raise ValueError("Path conflict: "+name)
                current = digest(p)
                if current==digest(q) and (name!="misa.sh" or os.access(p,os.X_OK)):
                    continue
                if current!=old.get(name):
                    raise ValueError("Local changes in "+name+" — nothing replaced.")
            changes.append(name)
        if git(src,"status","--porcelain","--untracked-files=no"):
            raise ValueError("Staging checkout is dirty.")
        (root/"versions").mkdir(exist_ok=True)
        backup = Path(tempfile.mkdtemp(prefix="before-alpha3-",dir=root/"versions"))
        print("Program backup:",backup)
        done = []
        try:
            for name in changes:
                dest = root/name
                dest.parent.mkdir(parents=True,exist_ok=True)
                saved = backup/name
                if dest.exists():
                    saved.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copy2(dest,saved)
                temp = Path(tmp)/"install"
                shutil.copy2(src/name,temp)
                os.replace(temp,dest)
                done.append(name)
            if git(root,"--git-dir="+str(src/".git"),"--work-tree="+str(root),
                   "status","--porcelain","--untracked-files=no"):
                raise ValueError("Installed files did not match the release.")
            os.rename(src/".git",root/".git")
        except BaseException:
            if not (root/".git").exists():
                for name in reversed(done):
                    saved = backup/name
                    if saved.exists():
                        shutil.copy2(saved,root/name)
                    else:
                        (root/name).unlink()
            raise
    print("Misa Alpha 3 installed. Start ./misa.sh in",root)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    args = parser.parse_args()
    try:
        upgrade(args.folder)
    except (ValueError,OSError,subprocess.CalledProcessError) as exc:
        raise SystemExit("Upgrade stopped: "+str(exc)) from exc
