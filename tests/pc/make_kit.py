#!/usr/bin/env python3
"""Build the test kit for the real PC: python3 tests/pc/make_kit.py OUT.zip [REF] [--private FOLDER]

The kit = pc_test.py + the test pictures + the published Misa at REF (default origin/main) as a ZIP and a git bundle, so
the PC can be brought to that version even when it is not signed in to the private repository. See README.md here.
--private adds FOLDER/views.zip (four pictures, *_front/_left/_back/_right.png) and FOLDER/character.glb: for the comparison and
the speed test. They go only into this kit; nothing private belongs into the repository."""
import json, os, re, subprocess, sys, tempfile, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = "misa-pc-test"
REPO = os.path.dirname(os.path.dirname(HERE))


def git(*args):
    return subprocess.run(["git", "-C", REPO] + list(args), check=True, capture_output=True, text=True).stdout


def main():
    private = None
    if "--private" in sys.argv:
        i = sys.argv.index("--private")
        private = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    out, ref = os.path.abspath(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "origin/main"
    ref = git("rev-parse", "--symbolic-full-name", ref).strip() or sys.exit(f"{ref} is not a branch")
    commit = git("rev-parse", ref).strip()
    source = git("show", f"{ref}:misa.py")
    published = sorted({git("rev-parse", f"{c}:misa.py").strip() for c in git("log", "--format=%H", ref, "--", "misa.py").split()})
    if not published:
        sys.exit("no published versions found (a shallow clone?)")
    kit = {"misa": re.search(r'^MISA_VERSION\s*=\s*"([^"]+)"', source, re.M).group(1), "commit": commit, "ref": ref,
           "published": published}
    with tempfile.TemporaryDirectory() as tmp:
        src, bundle = os.path.join(tmp, "s.zip"), os.path.join(tmp, "b")
        subprocess.run(["git", "-C", REPO, "archive", "--format=zip", "-o", src, ref], check=True)
        subprocess.run(["git", "-C", REPO, "bundle", "create", "-q", bundle, ref], check=True)
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for name in ("pc_test.py", "README.md", "PROMPT.md"):
                z.write(os.path.join(HERE, name), f"{TOP}/{name}")
            for name in sorted(os.listdir(os.path.join(HERE, "pictures"))):
                z.write(os.path.join(HERE, "pictures", name), f"{TOP}/pictures/{name}")
            z.writestr(f"{TOP}/my-pictures/put-more-pictures-here.txt", "Each .png/.jpg/.webp here gets one Pixal3D run too.\n")
            for name in ("views.zip", "character.glb") if private else ():
                z.write(os.path.join(private, name), f"{TOP}/private/{name}")
            z.writestr(f"{TOP}/kit.json", json.dumps(kit, indent=1))
            z.write(src, f"{TOP}/misa-source.zip")
            z.write(bundle, f"{TOP}/misa.bundle")
    print(f"{out}: Misa {kit['misa']} ({commit[:8]}), {os.path.getsize(out) / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
