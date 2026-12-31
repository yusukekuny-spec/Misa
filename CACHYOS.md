# Misa 0.2.0-alpha.3 for CachyOS

Fixes the release packaging mismatch that prevented menu 7 → 4 from recognizing Alpha 1 and Alpha 2. This archive includes the tracked source and tests. The version is committed in Git. Refinement tools from Alpha 2 are included.

## Existing Alpha 1 or Alpha 2

Exit Misa first. Download upgrade-cachyos.py and its checksum from this release. From your existing Misa directory, with the downloads in ~/Downloads, run

```bash
(cd ~/Downloads && sha256sum -c upgrade-cachyos.py.sha256) &&
python3 -I ~/Downloads/upgrade-cachyos.py . &&
./misa.sh --version
```

The one-time helper needs Git, Python 3.11+ and access to GitHub. It checks the original published files, backs up changed program files and installs the pinned release in place. It refuses local edits, conflicting files and existing Git checkouts. It leaves model weights, runtime, user settings, assets and ComfyUI alone. Future updates use menu 7 → 4, which follows main.

## New installation

Extract the verified tar.gz in a fresh directory. Run ./misa.sh to start or ./misa.sh --refine --help for the offline tools. NumPy, Pillow and SciPy are needed for all refinement modes together. See docs/refinement.md. Model weights and GPU runtime are separate.
