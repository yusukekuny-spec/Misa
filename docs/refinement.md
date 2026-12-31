# Offline character refinement

From the Misa folder, use Python 3.11+ with NumPy and SciPy for motion analysis. If the launcher uses a different environment, invoke python tools/refine.py directly with the same arguments after --refine. Use private paths outside the checkout and a new output folder for each run.

## Skin weights

```bash
./misa.sh --refine rig /absolute/path/rigged.glb /absolute/path/audit
./misa.sh --refine rig /absolute/path/rigged.glb /absolute/path/experiment --repair
```

The report compares linear blend skinning on the exported GLB at the union of authored key times. Each ratio divides deformed length by the larger of rest length and median welded edge length. Exported triangles include diagonals and split vertices. Do not compare this number directly with pre-export quad QA. over_two counts indexed edge and time pairs above 2.0, including split edges.

With --repair the tool trials up to four local corrections. It blends influences across the worst edge only when the two endpoints share influences. Coincident copies must agree. It preserves four normalized weights and accepts a lower worst peak only if no clip peak increases and affected over-limit counts do not increase. It produces candidate.glb only on improvement. This is a local alternative to learned skinning inspired by the UniRig review. No model code or weights are loaded.

Review the silhouette, armpits and neck during playback before use. Authored samples cannot rule out between-key problems. Keep the original and its QA. Candidate files are never installed automatically. Use only single-mesh Misa exports with embedded buffers, packed attributes and standard TRS animation.
