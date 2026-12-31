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

## Editable hair components

HairDeck motivates keeping authored shapes and future chain dynamics separate. This implementation partitions an existing textured surface into editable objects without a neural model. Use NumPy and Pillow. Sample colours from the actual base-colour texture. Supply a tight box in the GLB coordinate system, measured in metres for Misa character exports. These numbers are illustrative.

```bash
./misa.sh --refine hair /private/model.glb /private/select --colours 352945 675579 --bounds -.2 1.2 -.3 .2 1.9 .2 --tolerance 35 --island-limit 12
./misa.sh --refine hair /private/model.glb /private/split --parts /private/select/proposal.json
```

Review selection.png before the second command. Purple marks proposed triangles in four approximate projections. The depth sort is approximate and cannot prove attachment. Check brows, eyes, neck, back and similarly coloured clothes. The proposal uses a two-of-three interior vote in RGB space. Optional topology cleanup drops small islands and fills small enclosed holes within the box. The limit is measured in triangles.

Edit the parts object to assign disjoint zero-based triangle IDs to names like Fringe and Ponytail. Use the same input bytes for both commands. Each mesh has its own compact attributes. Rigged parts retain identical joint weights and share the same skeleton. All parts share the original material. No holes are capped, so hiding or swapping parts may expose open surfaces. No spring motion is generated. Run weight repair before partitioning. Do not feed these multi-object candidates back to single-object tools.
