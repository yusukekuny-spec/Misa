# Character replay | Phase 0

Run from the development checkout on Linux with Blender and Python 3. No ComfyUI, model download or GPU is required. Use the full exported asset ZIP, not the separate four-view kit. Work in a private output directory, with one writer at a time. Only use trusted character archives. This tool imports embedded GLB data, never the supplied .blend file or a script from the ZIP.

```bash
blender -b --factory-startup --disable-autoexec -t 6 --python-exit-code 1 \
  -P tools/replay.py -- ./replay-output /path/to/first.zip /path/to/second.zip
```

Use the two printed result directories, in the desired order, for this local standalone HTML comparison. Choose a fresh filename to avoid overwriting reviews.

```bash
python3 tools/compare_replays.py ./replay-output/FIRST_KEY ./replay-output/SECOND_KEY review.html
```

## Reading the results

- The input must contain one spec.json, one work/rig-report.json and one self-contained rigged GLB from the Misa single-skinned-mesh pipeline with idle, run and walk actions. Multi-part experimental characters are outside this first benchmark.
- The report records the input, script and code fingerprints, seed, Blender version, original reported VRAM if available and cumulative Linux process peak RSS at each stage. Peak RSS includes other work done in the same process. Replay never measures source-machine hardware directly.
- The front, profile and rear hair views use unlit base colour, a level orthographic camera and framing relative to total height. Motion comparisons show a common quarter-cycle pose. Heat shows the most stretched sample of each asset and therefore may show different poses.
- Every integer frame and every distinct Blender key time within the action range is sampled. Blender can convert source times to fractional frames. Counts may differ from original source or rendered frame counts. Ratios divide by the larger of the bind edge length and median bind edge length. Short edges are intentionally downweighted. A low ratio cannot rule out an arm attachment, collision or weight error.
- The original rig report is used to identify an arm cut discarded during fallback. Missing evidence is not proof of a clean mesh. Godot checks are separate.
- Replaying the same inputs verifies completed render checksums. An interrupted run keeps a hidden partial directory and resumes verified motion and render stages. Completed versions have separate keys. If a completed cache is damaged, use a new output directory. To roll back, reopen the previous accepted key. Upstream model inference and rigging are outside this cache.

## Development menu migration

Menu 1 and menu 4's prompt-to-model action create characters and ask for per-job height including hair and shoes. Use 1.66 m for Sana when measuring the total extent. The existing 1.80 m archive stays unchanged. Existing CLI clients retain --kind, --size-m, --recheck, --rig and --send. Explicitly pass --kind character to automate character creation. Historical object handling is retained for compatibility. See the [old prompt](legacy-object-reference.md) and [separate engine handover](Props-Environments-Handover.md). This development build has no new release tag.

## Verification on the two private fixtures

| Check | 001 | 002 |
|---|---:|---:|
| Source Misa | 0.1.12 | 0.1.14 |
| Triangles | 59,996 | 63,016 |
| Motion samples including keys | 230 | 230 |
| Idle / walk / run peaks | 1.30 / 1.66 / 1.89 | 1.26 / 1.82 / 2.21 |
| Lost proxy cut on fallback | Right | No flag |

Blender 4.3.2 replay. The 002 runtime mesh still exceeds its requested budget by 3,016 triangles. Do not infer a software improvement by comparing these two seeds.

A separate same-input test reprocessed 002's raw geometry and four views with stock and development projection. Both reported 0.055 colour error after matching. The new mask rejected 417 front, 1,530 left, 992 rear and 1,131 right grid samples. These are comparison-grid counts, not proven errors or a measurement of visible improvement. Normal retry and device planning have targeted synthetic coverage. A paired real AMD run and matched visual bake review remain outstanding.

Private renders, originals, logs and local machine paths do not belong in Git.

## Production resume

From the installation folder, run one operation at a time on a trusted local character.

```bash
./misa.sh --resume ASSET_ID
./misa.sh --resume ASSET_ID --size-m 1.66
```

Replace ASSET_ID with the asset folder name. The second form changes the working asset's total height. Use a separate generation to keep a baseline unchanged. The original raw GLB and character spec must be present. No inference runs. Old assets without verified records rebuild on their first resume. Changes to inputs, job parameters, Blender executable metadata, scripts or recorded outputs can require a rebuild. Godot checks run again on cache hits.

Allow disk space for a full recovery copy under assets/.history/ASSET_ID. Failed retries restore the previous asset. After an abrupt shutdown, inspect the history before retrying. Retain the recovery copy until you verify the replacement.

A matched 2048-square bake on 001 kept 4,183,904 previously valid normals identical and recovered 1,788 more samples including padding. Visible impact still needs review.

## Reference editor

With Pillow and NumPy installed, choose a fresh output folder and run

```bash
python3 tools/reference_profile.py ~/Desktop/sana_rill_courier_plain.zip sana_review --identity sana_rill --height 1.66
```

Use one front PNG or a folder or ZIP with a common prefix and suffixes _front.png, _left.png, _back.png and _right.png. Open review.html locally. It contains the private images. Check the mint guides against the figure, especially the boots and hair. The estimated centre uses the waist. Plain backgrounds work best. Review left and right manually.

Select Head detail to mark visible points or trace a region with at least three clicks. Save profile downloads JSON. Load edits checks the identity and per-view image hashes. The profile records total height including hair and footwear. The plane array [a,b,c,d] maps normalized image (x,y) to (ax+b,cy+d) in subject heights. This is an approximate registration aid. The generator does not yet consume these annotations.
