# Misa 0.2 engineering status

## 0.2.0-alpha.13 (2027-01-02)

Updates install on a PC without SciPy in its system Python; setup chooses the picture model itself, not its VAE.

## 0.2.0-alpha.12 (2027-01-01)

Setup can work with files the owner downloads by hand, and names its sources.

## 0.2.0-alpha.11 (2027-01-01)

Setup shows its downloads, continues interrupted ones correctly and counts every model. The engine and the 3D steps are those of alpha 10.

## 0.2.0-alpha.10 (2027-01-01)

| Area | State |
|---|---|
| Other characters | twelve picture sets of seven more people load and pass the picture checks; no 3D model made from them yet |
| Face points | pupils right on all twelve and on three known sets; tuned on the same pictures, so new ones still need a look |
| Training | dropped by the owner; the rules and the rehearsal stay as a record |

## 0.2.0-alpha.9 (2026-12-31)

| Area | State |
|---|---|
| Characters from separate pieces: opening mouth with teeth, 13 face shapes, clothes, hair, two bodies | one private character, three outfits, two hairstyles; waits for the owner's eye |
| Swapping and fitting clothes, compatibility table | works; six combinations, nothing crosses in idle, walk and run |
| Hair physics for several strands | passes in Godot at 30, 60 and 144 frames a second |
| Large movements | measured; raised arm and bent knee made rounder; a fully raised arm still pulls at the top |
| Camera search | proven with 64 known cameras; `--fine` |
| Face points from the side, shape fitting | eight side pictures of one person; a wrong head repaired, a good one left alone |
| Frame times, both 3D models, seeds, AMD stages | prepared in `tests/pc/`; needs the owner's graphics card |
| Hunyuan3D | not included: needs the owner's licence decision |
| Pictures never used for making the character | none; needs the owner |
| Training | rules, private list and a rehearsal (docs/training.md); no real training |

The sections below are older.

## 0.2.0-alpha.8 (2026-12-31)

| Area | State |
|---|---|
| Face colour, relief, moving eyes, lids, brows, smile | works on four characters of one person (eyes on three, from the picture itself since alpha 8); waits for the owner's eye |
| Hair apart, scalp, swap, swinging ponytail | works; the scalp is a guess; one of two swaps refused for a real reason |
| Which part is hair, single strands | three outfits with dark clothes; a fringe melted into the head stays one piece |
| Face points | three anime sample characters, eight other figures; front and up to 20 degrees |
| Record of files and steps | works; `misa.py` stays one file (docs/NOTES-claude.md) |
| Levels for the distance, shared clips, identity, fresh import | works on real characters |
| Views and results in their place, benchmark, clipping, paired pictures | works in tests; no reconstruction model was run |
| Opening mouth, replacement head | not made: needs an artist's or a licensed head |
| Bodies and garments as separate parts, garment fitting | not started: needs approved bodies and garments |
| Comparing reconstruction models, AMD stage tests | needs the graphics card |
| Second real person, independent side pictures | none available; made-up heads only |
| Training data and training | not started: rights, approval and hardware are missing |

The sections below are older.

M0 remains blocked in this workspace. No /dev/kfd or /dev/dri, PyTorch or verified local reconstruction runtime. A saved trial is historical evidence only. No new native Sana render, independent visual approval or model comparison. Keep the direct mesh and opt-in fitting.

## A and B · attachment

Strict swap preparation requires equal positions. Explicit align=True snaps a copied donor at or below tolerance and checks orientation, triangle quality, UV shape and contact. The downstream exact guard stays enabled. rigid_attachment_report measures shared seam gap separately from skull-local drift for rigid roots only.

Synthetic regression fixtures cover 0, 0.05, 0.10 and 0.20 mm at 0.10 mm tolerance. A deliberately mixed root with zero seam gap drifts 23.667 mm during a 50 degree turn. This is not a real character measurement.

Two synthetic styles, 21 matched samples each. Blender 4.3.2 peak position error under 1.1e-7 mesh units. Godot 4.8 CPU import compared 756 positions per style with error below 1.76e-6. These checks do not validate rendered likeness.

## C · profile and hair evidence

Optional camera JSON review.regions supplies one reviewed landmark label per triangle and review.visibility supplies a status per landmark. Inspect diagnostic.features for five scanlines per feature, outer and regional winners, triangle IDs and projective depth (not metres). Only observed samples receive delta_px. Diagnostic deltas on obscured surfaces cannot approve a fit.

Both synthetic profiles expose a six-pixel hidden defect. Six archived trials replayed within 0.000001 px of legacy values. Both upper lips still regress. No reviewed anatomy inferred from those trials. tools/hair_overlay.py inspect_layers marks unexpected cover in orange and hidden hair in cyan on aligned depth layers. Missing depth is excluded.

Next, capture authorized native control views and independently review anatomy and hair before any promotion.

## D · Linux benchmark execution

One campaign lock and one conservative per-user device lock serialize participating workers. Each attempt records its job, UUID and stage before launch. Only benchmark.json commits results. Incomplete attempt directories move to quarantine on restart. A crash before commit may repeat computation. Failed assets remain private in Misa's asset tree. No cleanup or artistic approval is automatic.

Repeat the campaign command with --cancel in place of --execute to stop publication and further launches. The current worker may finish. Repeat with --clear-cancel when idle, then --execute to resume. Import-only retries require a sole Godot import failure and verified unchanged artifacts. The CLI repeats Godot QA without regenerating geometry. Campaigns from earlier code require a new folder.

Tests cover malformed or stale terminal data, competing locks, corruption, cancellation, both sides of the publication boundary and failed imports. Worker tests use simulated generation. Hardware inference remains untested here.

## Repeatable attachment audit

Run python tests/attachment_engines.py with Blender and Godot on PATH. Both engines sample the same 0–1 second reversal at 50 ms intervals. The fixture deliberately uses mixed roots and tests two styles including a 0.05 mm correction. The Blender head positions match exactly across styles. The separate A → B → A regression in test_patch_motion restores identical preview GLB bytes and preserves neutral head vertices. The original nine-sample Godot check also passes.

## M0 camera preparation

Use a private empty working directory and standalone direct GLB. Set MISA_ROOT to the absolute checkout, MODEL to the absolute GLB, OUT to a fresh absolute output directory and YAW to the verified front camera azimuth in degrees (+Z toward +X).

```sh
umask 077
godot --headless --path . --script "$MISA_ROOT/tools/capture_character.gd" -- "$MODEL" "$OUT-plan" "$YAW" --plan
godot --path . --resolution 1600x1200 --script "$MISA_ROOT/tools/capture_character.gd" -- "$MODEL" "$OUT" "$YAW"
```

The plan uses static visible mesh bounds. Check framing, orientation and actual scale before comparing. Profile names indicate camera offsets. The gameplay proxy is illustrative. Clay overrides transparency. Unlit preserves standard material textures. Keep the lit originals and compare against the game importer and matched Blender views separately. Only a completed capture.json with verified images is native evidence.

Local regression run passed 312 tests in 30 available modules. python tests/capture_plan.py separately checked eight planned cameras, source digest, refusal to overwrite and rejection of headless capture on a synthetic GLB. The displayed capture path and real materials remain untested. No artistic approvals.

## Offline refinement · motion

See [refinement instructions](docs/refinement.md). One private rig, independent Blender 4.3.2 re-import at 30 fps. Six exported vertex records changed. Peak run stretch 2.2369 → 1.9776, walk 1.7474 → 1.6113 and idle 1.3189 unchanged. Godot 4.8 imported all three loops without missing tracks. This is a technical candidate only. The arm cut and visual quality still need review.

## Offline refinement · hair

A manually reviewed colour and region proposal plus an explicit lower ponytail selection produced three skinned objects. Godot 4.8 imported the original 55,942 triangles with 52 bones and all three loops. Separate editing is available. Segmentation accuracy, hidden scalp coverage and spring physics remain unverified.

## Offline refinement · facial registration and integration

The new face command measures reviewed patches on a calibrated static export. A private input-view trial found a common offset of 2 px right and 8 px down across both eyes, nose and lips. Both brows remained ambiguous. Check camera alignment before modifying likeness. No independent quality claim or automatic texture edits.

The combined rig and hair trial preserved every sampled skinned position in Blender compared with the corrected unsplit control across idle, walk and run. 139 targeted tests across 17 modules passed. Review instructions in docs/refinement.md.
