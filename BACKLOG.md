# Misa backlog

Ordered by value. The top unblocked item is worked on next. 0.1 details: `DONE_CRITERIA.md`.

## Waiting on owner
- Nothing. (GPU check passed 2026-12-18.)

## Now (faces and detail, from the research doc "Misa: better faces and detail")
1. Face paint-back in Blender after Pixal3D: project the (upscaled) picture onto front-facing, unoccluded surface
   with Pixal3D's own camera (MoGe FOV, pad 1.1), keep the outline fit as a check, before/after face crop in QA.
   Prototype on TRELLIS.2 output worked where geometry lined up (eyes, mouth), ghosted where the head was 11 % off.
2. Character preset: DONE in 0.1.2 (60,000 triangles, remesh 1024, 1.8 m by height, thin parts kept). Upscaling small
   pictures before 3D: DONE in 0.1.3. Still open: more profiles (weapon: pivot at the grip,
   wall-mounted: pivot at the back) from the review's MISA-007.
3. UltraTex (native, FLUX.2 Klein 9B, 13 GB, FLUX non-commercial licence) as an optional "repaint texture" for a
   finished asset (menu 6).
4. Remesh 1024-1536 for characters (fused fingers at 768: QtMeshEditor PR 1134), measured on the owner's card.

## Then (after the GPU check log)
1. Tune for 3D: measure 1024 vs 1536 and INT8 vs bf16 on the card, keep the best that fits.
2. A small benchmark set (sword, chest, crate, tree) with timings, VRAM and QA verdicts.

## Next
- 0.2: Hunyuan3D 2.1 as a second 3D model, a small benchmark set
  (sword, chest, crate, tree) with timings and VRAM.
- 0.3: Claude/OpenAI tool loop or an MCP server over Misa's CLI (`make3d`, `status`, `preview`, `export`), previews
  sent for review, spend limits.
- From the independent review (2026-12-19), later: immutable asset revisions (each re-check a new revision with its
  inputs; MISA-005), the Khronos glTF validator as an optional QA step (a new download: ask the owner first), a views
  manifest (views.json) next to view sets, a job state machine before any agent/MCP integration.
- Rigging: DONE in 0.1.4 for standing characters (shape-based joints, Blender heat weights, QuadriFlow quads).
  0.1.5 added robes and skirts, arms that touch the body, and finger bones. Next: a learned rigger (SkinTokens, MIT,
  1.6 GB, see NOTES) for creatures; hands on hips or crossed arms; more clips.
- Later: collision shapes and LODs, PBR texture sets, batch jobs.
