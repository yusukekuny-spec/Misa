# Misa | Character creator checklist

26 December 2026 • Working release 0.1.15 • **Next task 0.2** • First visual milestone at the end of phase 3

Misa creates characters exclusively. Faces, hair, bodies, clothing, character-bound accessories, expressions and animation belong here. Standalone items, buildings, terrain and scenes belong to the future engine. Existing object support remains in the old release while we migrate. Keep the portable, offline workflow and support AMD across GPU models.

**How to follow this page** — Work downward. Check a task only after saving its evidence. Each phase ends with one deliverable. The project lead owns implementation, testing, commits, rollback and checklist updates. The user can review the visual comparisons without running the engineering tests. Report at each phase boundary with the build, result, remaining defects and next step.

## Already verified

- [x] Adopt character-only scope and preserve a separate prop and environment handover.
- [x] Retain Sana courier 001 as the failed arm-separation case and 002 as the successful rig baseline.
- [x] Confirm 002 used four views, seed 276585644, 1536 reconstruction and 2048 textures.
- [x] Verify 52 bones and three clips in the supplied Godot report. Independently inspect 116 animation frame samples in Blender.
- [x] Record the open issues. The final mesh has 63,016 triangles against 60,000 requested. The character is 1.80 m instead of 1.66 m. The largest measured stretch was about 2.21× near the torso.

## 0 — Establish a reliable baseline

- [x] **0.1** Replay 001 and 002 from their saved GLBs without starting ComfyUI. Save fixed-angle face, hair, body and motion comparisons.
- [ ] 0.2 Compare stock and development branches on identical inputs. Verify projection, normal recovery, arm-fallback checks and AMD planning before integrating them.
- [ ] 0.3 Cache each step and record input hashes, seed, versions, device, memory samples and timing. Test resume and rollback.
- [ ] 0.4 Make character creation the only new-project path. Move object examples and workflows to the separate archive. Document legacy project access and test migration before removing existing commands.
- [x] 0.5 Automate all-frame checks. Catch a deliberately broken pose and the 001 arm failure without rejecting 002 for a lost cut.
- [x] **Deliver** a replayable benchmark with a comparison sheet, worst-frame heat map and regression report.

**Phase 0 evidence** — [Replay instructions and results](replay.md). The development menu creates characters and the old prompt is archived. CLI compatibility remains. Replay cache resume and rollback are verified for saved GLBs. Production clean-up and rig caching are implemented. Full upstream caching, production migration checks, matched bake review and hardware verification are open.

## 1 — Make the character consistent across outfits

**Available now** — [Reference editor](replay.md#reference-editor). Check framing, annotate each view and save identity and total height. Pose detection, skull measurement and cross-outfit transfer remain open.

- [ ] 1.1 Import four images, a ZIP or a single view. Flag swapped views, mirrored details, crop differences and incompatible poses.
- [ ] 1.2 Save identity, cameras, editable masks, eye and mouth anchors, proportions and height. For Sana use 1.66 m in the production profile. Preserve the 1.80 m baseline.
- [ ] 1.3 Show how height is measured. Keep skull height and total hair/footwear extent separate. Test a second body size.
- [ ] 1.4 Support optional close-ups. Mark uncertain areas and allow local corrections without triggering a full generation.
- [ ] **Deliver** an overlay of all views and a reusable identity profile that survives an outfit change.

## 2 — Make the face recognizable and expressive

- [ ] 2.1 Compare A, current projection, B, masked projection, and C, an original fitted head, under identical cameras and lighting.
- [ ] 2.2 Fit jaw, chin, nose, cheeks, ears, eye sockets and lip loops. Keep intentional asymmetry and stable vertex order.
- [ ] 2.3 Add independently controlled eyes, lids, lashes, brows, mouth interior and jaw. Remove duplicated painted features.
- [ ] 2.4 Check neutral, blink, wink, gaze, smile, frown and jaw opening in clay and colour. Verify closed lids, no eye breakthrough and no neck seam.
- [ ] **Deliver** a blind face comparison showing front, both 45° views and profiles. Record which variant preserves identity and why.

## 3 — Make hair editable and movable

- [ ] 3.1 Separate scalp, hairline, fringe, side locks, crown and ponytail. Keep Sana's ribbon removable.
- [ ] 3.2 Compare sculpted tapered locks with a hybrid using a few hair cards. Save editable guides and export evaluated meshes.
- [ ] 3.3 Test root attachment, ear clearance, eye visibility, tip motion, ponytail collisions and a static fallback.
- [ ] 3.4 Inspect shadows, edge shimmer and transparency during a camera orbit and at gameplay distance.
- [ ] **Milestone A** — Deliver a rotating, blinking bust with side gaze, jaw movement and a moving ponytail next to stock 0.1.14. If likeness regresses, fix it before expanding the redesign.

## 4 — Improve materials and texture detail

- [ ] 4.1 Keep hair, skin, eyebrows and clothing separated during projection. Reject samples crossing depth or mask boundaries.
- [ ] 4.2 Compare equal-memory UV layouts before increasing texture size. Measure facial detail, seams, overlap and padding.
- [ ] 4.3 Retry invalid normals and count missed rays on occupied UVs. Check colour, normals, metal, roughness and occlusion independently.
- [ ] **Deliver** rotating-light and unlit comparisons. Reject ghost eyes, doubled shading, visible seams or lost signature details.

## 5 — Build a body that moves correctly

- [ ] 5.1 Separate sleeve, cape and arm. Test weight transfer with region constraints. Inspect both underarms and the opposite torso.
- [ ] 5.2 Test fingers, grips, crouching, raised arms, turns, foot contact and every exported animation frame.
- [ ] 5.3 Keep an editable master. Enforce the requested runtime triangle limit after rigging and Godot import. Protect facial loops and morph correspondence.
- [ ] 5.4 Compare automatic and authored levels of detail. Measure deformation, draw calls and memory at conversation and gameplay distances.
- [ ] **Milestone B** — Deliver a full-body character in two outfits with consistent identity, a working skeleton, facial playback and verified dimensions.

## 6 — Qualify the release

- [ ] 6.1 Confirm offline install, upgrade, cancellation, rollback, saved projects and partial retries. Run the complete test suite.
- [ ] 6.2 Test discrete AMD, integrated plus discrete, shared-memory and CPU fallback cases. Mark simulated and real tests separately.
- [ ] 6.3 Verify GLB data and clean Godot import, retargeting, blend shapes, hair controls, materials and animation tracks.
- [ ] 6.4 Review model, code, weight and output licenses before distribution. Keep user assets and private paths out of Git.
- [ ] 6.5 Compare at least 12 kits across five identities including two held out of tuning. Proposed target is 9 clear wins and no critical holdout, export or motion failures.
- [ ] 6.6 Benchmark repeated work. Target no inference on texture-only or rig-only retries and 25% lower median repeated processing time without quality loss.
- [ ] **Milestone C** — Promote only after a signed-off visual comparison and a clean technical report. Archive the previous executable and recovery instructions.

## Resume instructions

Start at the first unchecked task. Preserve working files. Update this page in Git after each phase with the commit, evidence, unresolved defects and next task. The extended design is in docs/character-engine-plan.md. The other engine starts from docs/Props-Environments-Handover.md.
