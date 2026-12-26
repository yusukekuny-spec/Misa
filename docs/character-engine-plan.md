# Misa | Character engine redesign
26 December 2026 • Decision and implementation plan • Linux, AMD-first, offline • Godot 4.8

## Decision

Build a dedicated character pipeline that owns the face, scalp, hair and deformation topology. Keep the existing four-view reconstruction as a source of proportions, clothing, rough depth and hidden-surface estimates. Misa is exclusively a character creator. The [separate engine handover](Props-Environments-Handover.md) preserves the former object workflow. Follow the [active checklist](Misa-Checklist.md). Let the best measured result replace any stage, including Pixal3D, QuadriFlow or Blender-based fitting.

The first deliverable is a rotating, blinking bust with sideways gaze, a jaw opening and a moving ponytail. Compare it with the current Sana at equal framing and under the same lighting. A whole-engine rewrite is justified only where the replacement wins. Spend the first effort on identity and silhouette. A faster render of the wrong face has little production value.

**Scope.** This is a proposal. New adapters and scoring thresholds remain unvalidated. Existing code was inspected on [main](https://github.com/yusukekuny-spec/Misa/tree/f005dd406bb1e0ce30eb42d1daf0e8bf32dc2281) and the [development branch](https://github.com/yusukekuny-spec/Misa/tree/9eb8a799959747191cce562a5dd7f8d83b7cc094). Reconcile the latter's projection, normal retry, memory planning and rig checks with main before measuring. Keep test hardware isolated from real hardware.

## Evidence and acceptance

| Measurement | Sana courier 002 | What to do with it |
|---|---:|---|
| Input | Four views, seed 276585644 | Preserve the exact PNGs, masks and camera conventions |
| Reconstruction | Pixal3D multi-view, 1536, 68.2 s | Cache the output and compare refinements from identical geometry |
| Textures | 2048², colour error 0.138 → 0.055 | Keep as control. Whole-image colour agreement cannot certify the eyes |
| Quad stage | 74.29 s, 98.98% quad faces | Check eyelid loops, jaw motion and silhouette separately |
| Re-bake / skin | 15.57 s / 13.56 s | Rerun only affected work |
| Game mesh | 59,996 before rigging → 63,016 after | 3,016 over the requested limit. Check final imported triangles |
| Height | 1.80 m | Keep benchmark scale. Save 1.66 m as Sana's production profile |
| Godot | 52 bones, 3 loops, no lost tracks | Keep as a body regression test. Face and hair may legitimately add bones |
| Independent frame scan | 116 frame samples, run peak 2.21×, right-side test region 1.60× | Inspect left torso and underarm. A positional region is not an anatomical label |

001 is a useful triangle-fallback failure case. It has a different seed and version. Neither 001 versus 002 nor their sampled VRAM numbers establish a causal performance improvement. The original reports and private art stay outside Git. Use synthetic fixtures in CI.

### Evaluation protocol

1. **Three controls.** A is stock 0.1.14, B is the development branch with the same input, C is the new component. Freeze Blender version, Godot import settings, material, lighting, lens, crop and scale. For post-processing use the same raw GLB. For generator comparisons use the same inputs and multiple seeds. Identical seed numbers across engines do not imply equivalent random samples.
2. **Capture.** Deliver a labelled front, both 45° angles, both profiles, rear, overhead hair view, neutral clay, unlit colour, rotating light and normal inspection. Render an eye close-up and full-body gameplay view. Repeat neutral, blink, smile, jaw open, gaze, head turn, shoulders raised and run. Use fixed cameras. Do not align each individual facial feature after rendering.
3. **Blind review.** Randomize A/B positions. For each pair score identity, eyelids and gaze, mouth, hair silhouette, material readability and motion from 1 to 5. Mark uncertain or tied. Record which result the artist would actually ship. Separate likeness from technical validity. The original four views are fitting targets. Unseen-angle renders are inspection views unless independent references exist.
4. **Expand before changing defaults.** First use Sana 001 and 002. Then use at least five identities across 12 kits with short and long hair, curls, bangs, varied body types, hats, gloves, heavy coats and different skin tones. Include the same character in different outfits and a legacy import fixture. Hold out at least two identities from tuning. Start with three seeds per generator on the finalists only. Treat small samples as screening evidence.
5. **Initial promotion targets.** Require a clear preference on at least 9 of 12 paired kits, no critical holdout failure, no new body or export regressions and a reported time and memory cost. Revisit thresholds after baseline scoring. A single severe eye, scalp, rig or license failure blocks default promotion even if the average wins.

## Implementation sequence

| Phase | Output | Dependency | Proposed effort |
|---|---|---|---|
| 0 | Replay, metrics and import checks | Existing archives | 2–4 engineering days |
| 1 | Registered views and editable masks | 0 | 3–6 days |
| 2 | Face fitting and expression prototype | 1 and original head topology | 8–15 days plus art |
| 3 | Hair reconstruction and motion prototype | 1 and scalp anchors from 2 | 6–12 days plus art |
| 4 | Materials, UVs and detail transfer | 2–3 | 4–8 days |
| 5 | Body, garments, skinning and budget | 0–1, final integration after 4 | 6–12 days |
| 6 | Runtime verification and release | All above | 4–8 days |

Estimates are planning ranges for one engineer familiar with Blender and Python. They exclude collecting art, training networks, porting CUDA extensions and unexpected research failures. Stop at the bust milestone after phase 3 if identity has not improved. Do not fund a model training project until error analysis shows the procedural approach has a clear limit.

### Phase 0 • Make a reliable comparison cheap

- Follow the current execution path through make_3d, finish_asset, rig_asset, pose_stretch and godot_check. Separate job descriptions, geometry operations, Blender workers and validation behind simple Python interfaces. Keep the familiar menu and CLI. A build can bundle modules into a portable release if the single-file updater is retained.
- Store immutable stage outputs and a manifest containing hashes of inputs, model files, code version, settings, seed, coordinate transform, device, elapsed time and dependencies. Write temporary outputs then atomically promote validated results. Keep the last accepted model and allow inspection of a rejected one.
- Replay from source ZIP, raw GLB, matched GLB or rig. A hair colour edit invalidates hair shading and previews only. A change to the scalp also invalidates hair fitting and collisions. A skeleton change invalidates skinning and animation checks. Preserve user-edited Blender work separately.
- Sample every exported clip at its source rate and include key times. Compare evaluated geometry against bind coordinates. Record the worst frame, joint influences, region, percentile stretch, face flips, collisions and affected surface area. Keep the existing median-edge floor and report raw ratios for nondegenerate edges separately. Localize the defect with a heat map.
- Exit when 001 reliably identifies the failed arm repair, 002 can be replayed without AI inference, and a deliberately damaged one-frame pose is detected.

### Phase 1 • Register references before rebuilding details

- Accept the same four PNGs or ZIP. Offer optional neutral front and profile head close-ups, an unobstructed hairline and an accessory-free head. Record which images are independent. Upscaling an existing crop adds no independent evidence.
- Validate left and right conventions, subject height, perspective, pose and masks. Solve a shared scale with a per-view crop, camera and confidence. Compare orthographic versus perspective fits. Flag conflicting poses or a mirrored accessory. Never silently flip the character's asymmetry.
- Label skin, brows, iris, lid, lip, ear, front hair, back hair, neck and clothing. Start with editable masks and sparse anchors. Allow corrections inside Blender. Save them in normalized image coordinates. Do not require a face detector trained on photographs to recognize a stylized face.
- Fit body and head cameras separately when close-ups differ. Exclude occluded points and downweight unreliable views. Keep the current mesh if a fit folds the face or fails profile checks. Report the reason and request only the missing view.

### Phase 2 • Give the face stable anatomy

Compare three variants using the same references. A retains current projection. B retains geometry but uses semantic masks and local alignment. C replaces the facial surface with an original reusable topology fitted to that identity. This isolates the gain from texture versus shape.

1. Build an artist-owned neutral head with eyelid and lip loops, mouth interior, ear anchors, scalp boundary, neck ring and shared UVs. Preserve stable vertex IDs. Separate eyeballs, iris controls, lashes, eyebrows and optional teeth. Avoid baking a second eye or eyebrow into the skin.
2. Fit rigid pose and scale first. Fit a small set of proportions next. Refine with landmark reprojection, silhouettes, visible surface distance and a local rigidity penalty. Use coarse-to-fine optimization with robust losses and normal checks. Fit eye corners, lid arcs, brow height, nose projection, lip corners, chin and jaw. Keep asymmetry where supported. Treat hair-covered areas as unknown.
3. Fit eyebrow and eyelid curves to the eye surface. Drive gaze with eye rotations, lids with corrective shapes and the jaw with a controlled pivot. Start with neutral, bilateral and unilateral blinks, smile, frown, brow raise, jaw open and lip closure. Verify combinations. Add phonemes once closure is reliable.
4. Replace the original head only after checking the neck connection, normals, UV boundary and skin weights. Retain the unmodified source. Store the accepted shape and expression deltas in a character profile reusable across outfits.
5. Proposed gates at a standardized 512-pixel head crop include median visible landmark error under 3% of interocular distance in frontal views, no inverted facial triangles, no visible eyeball breakthrough or ghost pupils and a complete blink. Use head-height normalization for profiles. Compare with annotation repeatability before enforcing numerical thresholds.

**Decision:** if B matches C visually but cannot blink, keep B for static background characters and C for dialogue characters. If C loses likeness, freeze it as experimental and inspect temple, jaw and eye proportions in clay before editing textures.

### Phase 3 • Reconstruct hair as an editable hairstyle

- Derive a scalp cap from the fitted skull. Mark the hairline, part, crown, temples, tie point and root zones. Remove the original hair shell only inside a reviewed mask. Preserve ears and rebuild covered scalp. Hide uncertain joins under overlapping locks.
- For Sana, represent the swept fringe, side locks, crown volume and ponytail as separate groups. The ribbon is an optional socketed accessory. Preserve intentional asymmetry and negative space between the fringe and face.
- Fit tapered curves with varying width, thickness, twist and flattened cross-sections to front, side and rear outlines. Infer missing depth from the proxy and artist-editable guides. Penalize eye intrusion and scalp penetrations. Lock roots, taper tips and generate consistent root-to-tip UVs. Keep editable guides in Blender and export evaluated geometry.
- Compare solid sculpted locks, opaque locks with a few edge cards and a card-heavy alternative. Start with opaque locks for the stylized look. Test scissor and hash transparency only on fine edges. Check shimmering, sorting, shadows and overdraw in Godot.
- Give the ponytail a short bone chain with head and shoulder collision proxies. Test head yaw, sudden stops and running. Verify a static fallback when physics is disabled. Keep bangs constrained away from lashes. Treat engine-side motion as a separate optional resource.
- Gate on visible hairline continuity, no accidental eye coverage, ponytail attachment in all poses and correct silhouette in profile and rear. Measure mask overlap by hair group. Review tips separately because a large crown can hide a missing lock in an average score.

### Phase 4 • Give detail to the right surfaces

- In the Blender projection step, reject samples across a depth edge or semantic boundary along the full alignment path. Score visibility, surface facing, source resolution, registration and lighting. Choose a consistent source for an eye or lip patch. Feather low-frequency colour only inside a region. Inspect seams under side lighting. Never mirror text or unique markings.
- Compare the current 2K atlas against an equal-memory layout giving more pixels to the eyes, brows and mouth. Test a separate face atlas only if the improvement survives Godot mipmaps and the extra material cost. Record UV overlap excluding intentional mirrors, pixels per centimetre by region, gutter width and seams through lips or eyelids.
- Retain close-first ray baking. Retry invalid normals before flattening. Record missed rays on the occupied UV mask, excluding padding. Compare cage offsets on cheeks, ears, fingers and cloth folds. Separate intentional painted shading from directional illumination. Test albedo alone, then normals, roughness, metal and occlusion separately.
- Protect eye colour, freckles and individual hair highlights with original close-up evidence. Only propose new details in a separate editable layer. Reject projection if a neutral rotating light reveals a doubled shadow, painted eyeball or a visible head seam.

### Phase 5 • Body topology, clothes and production budgets

- Retain the closed proxy for skeleton estimation. Compare its existing four-neighbour weight transfer with nearest compatible triangles, barycentric interpolation and constrained interpolation across uncertain regions. Filter by body part, surface orientation and connected path to prevent a hand borrowing thigh weights.
- Treat cape, sleeve, skin, hair and accessories as distinct surfaces when supported. Identify seams using reference masks plus mesh connectivity. If a cut would destroy the shoulder silhouette, keep the original and flag it. Give artists a way to mark attachment and free edges. Test arm raises, crossed arms, shoulder rotation, elbow flexion, crouch, running and weapon grips.
- Make missing arm separation a failure for the animated preset. Preserve static export. Check connected fingers, fingertip motion, foot contact, joint range and skin normalization. Flag unintended torso influence from upper arm and leg bones using localized motion tests.
- Replace six eager QuadriFlow attempts with a benchmark of staged batches versus the current parallel strategy. Record elapsed time and total CPU time independently. Rank candidates after fitting, including silhouette, thin-part survival, protected loops and exact triangulated cost. Fewer concurrent workers may reduce RAM while increasing latency.
- Keep a high-detail editable master. Produce a separate runtime copy with a hard triangle budget if requested. An initial 60,000 allocation is 14k head and eyes, 12k hair, 22k body and clothes, 8k hands and 4k accessories. Rebalance per asset. Reserve protected loops and joints. Reduce low-curvature hidden surfaces first. Never change morph vertex order without remapping every target and revalidating it.
- Count final imported triangles over all surfaces at full detail. Keep over-budget masters editable. If the limit cannot be met safely, report the minimum verified result and block strict-budget promotion. Compare Godot automatic LOD with authored 30k and 12k variants under motion. Inspect eyelid loss, hair popping and silhouette change.

### Phase 6 • Product quality and release

- Keep menu 1 simple. Offer New Character and Reuse Identity. Character shows detected height, source views, expected budget and a preview before generation. Allow one-off height changes and profile defaults while preserving --size-m. Distinguish height to skull from total height including hair, boots and hats. Confirm the intended convention before rescaling historic assets.
- Offer Preview, Gameplay and Hero presets. Preview reuses the proxy without expensive rigging, Gameplay enforces the chosen game budget, Hero retains editable detail and expression controls. Show what will be recalculated and why. A head-only retry must not regenerate the body.
- Validate GLB structure with Khronos tools, then open a clean Godot 4.8 project. Test humanoid mapping, actual clips, morph ranges, eye rotations, hair bones, material channels, UVs, animation retargeting and runtime bounds. Test a second skeleton and a shared animation. Count draw calls, texture memory and frame time in a fixed scene with 1 and 10 characters.
- Report geometry, appearance, animation and engine results separately. A clean import does not approve a face. Require a human review for identity. Include an actionable failure report with region, frame, screenshot, suggested retry and retained source. Run update rollback and offline smoke tests before promotion.
- Ship behind an experimental character option. Preserve old profile loading, explicit migrations, previous executable and original assets. Promote only after the cohort review. Publish benchmark data without private images or machine paths.

## AMD and efficiency strategy

- Default to the working ComfyUI route, Blender CPU operations and portable math. Probe actual supported operations before enabling new acceleration. Select devices by capabilities, available memory and measured workload. Test an integrated plus discrete system, an APU-only system, and several discrete memory classes. Do not infer performance from a GPU name.
- Misa's MemSampler polls ComfyUI roughly every 0.3 seconds and reads the first device. Verify selected device identity, track baseline, minimum free, total, sampling gaps and a separate process allocator peak where available. Label missing readings unknown. Never compare a sampled whole-device peak with a tensor-only peak.
- Record cold start separately from warm inference. Use one warm-up plus five measured repetitions for screening. Use at least 20 runs for release latency percentiles. Record retries, peak host memory, disk use, failures and accepted assets per hour. Compare on the same machine, driver and input. Measure head-only edit time separately.
- Initial optimization goals are zero model inference for re-rig or texture-only retries and 25% lower median processing time on repeated work with no lost quality. Publish measured results even when targets are missed.
- Isolate experimental backends in versioned workers with locked dependencies and model checksums. No automatic package replacement in a working ComfyUI environment. Require an offline smoke test, license review covering weights and outputs, tested fallback and reproducible install before offering downloads.

## Technology shortlist and experiment decisions

| Source | What to test | Decision rule |
|---|---|---|
| [Pixal3D](https://github.com/TencentARC/Pixal3D) | Four-view proxy versus current ComfyUI workflow | Keep as baseline. Upstream CUDA setup is separate from the existing integration |
| [Hunyuan3D-2mv](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) | Alternative multi-view shape with identical downstream fitting | Promote only on better visible geometry, particularly ears, fingers and hair gaps |
| [CharacterGen](https://github.com/zjp-shadow/CharacterGen) | Single-image character pose normalization | Test missing-view cases separately from true four-view inputs |
| [ICT FaceKit](https://github.com/USC-ICT/ICT-FaceKit) and [libigl](https://libigl.github.io/tutorial/) | Facial correspondence, constrained deformation and weight methods | Use original stylized topology as the primary asset. Evaluate whether a generic face basis distorts stylized proportions |
| [HairDeck](https://github.com/skyookys/hairdeck) | Card generation, UVs and spring chains | Published setup needs NVIDIA CUDA. Prototype the representation independently on AMD before considering a port |
| [CHARM](https://github.com/hyz317/CHARM) | Control-point representation for stylized locks | Research reference. Check its GPL terms and all data dependencies before reuse |
| [Blender hair attachment](https://docs.blender.org/manual/en/5.4/modeling/geometry_nodes/hair/utility/attach_hair_curves_to_surface.html) | Scalp anchoring and guide curves | Verify on installed Blender 5.3.1. Keep direct curve generation available |
| [Godot materials](https://docs.godotengine.org/en/stable/tutorials/3d/standard_material_3d.html) | Opaque versus scissor and hashed hair edges | Prefer the least costly option passing rotating-camera tests |
| [MVS-Texturing](https://github.com/nmoehrle/mvs-texturing) and [xatlas](https://github.com/jpcy/xatlas) | View seams, charting and packing | Compare with current Blender Smart Project at fixed texture memory |
| [Robust Skin Weights Transfer](https://github.com/rin-23/RobustSkinWeightsTransferCode) | Transfer reliable weights, interpolate uncertain clothing areas | Start here for sleeves and cape. Require reduced stretch without detached cloth |
| [Make-It-Animatable](https://github.com/jasongzy/Make-It-Animatable) and [UniRig](https://github.com/VAST-AI-Research/UniRig) | Learned rig candidates compared with proxy-based heat weights | Defer until the pose suite exists. UniRig documents CUDA-specific packages |
| [meshoptimizer](https://github.com/zeux/meshoptimizer) and [Godot LOD](https://docs.godotengine.org/en/stable/tutorials/3d/mesh_lod.html) | Attribute-aware simplification and runtime LOD | Validate deformation, morph preservation and silhouette after import |
| [Khronos validator](https://github.com/KhronosGroup/glTF-Validator), [Godot retargeting](https://docs.godotengine.org/en/stable/tutorials/assets_pipeline/retargeting_3d_skeletons.html), [Godot blend shapes](https://docs.godotengine.org/en/stable/tutorials/assets_pipeline/importing_3d_scenes/available_formats.html) | File correctness, bone mapping and facial playback | Require both structural validation and actual runtime playback |
| [Homunculus](https://github.com/So-bonkers/Homunculus) | Local repair workflow and AMD integration ideas | Treat project hardware reports as leads, not independent benchmarks. Review GPL terms before code reuse |

## First implementation tickets

1. Reconcile branches and preserve the stock control. Add a local replay command working directly from the asset ZIP with safe extraction and no writes to the original. Commit synthetic test cases only.
2. Produce a fixed-camera comparison sheet, frame-level rig JSON and an interactive view of the worst pose. Verify the arm fallback and over-budget cases. Include the supplied source version in every report.
3. Add profile height and locked identity, head crop, camera fit, view masks and manual landmark correction. Save a reusable Sana profile locally.
4. Render the three face alternatives in neutral light and clay. Choose the strongest likeness before spending time on hair motion.
5. Deliver two hair alternatives on that face with a removable ribbon, blink and head turn. Test against the original at front, profile and gameplay distance. Record the decision and remaining art work.
6. Only then expand to full-body retopology, optional reconstruction engines and large hardware benchmarks.

**What is available now:** the two generation archives and matching four-view kit are sufficient to begin. A true high-resolution face reference and a clear side profile would improve later evaluation. No additional GPU generation is needed for the initial replay, masks or topology experiments.
