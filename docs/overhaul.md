# Misa 0.2 development checkpoint

The stable baseline is 0.1.18. Keep experiments on codex/misa-0.2 until there is real hardware and visual evidence. Never commit private character data, measurements tied to an owner, or local model files. Mark an item complete only after its stated test passes.

## 1. Reconstruction and evidence

- [x] Add opt-in --master to save decoded geometry before solidification and decimation. Node 100 saves the untextured master and node 40 saves the game candidate. Simulated CLI tests cover reversed output order.
- [x] Select installed INT8 or BF16 weights by header with --precision. This describes stored weights only.
- [x] Plan and resume multi-seed jobs for Pixal3D and TRELLIS.2. Simulated two-engine runs passed. Checkpoint reuse verified with a disabled launcher.
- [x] Fit perspective, angle and framing offline against a static mesh. Check calibrated silhouette overlap for the whole figure and upper 23 percent. Treat search boundary flags as uncertainty.
- [ ] Verify both output nodes on real ComfyUI, measure AMD runtime and memory, and check master detail. Never replace a missing master with an enlarged game mesh.
- [ ] Compare precision within each available backend at fixed inputs. Evaluate Hunyuan3D-2mv locally with a held-out view. Its adapter has input and mock tests only.
- [ ] Integrate camera estimates into reconstruction if held-out tests show a gain. Compare blind renders of several independent identities, including hard hair and outfit cases.

## 2. Face and identity

- [x] Prepare separate head inputs from original PNGs and retain reversible coordinates. Resampling cannot invent detail.
- [ ] Detect and triangulate reviewed landmarks. Test frontal, oblique, stylized and occluded cases.
- [ ] Reconstruct a dedicated head, fit to the face, fix the neck seam and verify held-out likeness.
- [ ] Create independent eyes and eyelids, facial loops, expression targets and reusable identity.

## 3. Hair

- [ ] Move from masked colour repair to semantic segmentation, separable geometry, interchangeable hair components, collision and secondary motion.

## 4. Character production

- [ ] Fit reusable bodies, transfer and swap clothing, check clipping across poses, share skeletons and animations.

## 5. Production checks

- [ ] Add multiple LODs, resolve local deformation and budget misses, verify facial clips and Godot imports.
- [ ] Validate batch production and performance across multiple AMD devices and driver versions.

## 6. Specialization

- [ ] Collect original approved assets, paired views and geometry. Split by identity before training.
- [ ] Assess training feasibility, licensing and cost. Train and compare on unseen identities only if data and compute support it.

## Local trials

Use fresh output folders. Keep the Python tools in the installation's tools directory. Reference processing uses NumPy and Pillow. The benchmark defaults to a dry plan. Add --execute to run installed engines and repeat the identical command to resume. It requests static characters and excludes rigging.

```bash
python3 tools/benchmark_characters.py views.zip runs --size-m 1.7 --seeds 41 42 43 --variants pixal3d:int8 trellis2:int8 trellis2:bf16
python3 tools/calibrate_views.py character.glb views.zip calibration
python3 tools/reference_profile.py views.zip references --identity hero --height 1.7
python3 tools/head_inputs.py views.zip references/profile.json head --identity hero
python3 tools/hunyuan_shape.py views.zip trial --seed 41
```

Hunyuan is an optional geometry-only experiment in a separate environment. Use the upstream hy3dgen implementation, trusted local config and compatible weights under their applicable terms. Add --weights FILE.safetensors --config FILE.yaml --execute to run. It uses front, left and back, reserving right for review. Its GPU allocation counter differs from ComfyUI device polling. Neither speed nor silhouette overlap alone establishes visual quality.

Run the local test suite with python3 tests/run_tests.py misa.py. When continuing, verify the remote branch head before writing. Keep working on unblocked offline tasks while awaiting hardware evidence.

## Face experiment and training data checks

Use the original four views, matching static export and saved editor profile. Use a new directory for each trial.

```bash
python3 tools/character_lab.py character.glb views.zip references/profile.json experiment
```

The tool prepares four head crops, a review profile with tentative pupils, fitted cameras, triangulated manual observations, and a separate plan for head reconstruction. It never moves the original mesh. Pupil suggestions need review via Load edits. Each 3D anchor needs two or more visible nonparallel views. Label anatomical left and right consistently. Inspect camera overlays before approval.

- Add --fit to test local surface fitting with explicitly annotated lip, nose or chin points. This requires SciPy. It writes a separate static GLB. The fit uses local mesh distances and limits edge stretch, movement and triangle changes. It measures proximity to the surface, which does not prove improved likeness. Never accept the result solely because the fit residual decreased.
- Add --generate-head to request a separate 100,000-triangle head candidate and dense source from the installed Pixal3D multi-view backend. The height includes whatever part of the collar is visible. This is an isolated trial, with no graft, rig or auto-promotion. Real GPU testing is outstanding.
- tools/dataset_manifest.py validates explicit local asset approvals and groups splits by character. It does not grant training rights. No private example has been enrolled in training.

Next offline checks include fixed-camera evaluation on unseen angles, inspection of independent reference identities and a test for reliable neck attachment. Keep automatic fitting disabled until the geometry and appearance hold up outside the original test kit.

### Check a face fit from both sides

Repeat the character_lab command with --fit --holdout left and then --fit --holdout right, using fresh destinations. Check landmarks.json for usable anchors and summary.json for pixel_changes. Each trial withholds only that side's manual landmarks. All images still inform camera calibration and may have informed the original reconstruction. This is a test of landmark fitting only.

Both meshes use identical camera matrices. For each view, corrected counts silhouette pixels that now agree with the reference and regressed counts lost matches. Upper covers the top 23 percent of the reference foreground height. Inspect both counts separately along with the overlays. A few pixels can change due to rasterization. A smaller landmark residual alone cannot justify replacing the original.

### Neck attachment preflight

On a welded candidate before UV splitting, call tools.neck_seam.neck_loop(faces, head_faces) with indexed triangles and the face indices on the head side of the intended cut. The returned loop follows the head winding. Six synthetic CPU tests passed with python -m unittest discover -s tests -p test_neck_seam.py, covering a shared loop, separate indices, a gap, reversed winding, a duplicate seam triangle and two loops.

This checks interface edges only. It cannot establish geometric quality, vertex manifoldness or attachment under animation. Next, retain face labels through a trial graft and check seam triangle area and normal changes on a tapered synthetic neck before evaluating private candidates. Independent profile evidence remains outstanding. Keep fitting opt-in.

### Tapered neck geometry check

Call neck_changes(before, after, faces, head_faces) from tools.neck_seam with matching XYZ indices and aligned coordinates. It reports area ratio extremes and the largest face normal rotation across all triangles touching the loop. Nine focused CPU tests passed, including a 16-triangle tapered fixture with fixed head labels. Doubling scale gave fourfold areas, folding the upper band produced over 150 degrees of normal change, and collapsed or nonfinite geometry was rejected. These are synthetic diagnostics only. No real graft, independent profile or animation was verified.

### Explicit hair separation

Call tools.hair_patch.split_hair(vertices, faces, hair_faces) with zero-based triangle IDs. Each patch owns its geometry. Index the original point attributes by source_vertices and corner attributes by source_faces. The original retains unused points. Four hair tests and nine neck tests passed on CPU. All 14 nontrivial partitions of a four-face fixture recovered the original triangle order and winding, including coincident points with distinct IDs.

This opt-in operation requires labels and leaves the scalp opening untreated. Independent profiles and real grafts remain unverified.

### Scalp boundary checks

Pass the two split_hair outputs to scalp_loops in tools.hair_patch. It returns loops in original vertex IDs following hair winding. Detached components with no shared indices yield no cut, even if their positions coincide. This checks shared edges only. All 17 focused CPU tests passed, including multiple loops, detached geometry and rejection of open, pinched, inconsistently wound and nonmanifold interfaces.

### Experimental scalp closure

Call cap_scalp(hair, remainder) explicitly after split_hair. It appends a center vertex and a triangle fan to copies of the remainder geometry for one planar, strictly convex cut. All 19 focused CPU tests passed. On tilted and reflected synthetic fixtures each edge had exactly one opposite partner. Concave, nonplanar, collinear and star polygons were rejected.

### Cap clearance and excluded profile diagnostics

The experimental cap now clips retained triangles against a thin slab around the convex polygon. It allows welded boundary contact and rejects suspected crossings, including coplanar overlap and penetration through a shared vertex. This conservative static check may reject near contacts. UVs, skin weights, real scalp geometry and motion remain unverified.

With --fit --holdout left or right, summary.json now includes excluded_contour. At each supplied nose tip, upper lip and chin row it compares the projected outer silhouette to the excluded horizontal coordinate in original pixels. Positive delta_px means worse. A missing crossing is reported separately. Hair or clothes can obscure the actual face, and a row can switch surfaces. Inspect overlays before attributing a change to anatomy.

39 focused CPU tests passed across calibration, triangulation, fitting, character lab, neck and hair. Replaying both side trials with saved cameras reproduced both fitted mesh hashes and all previous silhouette counts. Contour evidence remains mixed. The available profiles share one identity and calibration used the images. Keep fitting opt-in.

Next, add a fixed-camera evaluation path for an extra view excluded from reconstruction and calibration, with explicit provenance checks. Verify on independent identities when available. For hair, test attribute transfer and animated clearance before export.

### Hair attribute transfer before capping

Call tools.hair_patch.split_with_attributes with the split_hair arguments and optional point, face and corner dictionaries of numeric arrays. Each output pairs a patch with its copied channels by domain. Keep UV seams in triangle-corner order. This helper only transfers existing data. New cap triangles still need explicit attributes.

23 hair and neck CPU tests passed, including synthetic skin weight isolation, material IDs, UV seams and invalid channel rejection. Real rig motion and independent profile evidence remain unverified. Fitting stays opt-in.

Next, validate independent camera provenance before scoring an extra profile. For hair, test deformed seam alignment using transferred weights and check cap clearance under motion.

### Sampled attachment checks

Use tools.patch_motion.check_motion on split_with_attributes pairs with dense point weights and bind-relative mesh-space affine matrices. Set tolerance in mesh units. For hair first, scalp=True also rebuilds and checks the planar centroid fan against retained geometry per sample. This does not certify continuous clearance or exported center weights.

26 CPU tests passed across hair, neck and motion. Synthetic joint rotation preserved a blended seam and exposed a one-sided weight edit. A separate translation produced cap contact despite zero seam gap. Real neck motion and independent profiles remain unverified. Keep fitting opt-in.

Next, add fixed-camera holdout provenance checks excluding reconstruction and calibration inputs. Compare actual skinned cap centers with rebuilt fans before export.

### Extra-view scoring and cap center checks

Call tools.profile_holdout.evaluate(original, candidate, reference, camera, inputs) locally with two baked GLB byte strings, a held-out PNG, JSON bytes and a mapping from stage to ordered lists of PNG bytes. Include reconstruction, calibration and fitting, plus any other image-consuming stages. Include originals of crops. Keep all evidence private.

Camera JSON requires source "capture_metadata", pixels [width,height], projection (3 by 4 mesh-to-pixel homogeneous matrix, positive depth), original_sha256, candidate_sha256, reference_sha256 and input_sha256 (same stage mapping with SHA-256 hex strings replacing bytes). Freeze the capture matrix before fitting. Bind the trial files after fitting. Review camera origin, side angle, identity and stage completeness independently. Exact RGBA reuse is rejected even after recompression. Altered crops and inaccurate declarations can evade this check.

Compare before/after IoU and full and upper corrected/regressed pixel counts. No automatic promotion. For check_motion with scalp=True, supply center_weights in joint order to compare the skinned bind center against each rebuilt fan within tolerance. Clearance still tests the rebuilt fan only.

31 CPU tests passed across holdout, hair, neck and motion, including reversed correction counts, stage substitution and center drift with a closed seam. Synthetic evidence only. Prior mixed side results stand. Fitting remains opt-in.

Next, check actual fan triangles under nonuniform deformation and test fixed-camera trials on independently captured profiles when available.

### Local contour and sampled geometry regressions

For extra views optionally include side (left or right) and landmarks in camera JSON. Use normalized [x,y] points for Nose tip, Upper lip or Chin. Review contour delta_px per mark in original pixels. Positive means worse. Missing contours remain unresolved. A synthetic right profile gained silhouette IoU while nose error increased by 24 px and lip error decreased. This is a regression fixture only.

check_motion now rejects collapsed seam-adjacent triangles even with zero gap. With center_weights it checks each skinned fan triangle against retained geometry and rejects folds in addition to checking the rebuilt cap. Tests caught actual center contact within drift tolerance while the rebuilt cap stayed clear. The original planar convex ring restriction remains. Checks apply only at supplied samples.

37 focused CPU tests passed with python -m unittest discover -s tests in the isolated hair, motion, neck and holdout suite. No new independent identity or real rig evidence. Fitting remains opt-in.

Next, test intermediate pose samples for missed collisions and compare separate left/right contour changes on independently captured profiles when available.

### Paired profiles, clip sampling and hair swaps

profile_holdout.evaluate_pair(original, candidate, left, right, inputs) takes (PNG bytes, camera JSON bytes) per side. It rejects duplicate decoded images and checks center rays against Misa's side convention (within 45 degrees of the expected X direction). Inspect each view separately. Missing marks and contours are unresolved. Capture provenance and identity still require independent review.

patch_motion.check_clip accepts a rig evaluator returning mesh-space bind-relative matrices at each requested time. subdivisions=4 checks quarter intervals and each key once. Synthetic clips showed a mid-interval neck gap and cap contact despite clear keys. Sampling cannot guarantee continuous clearance.

For an offline swap preview call patch_motion.prepare_swap(donor, recipient, correspondence, tolerance=...) with two split_with_attributes results in the same bind space and joint order. Supply a complete list of donor and recipient source vertex ID pairs around one cut. Pass the returned hair and recipient[1] to check_clip. Root weights come from the recipient. Interior IDs are temporary. This checks attachment, not strand collisions or export compatibility.

44 focused CPU tests passed across profiles, hair, neck and motion. Synthetic evidence only. Fitting stays opt-in. Next, test donor hair against retained geometry outside the attachment ring during motion and review independent captures when available.

### Moving hair contact and mirrored evidence

Pass contacts=True to check_motion or check_clip on the two aligned patches from a split or swap. The CPU check prunes triangle pairs with a bounding box tree and clips the remaining candidates. It exempts exact shared attachment points and edges. The first detected contact reports local face indices and the sample, plus time for clips. This tests sampled surface intersections only. Containment, self-contact and motion between samples are unresolved.

The profile evaluator also rejects exact horizontal reflections and differences confined to fully transparent RGB when checking stage leakage and duplicate sides. Crops, approximate copies and capture provenance still require review.

50 focused CPU tests passed. A synthetic clip showed contact between clear keys. An additional seeded comparison against separating axes on 2,000 random noncoplanar triangle pairs agreed on all pairs including 550 intersections. No independent character or real rig evidence was added. Fitting remains opt-in.

Next, check swapped hair against the generated scalp fan and test for enclosed strands on closed head meshes. Review real independent captures when available.

### Capped head clearance and padded profiles

With scalp=True and contacts=True, check_motion and check_clip now test the hair against the generated scalp fan. Supply center_weights to use its skinned center. Add containment=True for a single closed, consistently wound head shell. After surface checks, signed solid angles classify one face center per hair region connected away from shared roots. Open, disconnected and inconsistent shells are rejected. This assumes a non-self-intersecting shell and only checks sampled poses.

The profile evaluator ignores fully transparent margins for reuse detection while retaining original camera dimensions. Rescaling and edited foregrounds still require provenance review.

56 focused CPU tests passed, including moving fan contact, enclosed attached and detached hair, shared roots, topology failures and padded image reuse. On 2,000 seeded points around a unit octahedron the winding test matched the analytic result on every point, including 330 inside. These synthetic results leave real rig and independent profile validation open. Fitting stays opt-in.

Next, test scalp fan attribute generation for a removable hair preview, including center weights and per-corner UVs. Review independent captures when available.

### Removable hair GLB preview

Use tools.hair_preview.build_preview(*parts, scalp_material=unused_id) with split_with_attributes pairs carrying dense point weights, face material IDs and corner uv. The returned hair and capped head surfaces are copies. The cap uses a dedicated material, planar UVs and normalized mean ring weights. Pass head.weights[-1] to check_clip as center_weights before trusting motion. Mismatched roots are rejected.

preview_glb(hair, head, pose=sample) returns local GLB bytes for a static snapshot. Omit pose for bind positions. Toggle Hair independently of Head. Material slots are untextured placeholders. Corner expansion preserves UV seams but does not preserve welded indexing. The snapshot contains no rig or animation. Keep actual character files private.

61 focused CPU tests passed. Blender 4.3.2 and Godot 4.8 headless both imported the synthetic bind snapshot with four hair and eight head triangles. Posed positions and corner UVs passed binary readback. Real assets, AMD inference and independent profile evidence remain unverified. Keep fitting opt-in.

Next, verify pose snapshots across both importers and evaluate a rigged preview with explicit joint mapping and bind matrices. Review independent captures when available.

### Shared rig for the removable hair preview

Pass rig=PreviewRig(names, parents, bind) to preview_glb instead of a baked pose. Joint names follow the dense weight column order on both surfaces. Use one root at index zero with parent -1, parents before children, and rigid global 4 by 4 bind transforms in mesh coordinates. The preview writes one shared skin, local joint transforms and inverse binds. More than four nonzero influences on any point, including the scalp center, are rejected without pruning. No animation clips are embedded.

63 focused CPU tests passed, including binary skin readback and rotation around an offset joint with a rotated parent. On a synthetic two-joint preview Godot 4.8 imported Hair and Head under one skeleton with a shared skin and the baked snapshot had the expected shifted bounds. Blender 4.3.2 evaluated both meshes after a skull translation and their vertex positions matched the baked snapshot to five decimal places. No real character or new profile evidence was available. Fitting stays opt-in.

Next, compare animated rotation against sampled reference poses in both importers and test motion on an independently reviewed rig when available.

### Animated neck and hair preview

Pass clip=RotationClip(times, tracks, subdivisions=1) alongside rig to preview_glb. Use increasing seconds from zero and a mapping from joint name to absolute local unit XYZW rotations starting at bind. Optional shortest-arc spherical interpolation adds equal subintervals per key pair. Translation and scale tracks are unsupported.

64 focused CPU tests passed. A synthetic one-second 60-degree skull turn around an offset pivot had zero seam gap and cleared sampled scalp, contact and containment checks at five times. Godot 4.8 headless showed the expected skull rotation at quarter intervals after scene initialization. Blender 4.3.2 showed a 0.00285 mesh-unit vertex discrepancy at 0.75 s with sparse keys. With 24 subdivisions, maximum nearest-position error across both meshes at five times was below 2e-7 against baked snapshots. This does not verify Godot rendered vertices or real rigs. Independent profile evidence remains open and fitting stays opt-in.

Next, compare Godot skinned positions against baked poses and test a combined neck and skull turn with different local axes.

### Profile review, hair components and rig checks

- Run python -m tools.face_profile mask.png bands.json on a reviewed binary side-face mask with normalized search bands. Review all proposals. Do not score against labels derived from the candidate. Rechecking the existing side trials confirmed mixed contours and no independent identity evidence. Fitting remains opt-in.
- tools.hair_components.components and select use edge islands or explicit face labels. Selection protects roots and shared cuts by default. This does not infer semantics.
- Run python tools/precision_pairs.py benchmark.json --engine trellis2 for matched stored INT8 and BF16 runs. No new GPU measurements. Timing and triangle counts do not measure likeness.
- Run python tests/godot_preview.py for combined neck and skull rotation. Godot 4.8 CPU skinning using imported arrays agreed with baked poses within 0.000032 mesh units at 324 positions across nine synthetic samples. No rendered GPU comparison.
- In a fresh process run blender -b --factory-startup --python-exit-code 1 -P tools/audit_neck_blender.py -- ABSOLUTE_GLB. Check duplicate splits, collapsed faces and area changes across clips. Exact coincident pairs are a proxy for seams. Very thin triangles can have extreme ratios.
- tools.prune_rig.prune(glb_bytes) returns new bytes and a removal count. Only use on plain indexed triangle rigs without morphs. It removes faces with identical positions and skin influences on two endpoints. Keep the original. Repeat the audit on a separate copy.
- Run godot --headless --script tests/godot_neck.gd -- ABSOLUTE_GLB on Misa rigs with Neck and Head. Default headless image handling crashed on an original and its cleaned copy. In-memory uncompressed texture import passed. Two existing rig variants completed 17 samples each for idle, walk and run with finite head and neck transforms. Blender found no separation of tested coincident pairs. These variants do not establish independent likeness or general rig quality.

82 focused Python tests passed. Next, address thin-triangle deformation without altering features, test profile suggestions against independent manual annotations and validate hair selections on a labeled character. The GPU and independent identity checks remain open.

### Workstation preflight and guarded geometry experiments

The local operator reported native gfx1030 execution on RX 6900 XT with Python 3.12, PyTorch 2.9.1+rocm6.4 and ComfyUI 0.50.0. Preserve this working environment for comparisons. Numerical checks, sustained FP32 and the built-in synthetic render passed. This is not a reconstruction measurement or an official compatibility claim. No pretrained weights were installed. Before a real run, review model terms, size and authorized four-view inputs. Start with one 512 INT8 seed and fresh output.

Reproduced the isolated runner import failure. The child now adds the checkout beside the tests explicitly while retaining -I. 87 focused tests passed outside the checkout.

tools.face_profile.compare_review accepts a binary mask, side, bands and blind_manual review with side, pixels [width,height], mask_sha256 of row-major uint8 zero/one bytes and normalized landmarks. Use null for unobservable features. Misses and unexpected suggestions remain visible. Freeze marks separately and verify origin manually. Synthetic checks only. Fitting remains opt-in.

tools.prune_rig.repair_neck optionally returns candidate bytes and a diagonal flip count after pruning. Only use on a separate single-primitive candidate with one skin. It skips boundary edges, creases and non-linear UVs. Two internal diagonals changed on one existing rig and none on another. Across 99 Blender samples of the changed rig the affected bind area decreased slightly with no detected duplicate separation or new collapse. Worst area expansion remained unchanged. No automatic cleanup or visual quality claim.

Next, investigate thin triangles at split UV boundaries without welding texture seams. Compare blind annotations on independent identities and verify actual model memory once authorized weights and references are available.
