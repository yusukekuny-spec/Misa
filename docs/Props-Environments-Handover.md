# Future prop and environment engine | Engineering handover

26 December 2026 • Parked for a separate project • No engine name selected

## Start here

Misa now develops characters exclusively. This future product owns standalone props, modular buildings, foliage, terrain and assembled scenes. A belt fitted to a specific body belongs to Misa. A loose belt item belongs here. A sword is authored here and tested against Misa's grip socket. Exchange versioned GLBs and metadata so either tool can run independently.

**Recovery point.** [Misa 0.1.14 source before the split](https://github.com/yusukekuny-spec/Misa/tree/f005dd406bb1e0ce30eb42d1daf0e8bf32dc2281) contains the working general-object path and updater test fix. [Development comparison](https://github.com/yusukekuny-spec/Misa/tree/9eb8a799959747191cce562a5dd7f8d83b7cc094) adds projection, normal recovery, AMD planning and character rig safeguards. Neither is a finished environment engine. Do not assume future Misa main retains these functions. Archive a source snapshot with licenses when starting the new repository. Keep model weights separate.

### Copy-paste restart prompt

> Resume the separate prop and environment engine from this handover. Use the pinned Misa 0.1.14 source in an isolated workspace. Preserve Misa and its assets. Inventory reusable code, licenses and tests. Establish an offline Linux baseline with an AMD-capable backend and CPU geometry processing. Reproduce a correctly scaled wooden crate from reference to Godot, including pivot, collision, material and reimport tests. Then build the modular pier test scene. Report actual measurements, missing dependencies and the next unchecked task. Never claim an untested backend works.

### Restore an isolated baseline

Run once on Linux with repository access, Git and Python 3, from a directory without a props-baseline folder. Fetch requires network access. This does not alter a Misa installation.

```bash
set -e
git clone --no-checkout https://github.com/yusukekuny-spec/Misa.git props-baseline
cd props-baseline
git switch --detach f005dd406bb1e0ce30eb42d1daf0e8bf32dc2281
git rev-parse HEAD
python3 misa.py --version
python3 tests/run_tests.py misa.py test_3d.py test_graph.py test_planner.py test_update.py
```

Read README.md, docs/DEVELOPING.md, docs/FIRST-RUN.md and the applicable license files. These tests use stand-ins. A real generation, Blender and Godot run is a separate checkpoint. Before developing, create an independent repository with its own origin, updater, data folder and test assets. Never push the future product to Misa's origin.

## Reuse map

Search the pinned misa.py by symbol. Prefer small adapters around proven steps before rewriting them.

| Area | Starting points | Adaptation |
|---|---|---|
| Intake | view_set, unpack_views_zip, reference_views | Preserve originals, check names and dimensions, reject unsafe archive paths, record camera conventions |
| Model discovery | scan_3d, engine_3d, multiview_3d | Explain which files were selected and whether extra views were used |
| Planning | compute_plan3d, memory_fallback3d, MemSampler | Replace character presets with object scale, triangle, material and texture targets. Preserve manual overrides |
| Inference | build_graph3d, make_3d | Keep graph and seed manifests. Cache the raw mesh before cleanup |
| Geometry | BLENDER_SCRIPT, finish_asset | Retain cleanup, projection and preview code. Protect handles, railings, hinges and disjoint components from automatic removal |
| Packaging | glb_info, godot_check, send_to_godot | Add dimensions, pivot, sockets, collision and reimport checks. Preserve user-edited scenes |
| Operations | gate_candidate, engine_env, tests/_load.py, tests/fake | Preserve rollback, offline caches and fake CPU isolation. Remove Misa-specific origin and updater assumptions |
| Exclude | character_preset, RIG_SCRIPT, rig_asset, face and hair systems | Doors, wheels, lids and rigging on ships use authored mechanical pivots and constraints |

### Existing model decisions

- Pixal3D multi-view uses the dedicated multi-view weights for aligned inputs. Single-view Pixal3D uses MoGe. TRELLIS.2 is the fallback for a single image. Confirm availability and compatible ComfyUI nodes before selecting an engine.
- Existing components include TRELLIS.2 shape and texture VAEs, DINOv3-L and BiRefNet. Reuse the pinned file manifest and checksums after reviewing current licenses and compatibility. Image generation and upscaling are optional.
- A standing-character run on Linux with AMD, ComfyUI 0.50.0, Blender 5.3.1 and Godot 4.8 verified the shared path. No prop or scene performance figures can be inferred from that run. Upstream CUDA instructions do not prove a ROCm port. Keep capability detection independent of GPU names.
- Preserve raw, cleaned and exported meshes separately. Version the engine, weights, seed, original image hashes, camera convention, crop, units, transforms and all manual edits. Avoid repeating inference for a pivot, UV, collider or material change.

## First product milestones

### P0 — One reliable prop

- [ ] Create original fixtures for a wooden crate, hinged chest, thin lantern, rock and foliage clump. Capture one clean view and one matched set.
- [ ] Build the crate end to end. Use a one-metre cube as a calibration target. Check final Godot dimensions within 1 cm and a base-centre pivot within 5 mm. These are initial trial tolerances.
- [ ] Export a visual GLB, editable Blender source, preview, manifest and optional Godot wrapper scene. Retain collision and gameplay metadata outside the replaceable visual child.
- [ ] Drop, stack, raycast and reimport. Verify no missing maps, accidental origin shift, changed user overrides or duplicate resources.

### P1 — Asset classes

- [ ] Hard surfaces. Compare procedural primitives and bevels with reconstruction. Preserve planes, symmetry, sharp edges and functional holes. Use a separate lid and hinge test for the chest.
- [ ] Organic props. Compare silhouette-aware simplification with a high-detail master. Verify normals, contact shadows, collision and level transitions.
- [ ] Foliage. Author light geometry and masked cards. Test wind anchors, shadows, alpha shimmer, overdraw and repeated instances.
- [ ] Build a socket convention for grips, lantern hooks and attachments. Test a sword in two Misa body sizes without importing Misa code.

### P2 — Modular environments

- [ ] Use Sorrel's island as an optional first art direction. Build a short pier from straight and corner sections, posts, steps, a crate, a lantern, rocks and vegetation. Keep the engine independent of Corsairs.
- [ ] Start with a proposed one-metre grid and quarter-turn rotations. Record connector positions, forward axes, clearance, walking surface and material family. Use procedural dimensions for structural pieces.
- [ ] Validate seams, collision, navigation clearance, stairs, character scale and camera clipping. Test a changed pier section with existing placements preserved.
- [ ] Compare individual nodes, GridMap and spatially grouped MultiMesh instances on the same camera route. Keep individually interactive objects separate.
- [ ] Extend later to a building kit, terrain tiles, shoreline, biome rules, lighting and streaming. Define terrain borders, elevation ranges and shared edge samples before generating adjoining tiles.

### P3 — Production qualification

- [ ] Establish target hardware classes and scene budgets from a playable baseline. Measure frame time percentiles, memory, draw calls, visible triangles, loading and overdraw. Compare cold and warm runs.
- [ ] Validate authored and automatic LOD, view-distance transitions, lightmap UVs and occlusion. Test one crowded dock and one open shoreline separately.
- [ ] Assemble a clean offline project with no references to the developer's paths. Verify deterministic placement from saved seeds, safe cancellation, reruns, install, update and rollback.

## Proposed exchange format

Use metres, Godot Y-up after import and a documented forward vector. Confirm transforms with a labelled axis fixture. Store mesh-local socket transforms and a stable asset ID. Keep Blender Z-up conversion at the exporter boundary.

```json
{
  "schema": 1,
  "id": "pier_crate_01",
  "class": "static_prop",
  "visual": "pier_crate_01.glb",
  "units": "m",
  "dimensions_xyz": [1, 1, 1],
  "pivot": "base_center",
  "forward": "-Z",
  "collision": {"type": "box", "center": [0, 0.5, 0], "size": [1, 1, 1]},
  "sockets": [],
  "source_manifest": "build.json"
}
```

## Research register

Each link is a starting point. Recheck the exact version, code, checkpoint and output license before bundling. Save approved documentation and manifests locally for offline operation.

| Decision | Sources | Experiment |
|---|---|---|
| Reconstruct from references | [Pixal3D](https://github.com/TencentARC/Pixal3D), [TRELLIS.2](https://github.com/microsoft/TRELLIS.2), [Hunyuan3D-2mv](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) | Use the same crate and lantern views. Score silhouette, missing holes, material fidelity, memory and accepted assets per hour |
| Faster single-image baseline | [TripoSR](https://github.com/VAST-AI-Research/TripoSR), [InstantMesh](https://github.com/TencentARC/InstantMesh) | Evaluate only after checking AMD dependencies. Compare against procedural shapes for simple assets |
| UVs and material fidelity | [xatlas](https://github.com/jpcy/xatlas), [MVS-Texturing](https://github.com/nmoehrle/mvs-texturing), [Hunyuan3D 2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) | Check plank grain, text, seams, padding and directional shadows under moving lights |
| Runtime mesh cost | [meshoptimizer](https://github.com/zeux/meshoptimizer), [Godot mesh LOD](https://docs.godotengine.org/en/stable/tutorials/3d/mesh_lod.html) | Compare screen-space error, protected snap edges and frame cost |
| Validation and collision | [Khronos validator](https://github.com/KhronosGroup/glTF-Validator), [Godot collision shapes](https://docs.godotengine.org/en/stable/tutorials/physics/collision_shapes_3d.html) | Validate the file, then run gameplay checks. Start with primitives for crates and convex parts for movable complex objects |
| Scene building | [GridMap](https://docs.godotengine.org/en/stable/tutorials/3d/using_gridmaps.html), [MultiMesh](https://docs.godotengine.org/en/stable/tutorials/3d/using_multi_mesh_instance.html), [occlusion](https://docs.godotengine.org/en/stable/tutorials/3d/occlusion_culling.html) | Compare modular assembly, repeated vegetation and indoor versus outdoor visibility |

**First unresolved decision** — Choose a name and independent repository when development begins. The recommended first target is the crate followed by the pier. No new repository, dependency installation or asset generation is required to preserve this handover.
