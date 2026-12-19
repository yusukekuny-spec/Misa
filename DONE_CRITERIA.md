# Misa 0.1 - definition of done

Misa 0.1 is done when one reference picture becomes a prop that Godot imports, made entirely on the owner's PC.
Pipeline: picture -> TRELLIS.2 (native ComfyUI nodes) -> raw GLB -> portable Blender, headless (scale, orientation,
pivot, triangle budget, 4-view previews) -> `exports/<id>.glb` + `qa.json` -> portable Godot imports it headless.

Legend: [x] done and proven (test or real run here), [ ] still to do. **OWNER** = needs the owner.

## 1. Base
- [x] Private repo created; Aria 1.1.0 imported and renamed; all inherited tests pass (193).
- [x] 3D menu replaces the picture menu (numbers in README); making pictures stays reachable in menu 4.

## 2. TRELLIS.2 through ComfyUI
- [x] Minimum ComfyUI version 0.34.0 enforced (native TRELLIS.2 / Pixal3D nodes), with a clear message if older.
- [x] Model families: TRELLIS.2 (bf16 / INT8 ConvRot), its shape and texture VAEs, DINOv3, BiRefNet detected from
      safetensors headers; companions checked; starter download (SHA256 where published).
- [x] `build_graph3d` built from ComfyUI's own template and node definitions; passes the real ComfyUI validator here
      (16 variants), and its mesh chain executes for real (tests/real/run_postprocess.py).
- [x] `saved_files(entry, "3d")` collects SaveGLB outputs (ComfyUI answers them under "3d").
- [x] Out-of-memory ladder for 3D (1536 -> 1024, low-VRAM mode, 512, 1024 px textures, no extra maps), one fix at a
      time, remembered per PC, proven against the fake ComfyUI. INT8 that fails -> bf16 file.
- [x] `TORCH_BLAS_PREFER_HIPBLASLT=0` applied only after a hipBLASLt error (then remembered), with a test. SDPA
      attention is already the engine's default on AMD (Aria's planner).

## 3. Blender (portable)
- [x] Downloads the official Blender linux-x64 build into `bin/blender/` with its published SHA256; update + rollback.
- [x] One embedded Blender script (`BLENDER_SCRIPT`): import raw GLB, apply scale, Y-up/forward for Godot, pivot at the base centre,
      merge doubles, remove loose bits, decimate to the triangle budget, keep the PBR textures.
- [x] front/right/back/three-quarter PNGs (HIP on AMD when Blender sees it, CPU fallback, GPU failure retried on CPU).
- [x] game GLB; `qa.json` with triangles, size in metres, materials, texture sizes.

## 4. Godot (portable)
- [x] Downloads the official Godot 4.8+ Linux build into `bin/godot/` with SHA512-SUMS.txt; update + rollback.
- [x] Headless import check of the exported GLB in a scratch project; errors go into `qa.json`.
- [x] Menu 6 copies an approved asset into the owner's Godot project folder (asks once, remembers it).

## 5. GPU check and tests
- [x] `--gpu-check` adds a timed TRELLIS.2 test at 512 and Blender's GPU device to the one log file.
- [x] `--make3d picture.png [--seed N] [--res ...] [--faces N]` end to end against the fake ComfyUI,
      a fake Blender and a fake Godot.
- [x] All tests pass; pyflakes clean; hostile review rounds recorded in REVIEW_LOG.md.
- [x] README, FIRST-RUN, TROUBLESHOOTING read end to end against the behaviour.

## 6. Owner
- [x] **OWNER** Run `./misa.sh --gpu-check` on the RX 7900 XTX PC and send `logs/misa-gpu-check-*.txt` (2026-12-18: PASS).
- [ ] **OWNER** One real picture -> GLB on that PC, opened in Godot.

Also in 0.1 (tested with fakes only): prompt to 3D. Not in 0.1: Hunyuan3D 2.1, rigging, batches, the Claude/OpenAI tool loop, MCP.
