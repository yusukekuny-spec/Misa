# Misa 0.1 - definition of done

Misa 0.1 is done when one reference picture becomes a prop that Godot imports, made entirely on the owner's PC.
Pipeline: picture -> TRELLIS.2 (native ComfyUI nodes) -> raw GLB -> portable Blender, headless (scale, orientation,
pivot, triangle budget, 4-view previews) -> `exports/<id>.glb` + `qa.json` -> portable Godot imports it headless.

Legend: [x] done and proven (test or real run here), [ ] still to do. **OWNER** = needs the owner.

## 1. Base
- [x] Private repo created; Aria 1.1.0 imported and renamed; all inherited tests pass (193).
- [ ] 3D menu replaces the picture menu (numbers in README); picture generation stays reachable for menu 2 later.

## 2. TRELLIS.2 through ComfyUI
- [ ] Minimum ComfyUI version 0.34.0 enforced (native TRELLIS.2 / Pixal3D nodes), with a clear message if older.
- [ ] Model families: TRELLIS.2 (bf16 / INT8 ConvRot), its shape and texture VAEs, DINOv3, BiRefNet detected from
      safetensors headers; companions checked; starter download (SHA256 where published).
- [ ] `picture_to_3d` graph built from ComfyUI's own node definitions; passes the real ComfyUI validator here.
- [ ] `output_files` collects 3D outputs (`output/3d/`), not only images.
- [ ] Out-of-memory ladder for 3D (1024 -> 512, INT8 weights, shape only, low-VRAM mode), one fix at a time,
      remembered per model, proven against the fake ComfyUI.
- [ ] ROCm settings from the community reports (`TORCH_BLAS_PREFER_HIPBLASLT=0` on RDNA3, SDPA attention) applied
      only where they are needed, each with a test.

## 3. Blender (portable)
- [ ] Downloads the official Blender linux-x64 build into `bin/blender/` with its published SHA256; update + rollback.
- [ ] `blender/clean_mesh.py`: import raw GLB, apply scale, Y-up/forward for Godot, pivot at the base centre,
      merge doubles, remove loose bits, decimate to the triangle budget, keep the PBR textures.
- [ ] `blender/render_preview.py`: front/side/back/three-quarter PNGs (HIP on AMD, CPU fallback).
- [ ] `blender/export_glb.py`: game GLB; `qa.json` with triangles, size in metres, materials, texture sizes.

## 4. Godot (portable)
- [ ] Downloads the official Godot 4.8+ Linux build into `bin/godot/` with SHA512-SUMS.txt; update + rollback.
- [ ] Headless import check of the exported GLB in a scratch project; errors go into `qa.json`.
- [ ] Menu 6 copies an approved asset into the owner's Godot project folder (asks once, remembers it).

## 5. GPU check and tests
- [ ] `--gpu-check` adds a timed TRELLIS.2 test at 512 and Blender's GPU device to the one log file.
- [ ] `--make3d picture.png [--seed N] [--res 512|1024] [--budget TRIS]` end to end against the fake ComfyUI,
      a fake Blender and a fake Godot.
- [ ] All tests pass; pyflakes clean; one hostile review round recorded in REVIEW_LOG.md.
- [ ] README, FIRST-RUN, TROUBLESHOOTING read end to end against the behaviour.

## 6. Owner
- [ ] **OWNER** Run `./misa.sh --gpu-check` on the RX 7900 XTX PC and send `logs/misa-gpu-check-*.txt`.
- [ ] **OWNER** One real picture -> GLB on that PC, opened in Godot.

Not in 0.1: prompt to 3D, Hunyuan3D 2.1, rigging, batches, the Claude/OpenAI tool loop, MCP.
