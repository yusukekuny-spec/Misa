# Misa backlog

Ordered by value. The top unblocked item is worked on next. 0.1 details: `DONE_CRITERIA.md`.

## Waiting on owner
- Has Aria's `--gpu-check` been run on the RX 7900 XTX? Its log shows whether ROCm ComfyUI already works there.

## Now (0.1)
1. 3D families and the `picture_to_3d` graph (TRELLIS.2 native nodes), validated against real ComfyUI.
2. 3D outputs, `--make3d`, the 3D out-of-memory ladder, fake ComfyUI returning a tiny GLB.
3. Portable Blender: download, clean_mesh / render_preview / export_glb, `qa.json`.
4. Portable Godot: download, headless import check, Send to Godot.
5. 3D menu, GPU check additions, docs, hostile review.

## Next
- 0.2: prompt to 3D (Aria's picture graphs + a picker), Hunyuan3D 2.1 as a second 3D model, a small benchmark set
  (sword, chest, crate, tree) with timings and VRAM.
- 0.3: Claude/OpenAI tool loop or an MCP server over Misa's CLI (`make3d`, `status`, `preview`, `export`), previews
  sent for review, spend limits.
- Later: collision shapes and LODs, rigging (UniRig or Blender Rigify), PBR texture sets, batch jobs.
