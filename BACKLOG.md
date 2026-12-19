# Misa backlog

Ordered by value. The top unblocked item is worked on next. 0.1 details: `DONE_CRITERIA.md`.

## Waiting on owner
- `./misa.sh --gpu-check` on the RX 7900 XTX: the first real TRELLIS.2 run (speed, peak memory, INT8 on ROCm,
  Blender's render device). Its log decides the items below.

## Now (after the GPU check log)
1. Tune for 3D: measure 1024 vs 1536 and INT8 vs bf16 on the card, keep the best that fits.
2. A small benchmark set (sword, chest, crate, tree) with timings, VRAM and QA verdicts.

## Next
- 0.2: Hunyuan3D 2.1 as a second 3D model, a small benchmark set
  (sword, chest, crate, tree) with timings and VRAM.
- 0.3: Claude/OpenAI tool loop or an MCP server over Misa's CLI (`make3d`, `status`, `preview`, `export`), previews
  sent for review, spend limits.
- Later: collision shapes and LODs, rigging (UniRig or Blender Rigify), PBR texture sets, batch jobs.
